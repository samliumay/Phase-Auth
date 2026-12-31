//! Comprehensive unit and integration tests for the Phase-Auth pure-Rust DSP
//! and mutual verification engine.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;

use phase_auth_desktop_lib::dsp::{
    AttackScenario, CallContext, ChannelPreset, DEFAULT_N_X, DEFAULT_N_Y, DEFAULT_SECRET_KEY,
    DEFAULT_START_WINDOW, Direction, F_HIGH_HZ, F_LOW_HZ, MAX_WAV_BASE64_LEN, MAX_WAV_BYTES,
    MIN_SPACING_HZ, NUM_SECTIONS, SAMPLE_RATE, blauert_threshold_ms, parse_wav_mono_16k,
    synthesize_speech, window_filter, window_key,
};
use phase_auth_desktop_lib::verifier::{
    DEFAULT_QUORUM_M, DEFAULT_QUORUM_N, DEFAULT_STRENGTH, DEFAULT_THRESHOLD, DecisionRule,
    EndpointStatus, FilterInspectRequest, MutualStatus, SimulationRequest, VerifyWavRequest,
    inspect_filter_response, mutual_state, run_call_simulation, sliding_status, verify_wav_file,
};

fn base_request(scenario: AttackScenario, channel: ChannelPreset) -> SimulationRequest {
    SimulationRequest {
        session_key: DEFAULT_SECRET_KEY.to_string(),
        scenario,
        channel,
        threshold: DEFAULT_THRESHOLD,
        quorum_m: DEFAULT_QUORUM_M,
        quorum_n: DEFAULT_QUORUM_N,
        duration_s: 10,
        strength: DEFAULT_STRENGTH,
        n_x: DEFAULT_N_X,
        n_y: DEFAULT_N_Y,
    }
}

#[test]
fn key_schedule_is_deterministic_and_domain_separated() {
    let ctx = CallContext::from_passphrase("secret-alpha", 42, 77, 1_500_000);
    let k1 = window_key(&ctx, Direction::AToB, 1_500_000);
    let k2 = window_key(&ctx, Direction::AToB, 1_500_000);
    assert_eq!(k1, k2, "identical inputs must yield identical HMAC keys");

    // Direction separation (defends A3 reflection)
    let k_rev = window_key(&ctx, Direction::BToA, 1_500_000);
    assert_ne!(k1, k_rev, "A->B and B->A keys must be domain-separated");

    // Window rotation (defends A2 stale replay)
    let k_next = window_key(&ctx, Direction::AToB, 1_500_001);
    assert_ne!(k1, k_next, "adjacent windows must rotate HMAC output");

    // Counter binding (defends A2 cross-call replay)
    let ctx_other_call = CallContext::from_passphrase("secret-alpha", 43, 77, 1_500_000);
    let k_other = window_key(&ctx_other_call, Direction::AToB, 1_500_000);
    assert_ne!(
        k1, k_other,
        "distinct call counters must yield distinct keys"
    );

    // Spaced pole invariants
    let flt = window_filter(&ctx, Direction::AToB, 1_500_000, 1.0);
    assert_eq!(flt.freqs_hz.len(), NUM_SECTIONS);
    for &f in &flt.freqs_hz {
        assert!((F_LOW_HZ..=F_HIGH_HZ).contains(&f));
    }
    for pair in flt.freqs_hz.windows(2) {
        assert!(
            pair[1] - pair[0] >= MIN_SPACING_HZ - 1e-6,
            "poles must respect minimum spacing: {pair:?}"
        );
    }
    // Determinism of derived filter
    let flt2 = window_filter(&ctx, Direction::AToB, 1_500_000, 1.0);
    assert_eq!(flt.freqs_hz, flt2.freqs_hz);
    assert_eq!(flt.radii, flt2.radii);
}

#[test]
fn allpass_filter_has_unit_magnitude_and_hits_blauert_delay() {
    let req = FilterInspectRequest {
        session_key: DEFAULT_SECRET_KEY.to_string(),
        direction: Direction::AToB,
        n_x: DEFAULT_N_X,
        n_y: DEFAULT_N_Y,
        window_index: DEFAULT_START_WINDOW,
        strength: 1.0,
    };
    let res = inspect_filter_response(&req).expect("filter inspection succeeds");
    assert_eq!(res.poles.len(), NUM_SECTIONS);
    assert!(
        res.max_mag_error < 1e-11,
        "all-pass cascade must satisfy |H(e^jw)| == 1.0, got max error {}",
        res.max_mag_error
    );
    for pt in &res.curve {
        assert!((pt.magnitude - 1.0).abs() < 1e-11);
    }

    // Check individual section peak delay matches Blauert-Laws curve closely
    let ctx = CallContext::from_passphrase(
        DEFAULT_SECRET_KEY,
        DEFAULT_N_X,
        DEFAULT_N_Y,
        DEFAULT_START_WINDOW,
    );
    let flt = window_filter(&ctx, Direction::AToB, DEFAULT_START_WINDOW, 1.0);
    for &f in &flt.freqs_hz {
        let gd = flt.group_delay_ms(f);
        let target = blauert_threshold_ms(f);
        assert!(
            gd >= target * 0.9,
            "cascade group delay ({gd:.3} ms) at pole {f:.1} Hz should reach Blauert target ({target:.3} ms)"
        );
    }
}

#[test]
fn clean_mutual_call_verifies_across_channels() {
    for channel in [
        ChannelPreset::Clean,
        ChannelPreset::Opus16k,
        ChannelPreset::Opus32k,
        ChannelPreset::Amr12k2,
        ChannelPreset::NoiseWhite20,
        ChannelPreset::Reverb03,
    ] {
        let res = run_call_simulation(&base_request(AttackScenario::Clean, channel))
            .expect("simulation succeeds");
        assert!(
            res.verified,
            "Clean mutual call on {channel:?} should be VERIFIED (got {}, B->A={}%, A->B={}%, double={}%)",
            res.verdict, res.b_verifies_a_pct, res.a_verifies_b_pct, res.double_approved_pct
        );
        assert_eq!(res.verdict, "VERIFIED");
        assert!(
            res.quality.pesq_wb >= 4.2,
            "all-pass watermark should preserve high PESQ-WB (got {})",
            res.quality.pesq_wb
        );
        assert!(
            res.quality.stoi >= 0.95,
            "all-pass watermark should preserve high STOI (got {})",
            res.quality.stoi
        );
    }
}

#[test]
fn all_a1_to_a5_attacks_are_rejected() {
    let attacks = [
        AttackScenario::A1Unmarked,
        AttackScenario::A1WrongKey,
        AttackScenario::A2Replay,
        AttackScenario::A3Reflection,
        AttackScenario::A4RandomDispersion,
        AttackScenario::A5PhaseStrip,
    ];
    for attack in attacks {
        let res = run_call_simulation(&base_request(attack, ChannelPreset::Clean))
            .expect("attack simulation succeeds");
        assert!(
            !res.verified,
            "Attack {attack:?} must be REJECTED (got {}, A verifies B = {}%)",
            res.verdict, res.a_verifies_b_pct
        );
        assert_eq!(res.verdict, "REJECTED");
        assert!(
            res.b_verifies_a_pct >= 80.0,
            "Genuine Caller A should still verify under {attack:?} (got {}%)",
            res.b_verifies_a_pct
        );
        assert!(
            res.a_verifies_b_pct <= 20.0,
            "Attacker Caller B under {attack:?} should not verify (got {}%)",
            res.a_verifies_b_pct
        );
    }
}

#[test]
fn mid_call_hijack_approves_before_splice_and_rejects_after() {
    let mut req = base_request(AttackScenario::MidCallHijack, ChannelPreset::Opus16k);
    req.duration_s = 14;
    let res = run_call_simulation(&req).expect("hijack simulation succeeds");
    assert!(!res.verified, "mid-call hijack must end REJECTED");
    let h_sec = res.hijack_second.expect("hijack_second present");
    assert_eq!(
        res.windows[h_sec - 1].mutual_status,
        MutualStatus::DoubleApproved,
        "call must be DOUBLE_APPROVED just prior to hijack"
    );
    assert!(
        res.hijack_alert_second.is_some(),
        "hijack alarm must fire after splice"
    );
    let last = res.windows.last().expect("non-empty windows");
    assert_ne!(last.mutual_status, MutualStatus::DoubleApproved);
}

#[test]
fn sliding_m_of_n_quorum_edge_cases() {
    let rule = DecisionRule {
        threshold: DEFAULT_THRESHOLD,
        m: 4,
        n: 5,
    };

    // Exactly 4/5 passes -> VERIFIED; dropping to 3/5 -> REJECTED
    let active = vec![true; 8];
    let scores = vec![
        Some(2.0), // 1/1 warming
        Some(2.0), // 2/2 warming
        Some(0.1), // 2/3 warming
        Some(2.0), // 3/4 warming
        Some(2.0), // 4/5 -> VERIFIED (exact boundary)
        Some(0.1), // window [2,0.1,2,2,0.1] = 3/5 -> REJECTED
        Some(2.0), // window [0.1,2,2,0.1,2] = 3/5 -> REJECTED
        Some(2.0), // window [2,2,0.1,2,2] = 4/5 -> VERIFIED again
    ];
    let trace = sliding_status(&active, &scores, rule, Some(3));
    assert_eq!(trace[3].status, EndpointStatus::WarmingUp);
    assert_eq!(trace[4].status, EndpointStatus::Verified);
    assert_eq!(trace[5].status, EndpointStatus::Rejected);
    assert_eq!(trace[6].status, EndpointStatus::Rejected);
    assert_eq!(trace[7].status, EndpointStatus::Verified);

    // Silence timeout: 2 silent windows hold VERIFIED; 3rd consecutive silent window drops to UNVERIFIED
    let active_sil = vec![true, true, true, true, true, false, false, false];
    let scores_sil = vec![
        Some(3.0),
        Some(3.0),
        Some(3.0),
        Some(3.0),
        Some(3.0),
        None,
        None,
        None,
    ];
    let trace_sil = sliding_status(&active_sil, &scores_sil, rule, Some(3));
    assert_eq!(trace_sil[4].status, EndpointStatus::Verified);
    assert_eq!(trace_sil[5].status, EndpointStatus::Verified);
    assert_eq!(trace_sil[6].status, EndpointStatus::Verified);
    assert_eq!(trace_sil[7].status, EndpointStatus::Unverified);

    // Mutual state matrix
    assert_eq!(
        mutual_state(EndpointStatus::WarmingUp, EndpointStatus::Verified),
        MutualStatus::WarmingUp
    );
    assert_eq!(
        mutual_state(EndpointStatus::Verified, EndpointStatus::Verified),
        MutualStatus::DoubleApproved
    );
    assert_eq!(
        mutual_state(EndpointStatus::Verified, EndpointStatus::Rejected),
        MutualStatus::BRejected
    );
    assert_eq!(
        mutual_state(EndpointStatus::Rejected, EndpointStatus::Verified),
        MutualStatus::ARejected
    );
    assert_eq!(
        mutual_state(EndpointStatus::Rejected, EndpointStatus::Unverified),
        MutualStatus::BothFailed
    );
}

#[test]
fn wav_parser_and_verify_wav_file_roundtrip() {
    let speech = synthesize_speech(8, 175.0, "phase-auth|wav-test");
    let wav_bytes = encode_pcm16_wav(&speech, SAMPLE_RATE as u32);
    let (parsed, sr) = parse_wav_mono_16k(&wav_bytes).expect("valid PCM16 WAV parses");
    assert_eq!(sr, SAMPLE_RATE as u32);
    assert_eq!(parsed.len(), speech.len());

    let b64 = BASE64_STANDARD.encode(&wav_bytes);
    let clean_res = verify_wav_file(&VerifyWavRequest {
        wav_base64: b64.clone(),
        file_name: "sample.wav".to_string(),
        session_key: DEFAULT_SECRET_KEY.to_string(),
        scenario: AttackScenario::Clean,
        channel: ChannelPreset::Opus16k,
        threshold: DEFAULT_THRESHOLD,
        quorum_m: DEFAULT_QUORUM_M,
        quorum_n: DEFAULT_QUORUM_N,
        strength: DEFAULT_STRENGTH,
        n_x: DEFAULT_N_X,
        n_y: DEFAULT_N_Y,
    })
    .expect("WAV clean verification succeeds");
    assert!(clean_res.verified, "Clean WAV call must be VERIFIED");

    let atk_res = verify_wav_file(&VerifyWavRequest {
        wav_base64: b64,
        file_name: "sample.wav".to_string(),
        session_key: DEFAULT_SECRET_KEY.to_string(),
        scenario: AttackScenario::A1WrongKey,
        channel: ChannelPreset::Opus16k,
        threshold: DEFAULT_THRESHOLD,
        quorum_m: DEFAULT_QUORUM_M,
        quorum_n: DEFAULT_QUORUM_N,
        strength: DEFAULT_STRENGTH,
        n_x: DEFAULT_N_X,
        n_y: DEFAULT_N_Y,
    })
    .expect("WAV attack verification succeeds");
    assert!(!atk_res.verified, "Wrong-key WAV call must be REJECTED");
}

#[test]
fn wav_parser_rejects_crafted_sample_rates_channels_encodings_and_chunk_sizes() {
    // Helper to build a minimal custom WAV header with controlled fields
    let make_wav = |fmt: u16,
                    ch: u16,
                    sr: u32,
                    bps: u16,
                    data_len: usize,
                    chunk_size_override: Option<u32>| {
        let data_sz = chunk_size_override.unwrap_or(data_len as u32);
        let mut out = Vec::with_capacity(44 + data_len);
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(36u32.saturating_add(data_sz)).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&16u32.to_le_bytes());
        out.extend_from_slice(&fmt.to_le_bytes());
        out.extend_from_slice(&ch.to_le_bytes());
        out.extend_from_slice(&sr.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&bps.to_le_bytes());
        out.extend_from_slice(b"data");
        out.extend_from_slice(&data_sz.to_le_bytes());
        out.resize(44 + data_len, 0u8);
        out
    };

    // Crafted tiny sample rate (e.g. 1 Hz) would previously trigger a huge allocation on resample
    for bad_sr in [0u32, 1, 3_999, 192_001, u32::MAX] {
        let wav = make_wav(1, 1, bad_sr, 16, 4_000, None);
        assert!(
            parse_wav_mono_16k(&wav).is_err(),
            "sample rate {bad_sr} Hz must be rejected"
        );
    }

    // Channel bounds (1..=8)
    for bad_ch in [0u16, 9, 64] {
        let wav = make_wav(1, bad_ch, 16_000, 16, 4_000, None);
        assert!(
            parse_wav_mono_16k(&wav).is_err(),
            "channel count {bad_ch} must be rejected"
        );
    }

    // Unsupported encoding rejected before allocating sample vector
    let bad_enc = make_wav(2, 1, 16_000, 16, 32_000, None);
    assert!(parse_wav_mono_16k(&bad_enc).is_err());

    // Crafted chunk size u32::MAX must not panic on padding/offset arithmetic
    let huge_chunk = make_wav(1, 1, 16_000, 16, 64, Some(u32::MAX));
    assert!(parse_wav_mono_16k(&huge_chunk).is_err());

    // Duration exceeding 60 s at 4 kHz (61 * 4000 * 1 byte = 244 KB < 16 MiB) must be rejected
    let too_long = make_wav(1, 1, 4_000, 8, 61 * 4_000, None);
    assert!(parse_wav_mono_16k(&too_long).is_err());
}

#[test]
fn wav_rejects_oversized_upload_before_decoding() {
    let oversized_b64 = "A".repeat(MAX_WAV_BASE64_LEN + 16);
    let err = verify_wav_file(&VerifyWavRequest {
        wav_base64: oversized_b64,
        file_name: "huge.wav".to_string(),
        session_key: DEFAULT_SECRET_KEY.to_string(),
        scenario: AttackScenario::Clean,
        channel: ChannelPreset::Clean,
        threshold: DEFAULT_THRESHOLD,
        quorum_m: DEFAULT_QUORUM_M,
        quorum_n: DEFAULT_QUORUM_N,
        strength: DEFAULT_STRENGTH,
        n_x: DEFAULT_N_X,
        n_y: DEFAULT_N_Y,
    })
    .expect_err("oversized base64 payload must be rejected");
    assert!(err.contains("maximum allowed size"));

    let oversized_raw = vec![0u8; MAX_WAV_BYTES + 1];
    assert!(parse_wav_mono_16k(&oversized_raw).is_err());
}

#[test]
fn verify_wav_file_handles_high_quorum_n_without_panic() {
    let speech = synthesize_speech(4, 175.0, "phase-auth|wav-high-quorum");
    let wav_bytes = encode_pcm16_wav(&speech, SAMPLE_RATE as u32);
    let b64 = BASE64_STANDARD.encode(&wav_bytes);

    for (m, n) in [(14usize, 18usize), (16usize, 20usize)] {
        let res = verify_wav_file(&VerifyWavRequest {
            wav_base64: b64.clone(),
            file_name: "short.wav".to_string(),
            session_key: DEFAULT_SECRET_KEY.to_string(),
            scenario: AttackScenario::Clean,
            channel: ChannelPreset::Clean,
            threshold: DEFAULT_THRESHOLD,
            quorum_m: m,
            quorum_n: n,
            strength: DEFAULT_STRENGTH,
            n_x: DEFAULT_N_X,
            n_y: DEFAULT_N_Y,
        })
        .expect("high quorum_n (18..=20) must succeed without panicking");
        assert_eq!(res.windows.len(), n + 3);
        assert!(res.verified, "Clean call with quorum {m}/{n} should verify");
    }
}

fn encode_pcm16_wav(samples: &[f64], sample_rate: u32) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes()); // byte rate
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        let clamped = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&clamped.to_le_bytes());
    }
    out
}
