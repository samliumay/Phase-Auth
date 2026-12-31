//! Comprehensive unit and integration tests for the Phase-Auth desktop workbench
//! backed by `phase-auth-core`, including interactive Dual-GMM training, Analytic vs
//! Dual-GMM verification, all 14 channels & A1–A5 attacks, WAV hardening, and high quorum_n.

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;

use phase_auth_core::{
    CallContext, CarrierConfig, ChannelKind, DEFAULT_N_X, DEFAULT_N_Y, DEFAULT_SAMPLE_RATE,
    DEFAULT_SECRET_KEY, DEFAULT_START_WINDOW, Direction, EndpointStatus, MAX_WAV_BASE64_LEN,
    MAX_WAV_BYTES, MOfNRule, MutualStatus, TEST_CHANNELS, blauert_threshold_ms, encode_wav_pcm16,
    mutual_state, parse_wav_mono_16k, sliding_status, synthesize_speech, window_filter, window_key,
};
use phase_auth_desktop_lib::verifier::{
    ALL_CALL_SCENARIOS, AppState, CallScenario, DEFAULT_QUORUM_M, DEFAULT_QUORUM_N,
    DEFAULT_STRENGTH, DEFAULT_THRESHOLD, DetectorMode, FilterInspectRequest, SimulationRequest,
    VerifyWavRequest, get_defaults, inspect_filter_response, run_call_simulation,
    train_dual_gmm_blocking, validate_train_params, verify_wav_file,
};

fn base_request(scenario: CallScenario, channel: ChannelKind) -> SimulationRequest {
    SimulationRequest {
        session_key: DEFAULT_SECRET_KEY.to_string(),
        scenario,
        channel,
        threshold: Some(DEFAULT_THRESHOLD),
        quorum_m: Some(DEFAULT_QUORUM_M),
        quorum_n: Some(DEFAULT_QUORUM_N),
        duration_s: 10,
        strength: DEFAULT_STRENGTH,
        n_x: DEFAULT_N_X,
        n_y: DEFAULT_N_Y,
        detector_mode: DetectorMode::Analytic,
    }
}

#[test]
fn defaults_expose_all_14_channels_and_all_attacks_plus_hijack() {
    let defs = get_defaults();
    assert_eq!(defs.channels.len(), TEST_CHANNELS.len());
    assert_eq!(defs.channels.len(), 14);
    assert_eq!(defs.scenarios.len(), ALL_CALL_SCENARIOS.len());
    assert_eq!(defs.scenarios.len(), 10);

    let scenario_ids: Vec<&str> = defs.scenarios.iter().map(|s| s.id.as_str()).collect();
    for required in [
        "clean",
        "unmarked",
        "wrong_key",
        "stale_1",
        "stale_3",
        "other_call",
        "reflection",
        "random_strong",
        "griffin_lim",
        "mid_call_hijack",
    ] {
        assert!(
            scenario_ids.contains(&required),
            "defaults must expose scenario '{required}'"
        );
    }
}

#[test]
fn key_schedule_is_deterministic_and_domain_separated() {
    let cfg = CarrierConfig::default();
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
    let flt = window_filter(&ctx, Direction::AToB, 1_500_000, &cfg, None).expect("filter builds");
    assert_eq!(flt.freqs_hz.len(), cfg.sections);
    for &f in &flt.freqs_hz {
        assert!((cfg.f_low_hz..=cfg.f_high_hz).contains(&f));
    }
    for pair in flt.freqs_hz.windows(2) {
        assert!(
            pair[1] - pair[0] >= cfg.min_spacing_hz - 1e-6,
            "poles must respect minimum spacing: {pair:?}"
        );
    }
    let flt2 = window_filter(&ctx, Direction::AToB, 1_500_000, &cfg, None).expect("filter builds");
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
    let cfg = CarrierConfig::default();
    assert_eq!(res.poles.len(), cfg.sections);
    assert!(
        res.max_mag_error < 1e-11,
        "all-pass cascade must satisfy |H(e^jw)| == 1.0, got max error {}",
        res.max_mag_error
    );
    for pt in &res.curve {
        assert!((pt.magnitude - 1.0).abs() < 1e-11);
    }

    let ctx = CallContext::from_passphrase(
        DEFAULT_SECRET_KEY,
        DEFAULT_N_X,
        DEFAULT_N_Y,
        DEFAULT_START_WINDOW,
    );
    let flt =
        window_filter(&ctx, Direction::AToB, DEFAULT_START_WINDOW, &cfg, None).expect("filter");
    for &f in &flt.freqs_hz {
        let gd = flt.group_delay_ms(f);
        let target = blauert_threshold_ms(f, &cfg);
        assert!(
            gd >= target * 0.9,
            "cascade group delay ({gd:.3} ms) at pole {f:.1} Hz should reach Blauert target ({target:.3} ms)"
        );
    }
}

#[test]
fn clean_mutual_call_verifies_across_channels_analytic() {
    let state = AppState::default();
    for channel in [
        ChannelKind::Clean,
        ChannelKind::Opus16k,
        ChannelKind::Opus32k,
        ChannelKind::Opus12k,
        ChannelKind::G722,
        ChannelKind::Amr12k2,
        ChannelKind::NoiseWhite20,
    ] {
        let res = run_call_simulation(&base_request(CallScenario::Clean, channel), &state)
            .expect("simulation succeeds");
        assert!(
            res.verified,
            "Clean mutual call on {channel:?} should be VERIFIED (got {}, B->A={}%, A->B={}%, double={}%)",
            res.verdict, res.b_verifies_a_pct, res.a_verifies_b_pct, res.double_approved_pct
        );
        assert_eq!(res.verdict, "VERIFIED");
        assert_eq!(res.detector_mode, DetectorMode::Analytic);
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
fn all_a1_to_a5_attacks_are_rejected_analytic() {
    let state = AppState::default();
    let attacks = [
        CallScenario::Unmarked,
        CallScenario::WrongKey,
        CallScenario::Stale3,
        CallScenario::OtherCall,
        CallScenario::Reflection,
        CallScenario::RandomStrong,
        CallScenario::GriffinLim,
    ];
    for attack in attacks {
        let res = run_call_simulation(&base_request(attack, ChannelKind::Clean), &state)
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
    let state = AppState::default();
    let mut req = base_request(CallScenario::MidCallHijack, ChannelKind::Opus16k);
    req.duration_s = 14;
    let res = run_call_simulation(&req, &state).expect("hijack simulation succeeds");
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
fn train_dual_gmm_validates_bounds_and_scores_calls_and_wav() {
    let state = AppState::default();

    // Untrained status
    let initial = state.model_status().expect("status read");
    assert!(!initial.trained);
    assert!(initial.summary.is_none());

    // Requesting Dual-GMM before training returns clear error
    let mut gmm_req = base_request(CallScenario::Clean, ChannelKind::Opus16k);
    gmm_req.detector_mode = DetectorMode::Gmm;
    let err = run_call_simulation(&gmm_req, &state)
        .expect_err("gmm mode before training must return clear error");
    assert!(
        err.to_lowercase().contains("not trained"),
        "unexpected error: {err}"
    );

    // Parameter bounds checks
    assert!(validate_train_params(3, 4, 8).is_err());
    assert!(validate_train_params(21, 4, 8).is_err());
    assert!(validate_train_params(6, 1, 8).is_err());
    assert!(validate_train_params(6, 13, 8).is_err());
    assert!(validate_train_params(6, 4, 1).is_err());
    assert!(validate_train_params(6, 4, 17).is_err());
    assert!(validate_train_params(4, 2, 4).is_ok());

    // Train real Dual-GMM (fast small config in tests: 4 train speakers, 2 dev speakers, K=4)
    let summary = train_dual_gmm_blocking(&state, 4, 2, 4).expect("Dual-GMM training succeeds");
    assert_eq!(summary.k_components, 4);
    assert!(summary.present_iters >= 1);
    assert!(summary.absent_iters >= 1);
    assert!(summary.train_pos_windows > 0);
    assert!(summary.train_neg_windows > 0);
    assert!(
        summary.dev_auc >= 0.90,
        "trained Dual-GMM dev AUC should be high (got {})",
        summary.dev_auc
    );
    assert!(
        summary.dev_eer <= 0.15,
        "trained Dual-GMM dev EER should be low (got {})",
        summary.dev_eer
    );
    assert!(summary.calibrated_m >= 1 && summary.calibrated_m <= summary.calibrated_n);
    assert!(summary.calibrated_theta.is_finite());

    let after = state.model_status().expect("status read after train");
    assert!(after.trained);
    assert!(after.summary.is_some());

    // Dual-GMM simulation using calibrated M/N/theta (omitting overrides pulls bundle.rule_gmm)
    let clean_gmm_req = SimulationRequest {
        session_key: DEFAULT_SECRET_KEY.to_string(),
        scenario: CallScenario::Clean,
        channel: ChannelKind::Opus16k,
        threshold: None,
        quorum_m: None,
        quorum_n: None,
        duration_s: 10,
        strength: DEFAULT_STRENGTH,
        n_x: DEFAULT_N_X,
        n_y: DEFAULT_N_Y,
        detector_mode: DetectorMode::Gmm,
    };
    let clean_res =
        run_call_simulation(&clean_gmm_req, &state).expect("Dual-GMM clean simulation succeeds");
    assert_eq!(clean_res.detector_mode, DetectorMode::Gmm);
    assert_eq!(clean_res.rule.m, summary.calibrated_m);
    assert_eq!(clean_res.rule.n, summary.calibrated_n);
    assert!(
        clean_res.verified,
        "Clean Opus-16k call must VERIFY under trained Dual-GMM (double={}%)",
        clean_res.double_approved_pct
    );

    // Trained multi-channel Dual-GMM verifies across codecs and noisy channels
    for ch in [
        ChannelKind::G722,
        ChannelKind::Amr12k2,
        ChannelKind::NoiseWhite20,
    ] {
        let ch_req = SimulationRequest {
            channel: ch,
            ..clean_gmm_req.clone()
        };
        let ch_res =
            run_call_simulation(&ch_req, &state).expect("Dual-GMM channel simulation succeeds");
        assert!(
            ch_res.verified,
            "Clean {ch:?} call must VERIFY under trained Dual-GMM (B->A={}%, A->B={}%, double={}%)",
            ch_res.b_verifies_a_pct, ch_res.a_verifies_b_pct, ch_res.double_approved_pct
        );
    }

    // Analytic vs Dual-GMM scores differ because Dual-GMM scores LLR rather than Analytic formula
    let analytic_res = run_call_simulation(
        &base_request(CallScenario::Clean, ChannelKind::Opus16k),
        &state,
    )
    .expect("Analytic simulation succeeds");
    assert_ne!(
        clean_res.windows[0].score_b_checks_a, analytic_res.windows[0].score_b_checks_a,
        "Dual-GMM LLR score should differ from Analytic score"
    );

    // Attacks must be rejected under trained Dual-GMM
    for atk in [
        CallScenario::Unmarked,
        CallScenario::WrongKey,
        CallScenario::Reflection,
    ] {
        let atk_req = SimulationRequest {
            scenario: atk,
            ..clean_gmm_req.clone()
        };
        let atk_res =
            run_call_simulation(&atk_req, &state).expect("Dual-GMM attack simulation succeeds");
        assert!(
            !atk_res.verified,
            "Attack {atk:?} must be REJECTED under trained Dual-GMM (A verifies B = {}%)",
            atk_res.a_verifies_b_pct
        );
    }

    // Dual-GMM WAV verification roundtrip
    let speech = synthesize_speech(8, DEFAULT_SAMPLE_RATE, 175.0, "phase-auth|wav-gmm-test");
    let wav_bytes = encode_wav_pcm16(&speech, DEFAULT_SAMPLE_RATE as u32).expect("encode wav");
    let b64 = BASE64_STANDARD.encode(&wav_bytes);
    let wav_res = verify_wav_file(
        &VerifyWavRequest {
            wav_base64: b64,
            file_name: "gmm_sample.wav".to_string(),
            session_key: DEFAULT_SECRET_KEY.to_string(),
            scenario: CallScenario::Clean,
            channel: ChannelKind::Opus16k,
            threshold: None,
            quorum_m: None,
            quorum_n: None,
            strength: DEFAULT_STRENGTH,
            n_x: DEFAULT_N_X,
            n_y: DEFAULT_N_Y,
            detector_mode: DetectorMode::Gmm,
        },
        &state,
    )
    .expect("Dual-GMM WAV verification succeeds");
    assert_eq!(wav_res.detector_mode, DetectorMode::Gmm);
    assert!(wav_res.verified, "Clean WAV must VERIFY under Dual-GMM");
}

#[test]
fn sliding_m_of_n_quorum_edge_cases() {
    let rule = MOfNRule {
        threshold: DEFAULT_THRESHOLD,
        m: 4,
        n: 5,
    };

    let active = vec![true; 8];
    let scores = vec![
        Some(2.0),
        Some(2.0),
        Some(0.1),
        Some(2.0),
        Some(2.0), // 4/5 -> VERIFIED
        Some(0.1), // 3/5 -> REJECTED
        Some(2.0), // 3/5 -> REJECTED
        Some(2.0), // 4/5 -> VERIFIED
    ];
    let trace = sliding_status(&active, &scores, rule, Some(3));
    assert_eq!(trace[3].status, EndpointStatus::WarmingUp);
    assert_eq!(trace[4].status, EndpointStatus::Verified);
    assert_eq!(trace[5].status, EndpointStatus::Rejected);
    assert_eq!(trace[6].status, EndpointStatus::Rejected);
    assert_eq!(trace[7].status, EndpointStatus::Verified);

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
    let state = AppState::default();
    let speech = synthesize_speech(8, DEFAULT_SAMPLE_RATE, 175.0, "phase-auth|wav-test");
    let wav_bytes = encode_wav_pcm16(&speech, DEFAULT_SAMPLE_RATE as u32).expect("encode wav");
    let (parsed, sr) = parse_wav_mono_16k(&wav_bytes).expect("valid PCM16 WAV parses");
    assert_eq!(sr, DEFAULT_SAMPLE_RATE as u32);
    assert_eq!(parsed.len(), speech.len());

    let b64 = BASE64_STANDARD.encode(&wav_bytes);
    let clean_res = verify_wav_file(
        &VerifyWavRequest {
            wav_base64: b64.clone(),
            file_name: "sample.wav".to_string(),
            session_key: DEFAULT_SECRET_KEY.to_string(),
            scenario: CallScenario::Clean,
            channel: ChannelKind::Opus16k,
            threshold: Some(DEFAULT_THRESHOLD),
            quorum_m: Some(DEFAULT_QUORUM_M),
            quorum_n: Some(DEFAULT_QUORUM_N),
            strength: DEFAULT_STRENGTH,
            n_x: DEFAULT_N_X,
            n_y: DEFAULT_N_Y,
            detector_mode: DetectorMode::Analytic,
        },
        &state,
    )
    .expect("WAV clean verification succeeds");
    assert!(clean_res.verified, "Clean WAV call must be VERIFIED");

    let atk_res = verify_wav_file(
        &VerifyWavRequest {
            wav_base64: b64,
            file_name: "sample.wav".to_string(),
            session_key: DEFAULT_SECRET_KEY.to_string(),
            scenario: CallScenario::WrongKey,
            channel: ChannelKind::Opus16k,
            threshold: Some(DEFAULT_THRESHOLD),
            quorum_m: Some(DEFAULT_QUORUM_M),
            quorum_n: Some(DEFAULT_QUORUM_N),
            strength: DEFAULT_STRENGTH,
            n_x: DEFAULT_N_X,
            n_y: DEFAULT_N_Y,
            detector_mode: DetectorMode::Analytic,
        },
        &state,
    )
    .expect("WAV attack verification succeeds");
    assert!(!atk_res.verified, "Wrong-key WAV call must be REJECTED");
}

#[test]
fn wav_parser_rejects_crafted_sample_rates_channels_encodings_and_chunk_sizes() {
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

    for bad_sr in [0u32, 1, 3_999, 192_001, u32::MAX] {
        let wav = make_wav(1, 1, bad_sr, 16, 4_000, None);
        assert!(
            parse_wav_mono_16k(&wav).is_err(),
            "sample rate {bad_sr} Hz must be rejected"
        );
    }

    for bad_ch in [0u16, 9, 64] {
        let wav = make_wav(1, bad_ch, 16_000, 16, 4_000, None);
        assert!(
            parse_wav_mono_16k(&wav).is_err(),
            "channel count {bad_ch} must be rejected"
        );
    }

    let bad_enc = make_wav(2, 1, 16_000, 16, 32_000, None);
    assert!(parse_wav_mono_16k(&bad_enc).is_err());

    let huge_chunk = make_wav(1, 1, 16_000, 16, 64, Some(u32::MAX));
    assert!(parse_wav_mono_16k(&huge_chunk).is_err());

    // Duration exceeding 60 s at 4 kHz (61 * 4000 * 1 byte = 244 KB < 16 MiB) must be rejected
    let too_long = make_wav(1, 1, 4_000, 8, 61 * 4_000, None);
    assert!(parse_wav_mono_16k(&too_long).is_err());
}

#[test]
fn wav_rejects_oversized_upload_before_decoding() {
    let state = AppState::default();
    let oversized_b64 = "A".repeat(MAX_WAV_BASE64_LEN + 16);
    let err = verify_wav_file(
        &VerifyWavRequest {
            wav_base64: oversized_b64,
            file_name: "huge.wav".to_string(),
            session_key: DEFAULT_SECRET_KEY.to_string(),
            scenario: CallScenario::Clean,
            channel: ChannelKind::Clean,
            threshold: Some(DEFAULT_THRESHOLD),
            quorum_m: Some(DEFAULT_QUORUM_M),
            quorum_n: Some(DEFAULT_QUORUM_N),
            strength: DEFAULT_STRENGTH,
            n_x: DEFAULT_N_X,
            n_y: DEFAULT_N_Y,
            detector_mode: DetectorMode::Analytic,
        },
        &state,
    )
    .expect_err("oversized base64 payload must be rejected");
    assert!(err.contains("maximum allowed size"));

    let oversized_raw = vec![0u8; MAX_WAV_BYTES + 1];
    assert!(parse_wav_mono_16k(&oversized_raw).is_err());
}

#[test]
fn verify_wav_file_handles_high_quorum_n_without_panic() {
    let state = AppState::default();
    let speech = synthesize_speech(4, DEFAULT_SAMPLE_RATE, 175.0, "phase-auth|wav-high-quorum");
    let wav_bytes = encode_wav_pcm16(&speech, DEFAULT_SAMPLE_RATE as u32).expect("encode wav");
    let b64 = BASE64_STANDARD.encode(&wav_bytes);

    for (m, n) in [(14usize, 18usize), (16usize, 20usize)] {
        let res = verify_wav_file(
            &VerifyWavRequest {
                wav_base64: b64.clone(),
                file_name: "short.wav".to_string(),
                session_key: DEFAULT_SECRET_KEY.to_string(),
                scenario: CallScenario::Clean,
                channel: ChannelKind::Clean,
                threshold: Some(DEFAULT_THRESHOLD),
                quorum_m: Some(m),
                quorum_n: Some(n),
                strength: DEFAULT_STRENGTH,
                n_x: DEFAULT_N_X,
                n_y: DEFAULT_N_Y,
                detector_mode: DetectorMode::Analytic,
            },
            &state,
        )
        .expect("high quorum_n (18..=20) must succeed without panicking");
        assert_eq!(res.windows.len(), n + 3);
        assert!(res.verified, "Clean call with quorum {m}/{n} should verify");
    }
}
