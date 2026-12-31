//! Comprehensive integration and unit tests for `phase-auth-core`.

use std::f64::consts::{FRAC_1_SQRT_2, PI};

use phase_auth_core::{
    ALL_ATTACKS, AllPassFilter, AnalyticDetector, AttackConfig, AttackKind, CallContext,
    CarrierConfig, ChannelKind, ChannelMode, CorpusSource, CorrelationDetector,
    DEFAULT_MAX_DELAY_S, DEFAULT_N_X, DEFAULT_N_Y, DEFAULT_SECRET_KEY, DEFAULT_START_WINDOW,
    Detector, DetectorConfig, Direction, EndpointStatus, FEATURE_DIM, GmmDetector, KeyedRng,
    MOfNRule, MutualScenario, MutualStatus, RandomDetector, STALE_INACTIVE_LIMIT, SUBBANDS_HZ,
    SosFilter, StandardScaler, TEST_CHANNELS, TRAIN_CHANNELS, TrainedBundle, TrainingConfig,
    apply_channel, blauert_threshold_ms, compute_eer_and_auc, decoy_filters, decoy_seed,
    derive_call_key, embed_signal, encode_wav_pcm16, extract_signal_features, fit_m_of_n_rule,
    generate_attack, m_of_n_accept_trace, mutual_state, parse_wav_mono_16k, radius_for_group_delay,
    simulate_mutual_call, sliding_status, synthesize_speaker_speech, synthesize_speech,
    train_and_calibrate, window_filter, window_key,
};

fn hex_encode(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

// ---------- 1. HMAC Key Schedule & HKDF Parity ----------

#[test]
fn hmac_window_key_schedule_invariants_and_parity() {
    // Fixed test vector matching Python `keys.py::window_key`
    let ctx = CallContext {
        key: [0x11u8; 32],
        n_x: 42,
        n_y: 77,
        start_window: 1_500_000,
    };
    let k_ab_0 = window_key(&ctx, Direction::AToB, 1_500_000);
    let k_ba_0 = window_key(&ctx, Direction::BToA, 1_500_000);
    let k_ab_1 = window_key(&ctx, Direction::AToB, 1_500_001);
    let k_ab_neg = window_key(&ctx, Direction::AToB, -5);

    // Direction, window, and counter separation
    assert_ne!(k_ab_0, k_ba_0, "Direction separation must hold");
    assert_ne!(k_ab_0, k_ab_1, "Window index separation must hold");
    assert_ne!(k_ab_0, k_ab_neg, "Negative window index must differ");

    let next_ctx = ctx.next_call();
    let k_next = window_key(&next_ctx, Direction::AToB, 1_500_000);
    assert_ne!(k_ab_0, k_next, "Call counter separation must hold");

    // Deterministic repeatability
    assert_eq!(k_ab_0, window_key(&ctx, Direction::AToB, 1_500_000));

    // Decoy seed depends only on window index w
    assert_eq!(decoy_seed(1_500_000), decoy_seed(1_500_000));
    assert_ne!(decoy_seed(1_500_000), decoy_seed(1_500_001));

    // Exact byte-for-byte parity with Python `phase_auth/keys.py`
    assert_eq!(
        hex_encode(&k_ab_0),
        "bcea6297eba4c63a10404843efec6e117bf0f453d25fa39f76ef58447348f2d0"
    );
    assert_eq!(
        hex_encode(&k_ab_neg),
        "4318031c73df832f4ef473ae87249400a6c8d4f2420b35ac7aaf96c182a928ab"
    );
    assert_eq!(
        hex_encode(&decoy_seed(1_500_000)),
        "4efe3ac9bb1bb3f5cdffe34a3ba1242aa0831b71d18602d6477d7947a31f7697"
    );

    // HKDF per-call key derivation parity
    let ck1 = derive_call_key(b"master-secret", 1, 2).expect("hkdf");
    let ck2 = derive_call_key(b"master-secret", 1, 3).expect("hkdf");
    assert_eq!(
        hex_encode(&ck1),
        "32e8f8af6a53a4e6c93793c2ef89663a37495ab9903f055fe95f346b1e0b7528"
    );
    assert_ne!(ck1, ck2);
    assert!(derive_call_key(b"", 1, 2).is_err());
}

// ---------- 2. Blauert-Laws All-Pass Unit Magnitude & Embedding ----------

#[test]
fn blauert_laws_allpass_has_exact_unit_magnitude_and_invertibility() {
    let cfg = CarrierConfig::default();
    let ctx = CallContext::from_passphrase(
        DEFAULT_SECRET_KEY,
        DEFAULT_N_X,
        DEFAULT_N_Y,
        DEFAULT_START_WINDOW,
    );
    let flt = window_filter(&ctx, Direction::AToB, ctx.start_window, &cfg, None).expect("filter");

    assert_eq!(flt.freqs_hz.len(), cfg.sections);
    for i in 1..flt.freqs_hz.len() {
        assert!(
            flt.freqs_hz[i] - flt.freqs_hz[i - 1] >= cfg.min_spacing_hz - 1e-9,
            "Minimum pole spacing violated"
        );
    }

    // Exact unit magnitude across the entire audio band
    let mut max_err = 0.0_f64;
    for k in 1..=200 {
        let f = (k as f64) * 39.0; // 39..7800 Hz
        let (mag, _) = flt.frequency_response(f);
        max_err = max_err.max((mag - 1.0).abs());
    }
    assert!(
        max_err < 1e-12,
        "All-pass magnitude deviated from 1.0 by {max_err:e}"
    );

    // Blauert-Laws threshold curve anchor check & bisection accuracy
    assert!((blauert_threshold_ms(500.0, &cfg) - 3.2).abs() < 1e-12);
    assert!((blauert_threshold_ms(2000.0, &cfg) - 0.9).abs() < 1e-12);
    let r = radius_for_group_delay(1000.0, 2.1, 16_000.0, 0.985);
    let single = AllPassFilter::new(vec![1000.0], vec![r], 16_000.0).expect("single");
    assert!(
        (single.group_delay_ms(1000.0) - 2.1).abs() < 1e-4,
        "Bisection group delay mismatch: {}",
        single.group_delay_ms(1000.0)
    );

    // Anti-causal inverse H^{-1}(H(x)) recovers interior of signal
    let speech = synthesize_speech(2, 16_000, 140.0, "test-invert");
    let fwd = flt.apply(&speech);
    let inv = flt.apply_inverse(&fwd);
    let interior = &speech[1600..speech.len() - 1600];
    let inv_int = &inv[1600..inv.len() - 1600];
    let max_diff = interior
        .iter()
        .zip(inv_int)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff < 1e-6,
        "H^-1(H(x)) interior reconstruction error too high: {max_diff:e}"
    );

    // Embedding preserves exact length and has no boundary spikes
    let embedded = embed_signal(&speech, &ctx, Direction::AToB, &cfg, None).expect("embed");
    assert_eq!(embedded.len(), speech.len());
    assert!(embedded.iter().all(|v| v.is_finite()));
}

// ---------- 3. Butterworth Bandpass SOS Filter Response ----------

#[test]
fn butterworth_bandpass_sos_matches_exact_analog_bilinear_spec() {
    let fs = 16_000.0;
    for &(lo, hi) in &SUBBANDS_HZ {
        let sos = SosFilter::butter_bandpass(2, lo, hi, fs).expect("butter");
        assert_eq!(
            sos.sections.len(),
            2,
            "order-2 bandpass has 2 biquad SOS sections (4th order total)"
        );

        // Passband cutoff edges must be -3 dB = 1/sqrt(2)
        let (mag_lo, _) = sos.frequency_response(lo, fs);
        let (mag_hi, _) = sos.frequency_response(hi, fs);
        assert!(
            (mag_lo - FRAC_1_SQRT_2).abs() < 1e-9,
            "Lower cutoff {lo} Hz mag={mag_lo}, expected {FRAC_1_SQRT_2}"
        );
        assert!(
            (mag_hi - FRAC_1_SQRT_2).abs() < 1e-9,
            "Upper cutoff {hi} Hz mag={mag_hi}, expected {FRAC_1_SQRT_2}"
        );

        // Pre-warped geometric center frequency must have exact unit gain (0 dB)
        let w1 = 2.0 * (PI * lo / fs).tan();
        let w2 = 2.0 * (PI * hi / fs).tan();
        let f_center = (fs / PI) * ((w1 * w2).sqrt() / 2.0).atan();
        let (mag_c, _) = sos.frequency_response(f_center, fs);
        assert!(
            (mag_c - 1.0).abs() < 1e-9,
            "Center freq {f_center:.1} Hz mag={mag_c}, expected 1.0"
        );

        // Stopband near DC and Nyquist must be strongly attenuated
        let (mag_dc, _) = sos.frequency_response(20.0, fs);
        let (mag_nyq, _) = sos.frequency_response(7800.0, fs);
        assert!(
            mag_dc < 0.05,
            "DC stopband attenuation insufficient: {mag_dc}"
        );
        assert!(
            mag_nyq < 0.05,
            "Nyquist stopband attenuation insufficient: {mag_nyq}"
        );
    }

    // Exact SciPy `butter(2, [400/8000, 1200/8000], btype="band", output="sos")` parity check
    let sos_low = SosFilter::butter_bandpass(2, 400.0, 1200.0, fs).expect("low subband");
    let scipy_ref = [
        (200.0, 0.132_363_43),
        (400.0, FRAC_1_SQRT_2),
        (700.0, 0.999_999_99),
        (1200.0, FRAC_1_SQRT_2),
        (2500.0, 0.103_954_07),
    ];
    for (f, expected_mag) in scipy_ref {
        let (mag, _) = sos_low.frequency_response(f, fs);
        assert!(
            (mag - expected_mag).abs() < 1e-6,
            "SciPy parity mismatch at {f} Hz: got {mag:.8}, expected {expected_mag:.8}"
        );
    }
}

// ---------- 4. 12-D Feature Extraction Sanity ----------

#[test]
fn feature_extraction_separates_marked_from_unmarked_and_handles_silence() {
    let carrier = CarrierConfig::default();
    let det_cfg = DetectorConfig::default();
    let ctx = CallContext::from_passphrase("feature-test-key", 10, 20, 1_500_000);

    let speech = synthesize_speech(4, carrier.fs, 145.0, "feature-sanity");
    let marked = embed_signal(&speech, &ctx, Direction::AToB, &carrier, None).expect("embed");

    let f_pos = extract_signal_features(&marked, &ctx, Direction::AToB, &carrier, &det_cfg, None)
        .expect("pos feats");
    let f_neg = extract_signal_features(&speech, &ctx, Direction::AToB, &carrier, &det_cfg, None)
        .expect("neg feats");

    assert_eq!(f_pos.len(), 4);
    assert_eq!(f_neg.len(), 4);

    let mut pos_dk_z = 0.0;
    let mut neg_dk_z = 0.0;
    for (wp, wn) in f_pos.iter().zip(&f_neg) {
        assert!(wp.active && wn.active);
        assert_eq!(wp.candidates.len(), 3); // delta in {-1, 0, +1}
        for row in &wp.candidates {
            assert_eq!(row.len(), FEATURE_DIM);
            assert!(row.iter().all(|v| v.is_finite()));
        }
        // Center candidate (delta = 0)
        pos_dk_z += wp.center_features()[6]; // dk_z
        neg_dk_z += wn.center_features()[6];
    }
    pos_dk_z /= 4.0;
    neg_dk_z /= 4.0;
    assert!(
        pos_dk_z > neg_dk_z + 1.5,
        "Expected marked dk_z ({pos_dk_z:.2}) to significantly exceed unmarked ({neg_dk_z:.2})"
    );

    // Silence must be flagged inactive
    let silence = vec![0.0; carrier.fs * 2];
    let f_sil = extract_signal_features(&silence, &ctx, Direction::AToB, &carrier, &det_cfg, None)
        .expect("silence feats");
    assert!(f_sil.iter().all(|w| !w.active));

    // Decoy filters are deterministic and independent of key
    let d1 = decoy_filters(1_500_000, 8, &carrier, None).expect("decoys");
    let d2 = decoy_filters(1_500_000, 8, &carrier, None).expect("decoys");
    assert_eq!(d1.len(), 8);
    assert_eq!(d1[0].freqs_hz, d2[0].freqs_hz);
}

// ---------- 5. Dual-GMM EM Convergence, Separation (AUC > 0.95), JSON Roundtrip & Baselines ----------

#[test]
fn dual_gmm_em_converges_achieves_high_auc_and_roundtrips_json() {
    let carrier = CarrierConfig::default();
    let det_cfg = DetectorConfig::default();

    // Generate speaker-disjoint synthetic train (6 speakers) and test (4 speakers)
    let mut train_pos = Vec::new();
    let mut train_neg = Vec::new();
    for spk in 0..6 {
        let speech = synthesize_speaker_speech(6, carrier.fs, spk, 0, 777);
        let ctx =
            CallContext::from_passphrase(&format!("train-key-{spk}"), spk as u64, 99, 1_500_000);
        let marked = embed_signal(&speech, &ctx, Direction::AToB, &carrier, None).expect("embed");

        for w in extract_signal_features(&marked, &ctx, Direction::AToB, &carrier, &det_cfg, None)
            .expect("pos")
        {
            if w.active {
                train_pos.push(w.center_features());
            }
        }
        for w in extract_signal_features(&speech, &ctx, Direction::AToB, &carrier, &det_cfg, None)
            .expect("neg")
        {
            if w.active {
                train_neg.push(w.center_features());
            }
        }
    }

    let gmm = GmmDetector::fit(&train_pos, &train_neg, 4, 42).expect("gmm fit");
    assert!(gmm.gmm_present.converged, "gmm_present should converge");
    assert!(gmm.gmm_absent.converged, "gmm_absent should converge");
    assert!(gmm.gmm_present.lower_bound.is_finite());
    assert!(gmm.gmm_absent.lower_bound.is_finite());

    // JSON roundtrip preserves weights/means/covariances and exact scoring within 1e-12
    let json = gmm.to_json_string().expect("serialize");
    let loaded = GmmDetector::from_json_str(&json).expect("deserialize");
    assert_eq!(gmm.n_components, loaded.n_components);
    assert_eq!(gmm.gmm_present.n_iter, loaded.gmm_present.n_iter);
    for (a, b) in gmm.scaler.mean.iter().zip(&loaded.scaler.mean) {
        assert!((a - b).abs() < 1e-12);
    }
    for (a, b) in gmm
        .gmm_present
        .weights
        .iter()
        .zip(&loaded.gmm_present.weights)
    {
        assert!((a - b).abs() < 1e-12);
    }

    // Evaluate on held-out speakers 100..104
    let mut test_pos_scores = Vec::new();
    let mut test_neg_scores = Vec::new();
    for spk in 100..104 {
        let speech = synthesize_speaker_speech(6, carrier.fs, spk, 0, 777);
        let ctx =
            CallContext::from_passphrase(&format!("test-key-{spk}"), spk as u64, 55, 1_600_000);
        let marked = embed_signal(&speech, &ctx, Direction::AToB, &carrier, None).expect("embed");

        for w in extract_signal_features(&marked, &ctx, Direction::AToB, &carrier, &det_cfg, None)
            .expect("pos")
        {
            if w.active {
                let s1 = gmm.score_window(&w.candidates).expect("score");
                let s2 = loaded.score_window(&w.candidates).expect("score loaded");
                assert!((s1 - s2).abs() < 1e-12);
                test_pos_scores.push(s1);
            }
        }
        for w in extract_signal_features(&speech, &ctx, Direction::AToB, &carrier, &det_cfg, None)
            .expect("neg")
        {
            if w.active {
                test_neg_scores.push(gmm.score_window(&w.candidates).expect("score"));
            }
        }
    }

    let eer = compute_eer_and_auc(&test_pos_scores, &test_neg_scores).expect("eer");
    assert!(
        eer.auc > 0.95,
        "Expected Dual-GMM test AUC > 0.95 on synthetic speech, got {:.4} (EER={:.2}%)",
        eer.auc,
        100.0 * eer.eer
    );

    // StandardScaler zero-variance feature gets scale = 1.0
    let const_data = vec![[3.0; FEATURE_DIM]; 5];
    let scaler = StandardScaler::fit(&const_data).expect("scaler");
    assert!(scaler.scale.iter().all(|&s| (s - 1.0).abs() < 1e-12));

    // CorrelationDetector, RandomDetector, AnalyticDetector sanity
    let sample = [[0.75, 2.0, 0.2, 3.0, 0.1, 0.5, 4.0, 0.2, 2.0, 2.5, 2.5, 2.5]];
    let corr = CorrelationDetector { use_zscore: false };
    assert!((corr.score_window(&sample).expect("corr") - 0.75).abs() < 1e-12);
    let rand_det = RandomDetector { seed: 7 };
    assert_eq!(
        rand_det.score_window(&sample).expect("rand"),
        rand_det.score_window(&sample).expect("rand deterministic")
    );
    let analytic = AnalyticDetector;
    assert!(analytic.score_window(&sample).expect("analytic") > 0.9487);
}

// ---------- 6. Exact EER/AUC and fit_m_of_n_rule ----------

#[test]
fn metrics_eer_auc_and_m_of_n_rule_calibration_exactness() {
    // Perfect separation
    let perfect = compute_eer_and_auc(&[5.0, 6.0, 7.0], &[-3.0, -2.0, -1.0]).expect("perfect");
    assert!(perfect.eer < 1e-12);
    assert!((perfect.auc - 1.0).abs() < 1e-12);

    // Reversed separation
    let reversed = compute_eer_and_auc(&[-3.0, -2.0], &[4.0, 5.0]).expect("reversed");
    assert!((reversed.eer - 1.0).abs() < 1e-12);
    assert!(reversed.auc < 1e-12);

    // Strict score > threshold boundary in m_of_n_accept_trace
    let rule = MOfNRule {
        threshold: 1.0,
        m: 3,
        n: 5,
    };
    let eq_scores = [1.0, 1.0, 1.0, 1.0, 1.0];
    assert_eq!(m_of_n_accept_trace(&eq_scores, rule), vec![false]);
    let pass_scores = [1.01, 0.5, 1.01, 0.5, 1.01];
    assert_eq!(m_of_n_accept_trace(&pass_scores, rule), vec![true]);

    // fit_m_of_n_rule meets target_far=0.01 with M in {3, 4, 5}
    let pos_sides: Vec<Vec<f64>> = (0..10).map(|_| vec![3.5; 10]).collect();
    let neg_sides: Vec<Vec<f64>> = (0..10)
        .map(|i| vec![-2.0 + 0.05 * (i as f64); 10])
        .collect();
    let calibrated = fit_m_of_n_rule(&pos_sides, &neg_sides, 5, 0.01).expect("fit rule");
    assert_eq!(calibrated.n, 5);
    assert!((3..=5).contains(&calibrated.m));
    assert!(calibrated.threshold >= -2.0 && calibrated.threshold < 3.5);
    assert!(phase_auth_core::call_accept_rate(&neg_sides, calibrated) <= 0.01);
    assert!((phase_auth_core::call_accept_rate(&pos_sides, calibrated) - 1.0).abs() < 1e-12);

    // Fallback when target_far = 0.0 cannot be met (identical distributions)
    let overlap_pos = vec![vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]];
    let overlap_neg = vec![vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]];
    let fb = fit_m_of_n_rule(&overlap_pos, &overlap_neg, 5, 0.0).expect("fallback");
    assert_eq!(fb.n, 5);
    assert!((3..=5).contains(&fb.m));
}

// ---------- 7. All 14 Channels & All 8 Attacks ----------

#[test]
fn all_14_channels_and_8_attacks_execute_cleanly() {
    assert_eq!(TRAIN_CHANNELS.len(), 7);
    assert_eq!(TEST_CHANNELS.len(), 14);
    assert_eq!(ALL_ATTACKS.len(), 8);

    let carrier = CarrierConfig::default();
    let atk_cfg = AttackConfig::default();
    let ctx = CallContext::from_passphrase("chan-atk-test", 5, 9, 1_500_000);
    let speech = synthesize_speech(2, carrier.fs, 150.0, "chan-atk");
    let marked = embed_signal(&speech, &ctx, Direction::AToB, &carrier, None).expect("embed");

    for &ch in &TEST_CHANNELS {
        let mut rng = KeyedRng::from_tag(&format!("ch-test-{}", ch.as_str()));
        let y = apply_channel(
            &marked,
            ch,
            carrier.fs,
            DEFAULT_MAX_DELAY_S,
            ChannelMode::FastApprox,
            &mut rng,
        )
        .expect("apply_channel");
        assert_eq!(y.len(), marked.len(), "Length mismatch for {ch}");
        assert!(
            y.iter().all(|v| v.is_finite()),
            "Non-finite output for {ch}"
        );
        if ch == ChannelKind::Clean {
            assert_eq!(y, marked);
        }
    }

    for &atk in &ALL_ATTACKS {
        let mut rng = KeyedRng::from_tag(&format!("atk-test-{}", atk.as_str()));
        let mut fast_atk_cfg = atk_cfg;
        if atk == AttackKind::GriffinLim {
            fast_atk_cfg.griffin_lim_iters = 8; // keep unit test snappy while testing full path
        }
        let y = generate_attack(
            &speech,
            &ctx,
            Direction::AToB,
            atk,
            &carrier,
            &fast_atk_cfg,
            &mut rng,
            None,
        )
        .expect("generate_attack");
        assert_eq!(y.len(), speech.len(), "Length mismatch for {atk}");
        assert!(
            y.iter().all(|v| v.is_finite()),
            "Non-finite output for {atk}"
        );
    }
}

// ---------- 8. Mutual State Machine & All 5 Call Scenarios ----------

#[test]
fn mutual_state_machine_and_five_call_scenarios() {
    let rule = MOfNRule::default();
    // Test stale_inactive_limit = 3 drops post-warmup Verified -> Unverified
    let active = [true, true, true, true, true, false, false, false, true];
    let scores = [
        Some(2.0),
        Some(2.0),
        Some(2.0),
        Some(2.0),
        Some(2.0),
        None,
        None,
        None,
        Some(2.0),
    ];
    let trace = sliding_status(&active, &scores, rule, Some(STALE_INACTIVE_LIMIT));
    assert_eq!(trace[3].status, EndpointStatus::WarmingUp);
    assert_eq!(trace[4].status, EndpointStatus::Verified);
    assert_eq!(trace[5].status, EndpointStatus::Verified); // 1 inactive holds state
    assert_eq!(trace[6].status, EndpointStatus::Verified); // 2 inactive holds state
    assert_eq!(trace[7].status, EndpointStatus::Unverified); // 3rd inactive clears buffer!
    assert_eq!(trace[8].status, EndpointStatus::Unverified); // only 1/5 seen after clear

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
        mutual_state(EndpointStatus::Rejected, EndpointStatus::Rejected),
        MutualStatus::BothFailed
    );

    // End-to-end 5 mutual call scenarios with AnalyticDetector
    let carrier = CarrierConfig::default();
    let det_cfg = DetectorConfig::default();
    let atk_cfg = AttackConfig::default();
    let ctx = CallContext::from_passphrase("mutual-test-key", 42, 77, 1_500_000);
    let xa = synthesize_speech(10, carrier.fs, 132.0, "mutual-a");
    let xb = synthesize_speech(10, carrier.fs, 194.0, "mutual-b");

    let genuine = simulate_mutual_call(
        &xa,
        &xb,
        &ctx,
        MutualScenario::BothGenuine,
        ChannelKind::Clean,
        ChannelMode::FastApprox,
        DEFAULT_MAX_DELAY_S,
        &carrier,
        &det_cfg,
        &atk_cfg,
        &AnalyticDetector,
        rule,
        None,
        1,
    )
    .expect("both_genuine");
    assert!(
        genuine.double_approved_pct >= 80.0,
        "Expected BothGenuine double_approved >= 80%, got {}",
        genuine.double_approved_pct
    );
    assert!(genuine.quality.mag_corr > 0.95);

    for scenario in [
        MutualScenario::BUnmarked,
        MutualScenario::BWrongKey,
        MutualScenario::Reflection,
    ] {
        let res = simulate_mutual_call(
            &xa,
            &xb,
            &ctx,
            scenario,
            ChannelKind::Clean,
            ChannelMode::FastApprox,
            DEFAULT_MAX_DELAY_S,
            &carrier,
            &det_cfg,
            &atk_cfg,
            &AnalyticDetector,
            rule,
            None,
            1,
        )
        .expect("attack scenario");
        assert!(
            res.double_approved_pct <= 20.0,
            "Expected {scenario:?} to be rejected, got double_approved={}%",
            res.double_approved_pct
        );
    }

    let hijack = simulate_mutual_call(
        &xa,
        &xb,
        &ctx,
        MutualScenario::MidCallHijack,
        ChannelKind::Clean,
        ChannelMode::FastApprox,
        DEFAULT_MAX_DELAY_S,
        &carrier,
        &det_cfg,
        &atk_cfg,
        &AnalyticDetector,
        rule,
        Some(5),
        1,
    )
    .expect("mid_call_hijack");
    assert!(hijack.hijack_detection_delay_s.is_some());
}

// ---------- 9. Hardened WAV Parser Edge Cases ----------

fn make_custom_wav(format: u16, channels: u16, sr: u32, bps: u16, data: &[u8]) -> Vec<u8> {
    let block_align = channels.saturating_mul(bps / 8);
    let byte_rate = sr.saturating_mul(block_align as u32);
    let riff_size = (36 + data.len()) as u32;
    let mut b = Vec::with_capacity(44 + data.len());
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&riff_size.to_le_bytes());
    b.extend_from_slice(b"WAVE");
    b.extend_from_slice(b"fmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&format.to_le_bytes());
    b.extend_from_slice(&channels.to_le_bytes());
    b.extend_from_slice(&sr.to_le_bytes());
    b.extend_from_slice(&byte_rate.to_le_bytes());
    b.extend_from_slice(&block_align.to_le_bytes());
    b.extend_from_slice(&bps.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&(data.len() as u32).to_le_bytes());
    b.extend_from_slice(data);
    b
}

#[test]
fn hardened_wav_parser_handles_all_formats_and_malicious_inputs() {
    // Valid PCM-16 roundtrip
    let sig = synthesize_speech(2, 16_000, 140.0, "wav-roundtrip");
    let pcm16 = encode_wav_pcm16(&sig, 16_000).expect("encode");
    let (decoded, sr) = parse_wav_mono_16k(&pcm16).expect("parse pcm16");
    assert_eq!(sr, 16_000);
    assert_eq!(decoded.len(), 32_000);

    // Valid PCM-8 stereo @ 8 kHz -> resampled to 16 kHz
    let pcm8_data = vec![180u8; 8_000 * 2 * 2]; // 2 s stereo 8-bit
    let pcm8 = make_custom_wav(1, 2, 8_000, 8, &pcm8_data);
    let (d8, sr8) = parse_wav_mono_16k(&pcm8).expect("parse pcm8");
    assert_eq!(sr8, 8_000);
    assert_eq!(d8.len(), 32_000);

    // Valid PCM-24 mono @ 16 kHz
    let mut pcm24_data = Vec::with_capacity(16_000 * 3);
    for i in 0..16_000 {
        let val = (((i as f64) * 0.1).sin() * 4_000_000.0) as i32;
        pcm24_data.push((val & 0xFF) as u8);
        pcm24_data.push(((val >> 8) & 0xFF) as u8);
        pcm24_data.push(((val >> 16) & 0xFF) as u8);
    }
    let pcm24 = make_custom_wav(1, 1, 16_000, 24, &pcm24_data);
    let (d24, _) = parse_wav_mono_16k(&pcm24).expect("parse pcm24");
    assert_eq!(d24.len(), 16_000);

    // Valid Float32 with NaN/Inf sanitized
    let mut f32_data = Vec::with_capacity(16_000 * 4);
    for i in 0..16_000 {
        let v: f32 = if i == 10 {
            f32::NAN
        } else if i == 20 {
            f32::INFINITY
        } else {
            ((i as f32) * 0.05).sin() * 0.5
        };
        f32_data.extend_from_slice(&v.to_le_bytes());
    }
    let wf32 = make_custom_wav(3, 1, 16_000, 32, &f32_data);
    let (df32, _) = parse_wav_mono_16k(&wf32).expect("parse float32");
    assert!(df32.iter().all(|v| v.is_finite()));

    // Edge/malicious cases: must return Err, never panic
    assert!(parse_wav_mono_16k(b"").is_err());
    assert!(parse_wav_mono_16k(b"NOT_A_WAV_FILE_AT_ALL_00000000000000000000000").is_err());
    assert!(parse_wav_mono_16k(&make_custom_wav(1, 0, 16_000, 16, &[0; 64])).is_err());
    assert!(parse_wav_mono_16k(&make_custom_wav(1, 9, 16_000, 16, &[0; 64])).is_err());
    assert!(parse_wav_mono_16k(&make_custom_wav(1, 1, 1_000, 16, &[0; 64])).is_err());
    assert!(parse_wav_mono_16k(&make_custom_wav(1, 1, 500_000, 16, &[0; 64])).is_err());
    assert!(parse_wav_mono_16k(&make_custom_wav(1, 1, 16_000, 32, &[0; 64])).is_err());
    assert!(parse_wav_mono_16k(&make_custom_wav(1, 1, 16_000, 16, &[0; 200])).is_err()); // < 1.0 s

    // Overflowing chunk size (u32::MAX) must terminate cleanly without panic/hang
    let mut evil = make_custom_wav(1, 1, 16_000, 16, &[0; 64]);
    evil[16..20].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(parse_wav_mono_16k(&evil).is_err());
}

// ---------- 10. End-to-End Training & Calibration Pipeline ----------

#[test]
fn end_to_end_rayon_train_and_calibrate_bundle_roundtrip() {
    let cfg = TrainingConfig {
        seed: 20_261_201,
        corpus: CorpusSource::Synthetic {
            train_speakers: 3,
            dev_speakers: 2,
            test_speakers: 2,
            sides_per_speaker: 1,
            side_seconds: 6,
        },
        ..TrainingConfig::default()
    };
    let bundle = train_and_calibrate(&cfg).expect("train_and_calibrate");
    assert!(
        bundle.dev_metrics.gmm_dev_auc > 0.90,
        "Expected dev AUC > 0.90, got {:.4}",
        bundle.dev_metrics.gmm_dev_auc
    );
    assert_eq!(bundle.rule_gmm.n, 5);
    assert!((3..=5).contains(&bundle.rule_gmm.m));

    let json = bundle.to_json_string().expect("bundle json");
    let parsed = TrainedBundle::from_json_str(&json).expect("bundle parse");
    assert_eq!(parsed.train_speakers, 3);
    assert_eq!(parsed.dev_speakers, 2);
    assert_eq!(parsed.rule_gmm.m, bundle.rule_gmm.m);
    assert_eq!(parsed.rule_gmm.n, bundle.rule_gmm.n);
    assert!((parsed.rule_gmm.threshold - bundle.rule_gmm.threshold).abs() < 1e-12);
    assert_eq!(parsed.gmm_multi.n_components, bundle.gmm_multi.n_components);
    let probe = [[0.2, 1.5, 0.1, 2.0, 0.05, 0.3, 2.5, 0.1, 1.2, 1.8, 1.6, 1.4]];
    let s_orig = bundle.gmm_multi.score_window(&probe).expect("orig score");
    let s_parsed = parsed.gmm_multi.score_window(&probe).expect("parsed score");
    assert!((s_orig - s_parsed).abs() < 1e-12);
}

// ---------- 11. Security, NaN, Config, FIFO, and MidCallHijack Regression Tests ----------

#[test]
fn config_and_synth_overflow_bounds_reject_malformed_parameters() {
    // Tiny window_s that rounds to 0 samples must fail validation (no div-by-zero)
    let tiny_win = CarrierConfig {
        window_s: 1e-9,
        ..CarrierConfig::default()
    };
    assert!(tiny_win.validate().is_err());

    // Duplicate or decreasing threshold_freqs_hz must fail validation (no 0/0 NaN)
    let dup_freqs = CarrierConfig {
        threshold_freqs_hz: vec![500.0, 1000.0, 1000.0, 4000.0, 8000.0],
        ..CarrierConfig::default()
    };
    assert!(dup_freqs.validate().is_err());

    let dec_freqs = CarrierConfig {
        threshold_freqs_hz: vec![500.0, 2000.0, 1000.0, 4000.0, 8000.0],
        ..CarrierConfig::default()
    };
    assert!(dec_freqs.validate().is_err());

    // Excessive clock_tolerance must fail validation
    let bad_tol = DetectorConfig {
        clock_tolerance: 11,
        ..DetectorConfig::default()
    };
    assert!(bad_tol.validate(16_000).is_err());

    let neg_tol = DetectorConfig {
        clock_tolerance: -1,
        ..DetectorConfig::default()
    };
    assert!(neg_tol.validate(16_000).is_err());

    // Overflowing synthetic duration never panics or OOMs
    assert!(synthesize_speech(usize::MAX, 16_000, 140.0, "overflow").is_empty());
    assert!(synthesize_speech(10_000, 16_000, 140.0, "too-long").is_empty());

    // Excessive side_seconds rejected by train_and_calibrate
    let bad_train = TrainingConfig {
        corpus: CorpusSource::Synthetic {
            train_speakers: 2,
            dev_speakers: 1,
            test_speakers: 1,
            sides_per_speaker: 1,
            side_seconds: 1_000,
        },
        ..TrainingConfig::default()
    };
    assert!(train_and_calibrate(&bad_train).is_err());
}

#[test]
fn gmm_nan_guard_and_strict_json_validation() {
    let mut pos = Vec::new();
    let mut neg = Vec::new();
    for i in 0..16 {
        let f = i as f64 * 0.05;
        pos.push([
            0.6 + f,
            2.0,
            0.2,
            2.5,
            0.1,
            0.4,
            3.0,
            0.2,
            2.0,
            2.0,
            2.0,
            2.0,
        ]);
        neg.push([
            -0.1 - f,
            -0.5,
            -0.05,
            -0.3,
            -0.05,
            -0.1,
            -0.4,
            -0.1,
            -0.3,
            -0.2,
            -0.2,
            -0.2,
        ]);
    }
    let gmm = GmmDetector::fit(&pos, &neg, 2, 123).expect("fit");

    // Extreme/non-finite features must NEVER produce NaN
    for extreme in [
        [1e200; FEATURE_DIM],
        [-1e200; FEATURE_DIM],
        [f64::NAN; FEATURE_DIM],
        [f64::INFINITY; FEATURE_DIM],
        [f64::NEG_INFINITY; FEATURE_DIM],
    ] {
        let s = gmm.score_one(&extreme);
        assert!(s.is_finite(), "Extreme feature yielded non-finite LLR: {s}");
    }

    // Strict JSON validation: reject zero/negative scale, zero/negative covariance, negative/zero weights
    let base_val: serde_json::Value =
        serde_json::from_str(&gmm.to_json_string().expect("json")).expect("parse value");

    // 1. Zero scaler.scale
    let mut bad_scale = base_val.clone();
    bad_scale["scaler"]["scale"][0] = serde_json::json!(0.0);
    assert!(GmmDetector::from_json_str(&bad_scale.to_string()).is_err());

    // 2. Negative scaler.scale
    let mut neg_scale = base_val.clone();
    neg_scale["scaler"]["scale"][3] = serde_json::json!(-1.0);
    assert!(GmmDetector::from_json_str(&neg_scale.to_string()).is_err());

    // 3. Zero covariance
    let mut zero_cov = base_val.clone();
    zero_cov["gmm_present"]["covariances"][0][0] = serde_json::json!(0.0);
    assert!(GmmDetector::from_json_str(&zero_cov.to_string()).is_err());

    // 4. Negative covariance
    let mut neg_cov = base_val.clone();
    neg_cov["gmm_absent"]["covariances"][0][2] = serde_json::json!(-0.5);
    assert!(GmmDetector::from_json_str(&neg_cov.to_string()).is_err());

    // 5. Negative weight
    let mut neg_w = base_val.clone();
    neg_w["gmm_present"]["weights"][0] = serde_json::json!(-0.1);
    assert!(GmmDetector::from_json_str(&neg_w.to_string()).is_err());

    // 6. All-zero weights
    let mut zero_w = base_val.clone();
    zero_w["gmm_present"]["weights"] = serde_json::json!([0.0, 0.0]);
    assert!(GmmDetector::from_json_str(&zero_w.to_string()).is_err());

    // 7. Mismatched n_components
    let mut bad_k = base_val;
    bad_k["n_components"] = serde_json::json!(5);
    assert!(GmmDetector::from_json_str(&bad_k.to_string()).is_err());
}

#[test]
fn read_wav_bounded_take_blocks_infinite_stream_and_oversized_files() {
    #[cfg(unix)]
    {
        // /dev/zero has metadata().len() == 0 yet streams infinitely; bounded .take() must reject cleanly
        let err = phase_auth_core::read_wav_mono_16k(std::path::Path::new("/dev/zero"));
        assert!(err.is_err(), "/dev/zero must be rejected by bounded reader");
        assert!(
            err.unwrap_err().contains("exceeds maximum allowed size"),
            "Expected size-cap error on /dev/zero"
        );
    }
}

#[test]
fn mid_call_hijack_uses_window_samples_not_sample_rate() {
    // Non-1.0 s window (0.5 s = 8000 samples at 16 kHz)
    let carrier = CarrierConfig {
        window_s: 0.5,
        ..CarrierConfig::default()
    };
    let det_cfg = DetectorConfig::default();
    let atk_cfg = AttackConfig::default();
    let rule = MOfNRule {
        threshold: 0.9487,
        m: 3,
        n: 4,
    };
    let ctx = CallContext::from_passphrase("half-sec-hijack", 11, 22, 1_500_000);
    // 6 seconds = 12 half-second windows; hijack at window 6 (3.0 s, NOT 6.0 s!)
    let xa = synthesize_speech(6, carrier.fs, 132.0, "half-sec-a");
    let xb = synthesize_speech(6, carrier.fs, 194.0, "half-sec-b");

    let res = simulate_mutual_call(
        &xa,
        &xb,
        &ctx,
        MutualScenario::MidCallHijack,
        ChannelKind::Clean,
        ChannelMode::FastApprox,
        DEFAULT_MAX_DELAY_S,
        &carrier,
        &det_cfg,
        &atk_cfg,
        &AnalyticDetector,
        rule,
        Some(6),
        42,
    )
    .expect("half-second hijack");

    assert_eq!(res.n_windows, 12);
    assert_eq!(res.hijack_second, Some(6));
    assert!(
        res.hijack_detection_delay_s.is_some(),
        "Expected hijack at window 6 (3.0 s) to be detected inside 12 half-second windows"
    );
}

#[test]
fn benchmark_skips_unused_splits_and_reuses_gmm_multi_scores() {
    let train_cfg = TrainingConfig {
        seed: 99,
        corpus: CorpusSource::Synthetic {
            train_speakers: 2,
            dev_speakers: 1,
            test_speakers: 0, // zero test speakers during training works cleanly!
            sides_per_speaker: 1,
            side_seconds: 6,
        },
        ..TrainingConfig::default()
    };
    let bundle = train_and_calibrate(&train_cfg).expect("train");
    assert_eq!(bundle.train_speakers, 2);
    assert_eq!(bundle.dev_speakers, 1);

    let bench_cfg = phase_auth_core::BenchmarkConfig {
        corpus: CorpusSource::Synthetic {
            train_speakers: bundle.train_speakers,
            dev_speakers: bundle.dev_speakers,
            test_speakers: 2,
            sides_per_speaker: 1,
            side_seconds: 6,
        },
        channels: vec![ChannelKind::Clean, ChannelKind::Opus16k],
        attack_channels: vec![ChannelKind::Clean],
        attack_kinds: vec![AttackKind::Unmarked, AttackKind::Reflection],
        ..phase_auth_core::BenchmarkConfig::default()
    };
    let report = phase_auth_core::run_benchmark(&bundle, &bench_cfg).expect("benchmark");
    assert_eq!(report.gmm_ablation.len(), 2);
    for abl in &report.gmm_ablation {
        let row = report
            .channels
            .iter()
            .find(|r| r.channel == abl.channel && r.detector == "gmm")
            .expect("gmm row");
        assert!(
            (row.win_eer_pct - abl.gmm_multichannel_eer_pct).abs() < 1e-9,
            "Ablation EER must match reused gmm_multi EER"
        );
    }
}
