//! Pure-Rust CLI for the Phase-Auth engine.
//!
//! Subcommands:
//!   train       Fit gmm_multi + gmm_clean and calibrate M-of-N rules -> JSON bundle
//!   benchmark   Run Rayon-parallel 14-channel & 8-attack sweep -> summary.json + CSVs
//!   verify      Verify a WAV file with a trained bundle (or analytic baseline)
//!   speed       Profile per-window (1.0 s) feature extraction + Dual-GMM inference latency

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;
use std::str::FromStr;
use std::time::Instant;

use phase_auth_core::{
    ALL_ATTACKS, ATTACK_EVAL_CHANNELS, AnalyticDetector, AttackConfig, AttackKind, BenchmarkConfig,
    CallContext, CarrierConfig, ChannelKind, ChannelMode, CorpusSource, DEFAULT_MAX_DELAY_S,
    DEFAULT_N_X, DEFAULT_N_Y, DEFAULT_SECRET_KEY, DEFAULT_SEED, DEFAULT_START_WINDOW, Detector,
    DetectorConfig, Direction, GmmDetector, MAX_SYNTH_DURATION_S, MOfNRule, STALE_INACTIVE_LIMIT,
    TEST_CHANNELS, TrainedBundle, TrainingConfig, apply_channel, embed_signal,
    extract_signal_features, generate_attack, key_fingerprint, read_wav_mono_16k, run_benchmark,
    sliding_status, synthesize_speech, train_and_calibrate,
};

const MAX_CLI_SPEAKERS: usize = 500;
const MAX_CLI_SIDES: usize = 100;
const MAX_CLI_COMPONENTS: usize = 64;
const MAX_CLI_SPEED_WINDOWS: usize = MAX_SYNTH_DURATION_S;

fn usage() {
    eprintln!(
        "phase-auth — Pure-Rust Phase-Auth Core CLI\n\n\
         USAGE:\n\
         \x20 phase-auth train [OPTIONS]\n\
         \x20 phase-auth benchmark [OPTIONS]\n\
         \x20 phase-auth verify --wav <FILE> [OPTIONS]\n\
         \x20 phase-auth speed [OPTIONS]\n\n\
         TRAIN OPTIONS:\n\
         \x20 --out <PATH>            Output TrainedBundle JSON path (default: trained_bundle.json)\n\
         \x20 --wav-dir <DIR>         Optional WAV corpus directory (else synthetic multi-speaker)\n\
         \x20 --train-speakers <N>    Synthetic train speakers (default: 10)\n\
         \x20 --dev-speakers <N>      Synthetic dev speakers (default: 6)\n\
         \x20 --sides <N>             Sides per speaker (default: 2)\n\
         \x20 --seconds <N>           Duration per side in seconds (default: 12)\n\
         \x20 --components <K>        GMM components per class (default: 8)\n\
         \x20 --seed <U64>            Deterministic seed (default: {DEFAULT_SEED})\n\
         \x20 --ffmpeg                Use ffmpeg codec roundtrip when available\n\n\
         BENCHMARK OPTIONS:\n\
         \x20 --model <PATH>          Existing TrainedBundle JSON (trains one if omitted)\n\
         \x20 --out-dir <DIR>         Directory for summary.json + CSVs (default: benchmark_out)\n\
         \x20 --wav-dir <DIR>         Optional WAV corpus directory\n\
         \x20 --test-speakers <N>     Synthetic test speakers (default: 8)\n\
         \x20 --sides <N>             Sides per speaker (default: 2)\n\
         \x20 --seconds <N>           Duration per side in seconds (default: 12)\n\
         \x20 --ffmpeg                Use ffmpeg codec roundtrip when available\n\n\
         VERIFY OPTIONS:\n\
         \x20 --wav <PATH>            Input WAV file to verify\n\
         \x20 --model <PATH>          TrainedBundle JSON (uses AnalyticDetector if omitted)\n\
         \x20 --key <STRING>          Shared session passphrase\n\
         \x20 --direction <a_to_b|b_to_a>  Expected direction (default: a_to_b)\n\
         \x20 --nx <U64>              Call counter n_X (default: {DEFAULT_N_X})\n\
         \x20 --ny <U64>              Call counter n_Y (default: {DEFAULT_N_Y})\n\
         \x20 --start-window <I64>    Start window index (default: {DEFAULT_START_WINDOW})\n\
         \x20 --embed-first           Embed genuine pattern before verification (demo/test)\n\
         \x20 --attack <KIND>         Apply A1-A5 attack before verification\n\
         \x20 --channel <KIND>        Apply simulated channel before verification (default: clean)\n\
         \x20 --json                  Print full JSON output\n\n\
         SPEED OPTIONS:\n\
         \x20 --windows <N>           Number of 1.0 s windows to time (default: 30)\n\
         \x20 --model <PATH>          Optional TrainedBundle JSON (fits quick K=8 GMM if omitted)\n\
         \x20 --json                  Print JSON latency summary"
    );
}

fn next_val(args: &[String], idx: &mut usize, flag: &str) -> Result<String, String> {
    if *idx + 1 >= args.len() {
        return Err(format!("Missing value for {flag}"));
    }
    *idx += 1;
    Ok(args[*idx].clone())
}

fn parse_num<T: FromStr>(val: &str, flag: &str) -> Result<T, String> {
    val.parse::<T>()
        .map_err(|_| format!("Invalid value '{val}' for {flag}"))
}

fn cmd_train(args: &[String]) -> Result<(), String> {
    let mut out_path = PathBuf::from("trained_bundle.json");
    let mut wav_dir: Option<PathBuf> = None;
    let mut train_speakers = 10usize;
    let mut dev_speakers = 6usize;
    let mut sides_per_speaker = 2usize;
    let mut side_seconds = 12usize;
    let mut gmm_components = 8usize;
    let mut seed = DEFAULT_SEED;
    let mut channel_mode = ChannelMode::FastApprox;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => out_path = PathBuf::from(next_val(args, &mut i, "--out")?),
            "--wav-dir" => wav_dir = Some(PathBuf::from(next_val(args, &mut i, "--wav-dir")?)),
            "--train-speakers" => {
                let v = next_val(args, &mut i, "--train-speakers")?;
                train_speakers = parse_num(&v, "--train-speakers")?;
            }
            "--dev-speakers" => {
                let v = next_val(args, &mut i, "--dev-speakers")?;
                dev_speakers = parse_num(&v, "--dev-speakers")?;
            }
            "--sides" => {
                let v = next_val(args, &mut i, "--sides")?;
                sides_per_speaker = parse_num(&v, "--sides")?;
            }
            "--seconds" => {
                let v = next_val(args, &mut i, "--seconds")?;
                side_seconds = parse_num(&v, "--seconds")?;
            }
            "--components" => {
                let v = next_val(args, &mut i, "--components")?;
                gmm_components = parse_num(&v, "--components")?;
            }
            "--seed" => {
                let v = next_val(args, &mut i, "--seed")?;
                seed = parse_num(&v, "--seed")?;
            }
            "--ffmpeg" => channel_mode = ChannelMode::FfmpegOrApprox,
            "-h" | "--help" => {
                usage();
                return Ok(());
            }
            other => return Err(format!("Unknown train option: {other}")),
        }
        i += 1;
    }

    if !(1..=MAX_CLI_SPEAKERS).contains(&train_speakers)
        || !(1..=MAX_CLI_SPEAKERS).contains(&dev_speakers)
    {
        return Err(format!(
            "--train-speakers and --dev-speakers must be in 1..={MAX_CLI_SPEAKERS}"
        ));
    }
    if !(1..=MAX_CLI_SIDES).contains(&sides_per_speaker) {
        return Err(format!("--sides must be in 1..={MAX_CLI_SIDES}"));
    }
    if !(2..=MAX_SYNTH_DURATION_S).contains(&side_seconds) {
        return Err(format!("--seconds must be in 2..={MAX_SYNTH_DURATION_S}"));
    }
    if !(1..=MAX_CLI_COMPONENTS).contains(&gmm_components) {
        return Err(format!("--components must be in 1..={MAX_CLI_COMPONENTS}"));
    }

    let corpus = match wav_dir {
        Some(dir) => CorpusSource::WavDirectory { dir, side_seconds },
        None => CorpusSource::Synthetic {
            train_speakers,
            dev_speakers,
            test_speakers: 4,
            sides_per_speaker,
            side_seconds,
        },
    };

    let det_cfg = DetectorConfig {
        gmm_components,
        ..DetectorConfig::default()
    };

    let cfg = TrainingConfig {
        seed,
        carrier: CarrierConfig::default(),
        detector: det_cfg,
        attacks: AttackConfig::default(),
        channel_mode,
        max_delay_s: DEFAULT_MAX_DELAY_S,
        corpus,
    };

    let t0 = Instant::now();
    let bundle = train_and_calibrate(&cfg)?;
    bundle.save_json(&out_path)?;
    let elapsed = t0.elapsed().as_secs_f64();

    let m = &bundle.dev_metrics;
    println!("Phase-Auth training & dev calibration complete in {elapsed:.2}s");
    println!(
        "  Train windows : {} pos, {} neg (7 TRAIN_CHANNELS)",
        m.n_train_pos_windows, m.n_train_neg_windows
    );
    println!(
        "  Dev windows   : {} pos, {} neg",
        m.n_dev_pos_windows, m.n_dev_neg_windows
    );
    println!(
        "  GMM multi     : K={}, present_iter={} (conv={}), absent_iter={} (conv={})",
        bundle.gmm_multi.n_components,
        bundle.gmm_multi.gmm_present.n_iter,
        bundle.gmm_multi.gmm_present.converged,
        bundle.gmm_multi.gmm_absent.n_iter,
        bundle.gmm_multi.gmm_absent.converged
    );
    println!(
        "  Dev GMM       : AUC={:.4}, EER={:.2}%, Call FRR={:.2}%, Call FAR={:.2}%, TTA={}s",
        m.gmm_dev_auc,
        100.0 * m.gmm_dev_eer,
        100.0 * m.gmm_dev_call_frr,
        100.0 * m.gmm_dev_call_far,
        m.gmm_dev_tta_s
            .map(|v| format!("{v:.2}"))
            .unwrap_or_else(|| "-".to_string())
    );
    println!(
        "  Dev Corr      : AUC={:.4}, EER={:.2}%",
        m.corr_dev_auc,
        100.0 * m.corr_dev_eer
    );
    println!(
        "  Rule (GMM)    : M={}/{}, threshold={:.4}",
        bundle.rule_gmm.m, bundle.rule_gmm.n, bundle.rule_gmm.threshold
    );
    println!(
        "  Rule (Corr)   : M={}/{}, threshold={:.4}",
        bundle.rule_correlation.m, bundle.rule_correlation.n, bundle.rule_correlation.threshold
    );
    println!("  Saved bundle  : {}", out_path.display());
    Ok(())
}

fn cmd_benchmark(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<PathBuf> = None;
    let mut out_dir = PathBuf::from("benchmark_out");
    let mut wav_dir: Option<PathBuf> = None;
    let mut test_speakers = 8usize;
    let mut sides_per_speaker = 2usize;
    let mut side_seconds = 12usize;
    let mut channel_mode = ChannelMode::FastApprox;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => model_path = Some(PathBuf::from(next_val(args, &mut i, "--model")?)),
            "--out-dir" => out_dir = PathBuf::from(next_val(args, &mut i, "--out-dir")?),
            "--wav-dir" => wav_dir = Some(PathBuf::from(next_val(args, &mut i, "--wav-dir")?)),
            "--test-speakers" => {
                let v = next_val(args, &mut i, "--test-speakers")?;
                test_speakers = parse_num(&v, "--test-speakers")?;
            }
            "--sides" => {
                let v = next_val(args, &mut i, "--sides")?;
                sides_per_speaker = parse_num(&v, "--sides")?;
            }
            "--seconds" => {
                let v = next_val(args, &mut i, "--seconds")?;
                side_seconds = parse_num(&v, "--seconds")?;
            }
            "--ffmpeg" => channel_mode = ChannelMode::FfmpegOrApprox,
            "-h" | "--help" => {
                usage();
                return Ok(());
            }
            other => return Err(format!("Unknown benchmark option: {other}")),
        }
        i += 1;
    }

    if !(1..=MAX_CLI_SPEAKERS).contains(&test_speakers) {
        return Err(format!("--test-speakers must be in 1..={MAX_CLI_SPEAKERS}"));
    }
    if !(1..=MAX_CLI_SIDES).contains(&sides_per_speaker) {
        return Err(format!("--sides must be in 1..={MAX_CLI_SIDES}"));
    }
    if !(2..=MAX_SYNTH_DURATION_S).contains(&side_seconds) {
        return Err(format!("--seconds must be in 2..={MAX_SYNTH_DURATION_S}"));
    }

    let t0 = Instant::now();
    let (bundle, corpus) = match model_path {
        Some(p) => {
            let b = TrainedBundle::load_json(&p)?;
            // Start synthetic test speaker IDs strictly after bundle's train + dev speakers
            // to guarantee zero speaker leakage.
            let c = match wav_dir {
                Some(dir) => CorpusSource::WavDirectory { dir, side_seconds },
                None => CorpusSource::Synthetic {
                    train_speakers: b.train_speakers,
                    dev_speakers: b.dev_speakers,
                    test_speakers,
                    sides_per_speaker,
                    side_seconds,
                },
            };
            (b, c)
        }
        None => {
            println!("No --model provided; training bundle first...");
            let c = match wav_dir {
                Some(dir) => CorpusSource::WavDirectory { dir, side_seconds },
                None => CorpusSource::Synthetic {
                    train_speakers: 8,
                    dev_speakers: 4,
                    test_speakers,
                    sides_per_speaker,
                    side_seconds,
                },
            };
            let train_cfg = TrainingConfig {
                corpus: c.clone(),
                channel_mode,
                ..TrainingConfig::default()
            };
            let b = train_and_calibrate(&train_cfg)?;
            b.save_json(&out_dir.join("trained_bundle.json"))?;
            (b, c)
        }
    };

    let bench_cfg = BenchmarkConfig {
        corpus,
        attacks: AttackConfig::default(),
        channel_mode,
        max_delay_s: DEFAULT_MAX_DELAY_S,
        channels: TEST_CHANNELS.to_vec(),
        attack_channels: ATTACK_EVAL_CHANNELS.to_vec(),
        attack_kinds: ALL_ATTACKS.to_vec(),
    };

    let report = run_benchmark(&bundle, &bench_cfg)?;
    report.write_outputs(&out_dir)?;
    let elapsed = t0.elapsed().as_secs_f64();

    println!("Phase-Auth 14-channel + 8-attack benchmark complete in {elapsed:.2}s");
    println!(
        "Quality ({} sides): mag_corr_mean={:.4} (min {:.4}), pesq_proxy_mean={:.3}",
        report.quality.n_sides,
        report.quality.mag_corr_mean,
        report.quality.mag_corr_min,
        report.quality.pesq_wb_proxy_mean
    );
    println!("\nChannel           | Corr EER% | GMM EER% | GMM AUC | Call FRR% | Call FAR%");
    println!("------------------+-----------+----------+---------+-----------+----------");
    for ch in &bench_cfg.channels {
        let c = report
            .channels
            .iter()
            .find(|r| r.channel == *ch && r.detector == "correlation");
        let g = report
            .channels
            .iter()
            .find(|r| r.channel == *ch && r.detector == "gmm");
        if let (Some(c), Some(g)) = (c, g) {
            println!(
                "{:<17} | {:>8.2}% | {:>7.2}% | {:>7.4} | {:>8.2}% | {:>8.2}%",
                ch.as_str(),
                c.win_eer_pct,
                g.win_eer_pct,
                g.win_auc,
                g.call_frr_pct,
                g.call_far_pct
            );
        }
    }
    println!("\nOutputs written to {}", out_dir.display());
    Ok(())
}

fn cmd_verify(args: &[String]) -> Result<(), String> {
    let mut wav_path: Option<PathBuf> = None;
    let mut model_path: Option<PathBuf> = None;
    let mut session_key = DEFAULT_SECRET_KEY.to_string();
    let mut direction = Direction::AToB;
    let mut n_x = DEFAULT_N_X;
    let mut n_y = DEFAULT_N_Y;
    let mut start_window = DEFAULT_START_WINDOW;
    let mut embed_first = false;
    let mut attack: Option<AttackKind> = None;
    let mut channel = ChannelKind::Clean;
    let mut json_out = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--wav" => wav_path = Some(PathBuf::from(next_val(args, &mut i, "--wav")?)),
            "--model" => model_path = Some(PathBuf::from(next_val(args, &mut i, "--model")?)),
            "--key" => session_key = next_val(args, &mut i, "--key")?,
            "--direction" => {
                let v = next_val(args, &mut i, "--direction")?;
                direction = match v.to_ascii_lowercase().as_str() {
                    "a_to_b" | "a->b" | "ab" => Direction::AToB,
                    "b_to_a" | "b->a" | "ba" => Direction::BToA,
                    _ => {
                        return Err(format!(
                            "Invalid direction '{v}'; expected a_to_b or b_to_a"
                        ));
                    }
                };
            }
            "--nx" => {
                let v = next_val(args, &mut i, "--nx")?;
                n_x = parse_num(&v, "--nx")?;
            }
            "--ny" => {
                let v = next_val(args, &mut i, "--ny")?;
                n_y = parse_num(&v, "--ny")?;
            }
            "--start-window" => {
                let v = next_val(args, &mut i, "--start-window")?;
                start_window = parse_num(&v, "--start-window")?;
            }
            "--embed-first" => embed_first = true,
            "--attack" => {
                let v = next_val(args, &mut i, "--attack")?;
                attack = Some(AttackKind::from_str(&v)?);
            }
            "--channel" => {
                let v = next_val(args, &mut i, "--channel")?;
                channel = ChannelKind::from_str(&v)?;
            }
            "--json" => json_out = true,
            "-h" | "--help" => {
                usage();
                return Ok(());
            }
            other => return Err(format!("Unknown verify option: {other}")),
        }
        i += 1;
    }

    let wav_path = wav_path.ok_or_else(|| "Missing required --wav <FILE> argument".to_string())?;
    let (raw_samples, orig_sr) = read_wav_mono_16k(&wav_path)?;

    let (carrier_cfg, det_cfg, rule, bundle_opt) = match model_path {
        Some(p) => {
            let b = TrainedBundle::load_json(&p)?;
            (b.carrier.clone(), b.detector.clone(), b.rule_gmm, Some(b))
        }
        None => (
            CarrierConfig::default(),
            DetectorConfig::default(),
            MOfNRule::default(),
            None,
        ),
    };

    let ctx = CallContext::from_passphrase(&session_key, n_x, n_y, start_window);
    let mut rng = phase_auth_core::KeyedRng::from_tag("cli-verify");

    let tx = if let Some(atk) = attack {
        generate_attack(
            &raw_samples,
            &ctx,
            direction,
            atk,
            &carrier_cfg,
            &AttackConfig::default(),
            &mut rng,
            None,
        )?
    } else if embed_first {
        embed_signal(&raw_samples, &ctx, direction, &carrier_cfg, None)?
    } else {
        raw_samples
    };

    let rx = apply_channel(
        &tx,
        channel,
        carrier_cfg.fs,
        DEFAULT_MAX_DELAY_S,
        ChannelMode::FastApprox,
        &mut rng,
    )?;

    let t0 = Instant::now();
    let feats = extract_signal_features(&rx, &ctx, direction, &carrier_cfg, &det_cfg, None)?;
    let detector: &dyn Detector = match &bundle_opt {
        Some(b) => &b.gmm_multi,
        None => &AnalyticDetector,
    };

    let mut active = Vec::with_capacity(feats.len());
    let mut scores = Vec::with_capacity(feats.len());
    for wf in &feats {
        active.push(wf.active);
        if wf.active {
            scores.push(Some(detector.score_window(&wf.candidates)?));
        } else {
            scores.push(None);
        }
    }
    let trace = sliding_status(&active, &scores, rule, Some(STALE_INACTIVE_LIMIT));
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let post_warmup: Vec<_> = trace
        .iter()
        .filter(|p| p.status != phase_auth_core::EndpointStatus::WarmingUp)
        .collect();
    let verified_count = post_warmup
        .iter()
        .filter(|p| p.status == phase_auth_core::EndpointStatus::Verified)
        .count();
    let verified_pct = if post_warmup.is_empty() {
        0.0
    } else {
        100.0 * (verified_count as f64) / (post_warmup.len() as f64)
    };
    let verdict = if !post_warmup.is_empty() && verified_pct >= 50.0 {
        "VERIFIED"
    } else {
        "REJECTED"
    };

    if json_out {
        let payload = serde_json::json!({
            "file": wav_path.display().to_string(),
            "orig_sample_rate": orig_sr,
            "key_fingerprint": key_fingerprint(&ctx.key),
            "direction": direction.label(),
            "channel": channel.as_str(),
            "detector": if bundle_opt.is_some() { "gmm_multi" } else { "analytic" },
            "rule": rule,
            "n_windows": feats.len(),
            "verified_pct": (verified_pct * 100.0).round() / 100.0,
            "verdict": verdict,
            "elapsed_ms": (elapsed_ms * 100.0).round() / 100.0,
            "windows": trace,
        });
        let text = serde_json::to_string_pretty(&payload)
            .map_err(|e| format!("Failed to format JSON: {e}"))?;
        println!("{text}");
    } else {
        println!(
            "File: {} ({orig_sr} Hz -> 16 kHz, {} windows)",
            wav_path.display(),
            feats.len()
        );
        println!(
            "Verdict: {verdict} ({verified_pct:.1}% post-warmup verified, rule M={}/{}, theta={:.4}, {elapsed_ms:.2} ms)",
            rule.m, rule.n, rule.threshold
        );
        for (idx, pt) in trace.iter().enumerate() {
            let sc = pt
                .score
                .map(|v| format!("{v:>7.3}"))
                .unwrap_or_else(|| "    n/a".to_string());
            println!(
                "  win {:>2} | active={:<5} | score={} | pass={}/{:<2} | {:?}",
                idx, pt.active, sc, pt.recent_pass_count, pt.recent_window_count, pt.status
            );
        }
    }
    Ok(())
}

fn cmd_speed(args: &[String]) -> Result<(), String> {
    let mut n_windows = 30usize;
    let mut model_path: Option<PathBuf> = None;
    let mut json_out = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--windows" => {
                let v = next_val(args, &mut i, "--windows")?;
                n_windows = parse_num(&v, "--windows")?;
            }
            "--model" => model_path = Some(PathBuf::from(next_val(args, &mut i, "--model")?)),
            "--json" => json_out = true,
            "-h" | "--help" => {
                usage();
                return Ok(());
            }
            other => return Err(format!("Unknown speed option: {other}")),
        }
        i += 1;
    }
    if !(1..=MAX_CLI_SPEED_WINDOWS).contains(&n_windows) {
        return Err(format!("--windows must be in 1..={MAX_CLI_SPEED_WINDOWS}"));
    }

    let carrier = CarrierConfig::default();
    let det_cfg = DetectorConfig::default();
    let ctx = CallContext::from_passphrase(
        DEFAULT_SECRET_KEY,
        DEFAULT_N_X,
        DEFAULT_N_Y,
        DEFAULT_START_WINDOW,
    );

    let speech = synthesize_speech(n_windows, carrier.fs, 142.0, "phase-auth|speed-bench");
    let marked = embed_signal(&speech, &ctx, Direction::AToB, &carrier, None)?;

    let gmm: GmmDetector = match model_path {
        Some(p) => TrainedBundle::load_json(&p)?.gmm_multi,
        None => {
            // Fit a quick K=8 GMM on synthetic 12-D features so inference benchmarks a real K=8 model
            let pos_wf = extract_signal_features(
                &marked[..carrier.fs * 10.min(n_windows)],
                &ctx,
                Direction::AToB,
                &carrier,
                &det_cfg,
                None,
            )?;
            let neg_wf = extract_signal_features(
                &speech[..carrier.fs * 10.min(n_windows)],
                &ctx,
                Direction::AToB,
                &carrier,
                &det_cfg,
                None,
            )?;
            let mut pos_v: Vec<_> = pos_wf.iter().map(|w| w.center_features()).collect();
            let mut neg_v: Vec<_> = neg_wf.iter().map(|w| w.center_features()).collect();
            while pos_v.len() < det_cfg.gmm_components {
                pos_v.push(pos_v[0]);
            }
            while neg_v.len() < det_cfg.gmm_components {
                neg_v.push(neg_v[0]);
            }
            GmmDetector::fit(&pos_v, &neg_v, det_cfg.gmm_components, DEFAULT_SEED)?
        }
    };

    // Warmup 1 window
    let _ = extract_signal_features(
        &marked[..carrier.fs],
        &ctx,
        Direction::AToB,
        &carrier,
        &det_cfg,
        None,
    )?;

    // Timed feature extraction across n_windows (single-threaded latency per 1.0 s window)
    let t_ext = Instant::now();
    let feats = extract_signal_features(&marked, &ctx, Direction::AToB, &carrier, &det_cfg, None)?;
    let extract_total_ms = t_ext.elapsed().as_secs_f64() * 1000.0;

    // Timed GMM LLR inference (repeated 1000x over the extracted windows for accurate microsecond timing)
    let gmm_reps = 1000usize;
    let t_gmm = Instant::now();
    let mut checksum = 0.0_f64;
    for _ in 0..gmm_reps {
        for wf in &feats {
            if wf.active {
                checksum += gmm.score_window(&wf.candidates)?;
            }
        }
    }
    let gmm_total_ms = t_gmm.elapsed().as_secs_f64() * 1000.0;

    let active_wins = feats.iter().filter(|w| w.active).count().max(1);
    let extract_ms_per_win = extract_total_ms / (n_windows as f64);
    let gmm_ms_per_win = gmm_total_ms / ((active_wins * gmm_reps) as f64);
    let total_ms_per_win = extract_ms_per_win + gmm_ms_per_win;
    let realtime_factor = 1000.0 / total_ms_per_win.max(1e-9);

    if json_out {
        let payload = serde_json::json!({
            "windows": n_windows,
            "active_windows": active_wins,
            "gmm_components": gmm.n_components,
            "extract_ms_per_window": (extract_ms_per_win * 1000.0).round() / 1000.0,
            "gmm_ms_per_window": (gmm_ms_per_win * 100_000.0).round() / 100_000.0,
            "total_ms_per_window": (total_ms_per_win * 1000.0).round() / 1000.0,
            "realtime_factor": (realtime_factor * 10.0).round() / 10.0,
            "checksum": checksum,
        });
        let text = serde_json::to_string_pretty(&payload)
            .map_err(|e| format!("Failed to serialize speed JSON: {e}"))?;
        println!("{text}");
    } else {
        println!(
            "Phase-Auth single-thread speed ({n_windows} x 1.0 s windows, K={} Dual-GMM):",
            gmm.n_components
        );
        println!("  Feature extraction : {extract_ms_per_win:.3} ms / window");
        println!("  Dual-GMM inference : {gmm_ms_per_win:.5} ms / window");
        println!(
            "  Total end-to-end   : {total_ms_per_win:.3} ms / window ({realtime_factor:.1}x real-time)"
        );
        // Prevent dead-code elimination of the GMM loop
        if checksum.is_nan() {
            return Err("Unexpected NaN in GMM scoring".to_string());
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || matches!(args[0].as_str(), "-h" | "--help" | "help") {
        usage();
        return ExitCode::SUCCESS;
    }

    let res = match args[0].as_str() {
        "train" => cmd_train(&args[1..]),
        "benchmark" => cmd_benchmark(&args[1..]),
        "verify" => cmd_verify(&args[1..]),
        "speed" => cmd_speed(&args[1..]),
        other => Err(format!(
            "Unknown subcommand '{other}'. Run with --help for usage."
        )),
    };

    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
