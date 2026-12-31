//! Pure-Rust Phase-Auth Core Engine.
//!
//! Provides keyed Blauert-Laws all-pass phase watermarking, blind order-16 LPC-STFT
//! 12-D feature extraction with public decoy normalization, a pure-Rust Dual-GMM EM
//! trainer & LLR scorer, exact ROC EER/AUC and M-of-N calibration, all 14 telephony/VoIP
//! channels, all 8 A1–A5 attacks, two-way mutual call verification, and a hardened
//! pure-Rust RIFF/WAVE parser.

pub mod attacks;
pub mod channels;
pub mod config;
pub mod dsp;
pub mod features;
pub mod gmm;
pub mod keys;
pub mod metrics;
pub mod mutual;
pub mod trainer;
pub mod wav;

pub use attacks::{generate_attack, griffin_lim_resynth};
pub use channels::{ChannelMode, apply_channel, ffmpeg_available};
pub use config::{
    ALL_ATTACKS, ATTACK_EVAL_CHANNELS, AttackConfig, AttackKind, CarrierConfig, ChannelKind,
    DEFAULT_MAX_DELAY_S, DEFAULT_SAMPLE_RATE, DEFAULT_SEED, DetectorConfig, GMM_ABSENT_ATTACKS,
    MAX_CLOCK_TOLERANCE, MAX_SYNTH_DURATION_S, MOfNRule, TEST_CHANNELS, TRAIN_CHANNELS,
};
pub use dsp::{
    AllPassFilter, BiquadSection, FftPlan, SosFilter, active_frame_starts, blauert_threshold_ms,
    decoy_filters, embed_signal, filter_from_rng, fit_duration, hann_window, levinson_durbin,
    lpc_residual, normalize_peak, radius_for_group_delay, synthesize_speaker_speech,
    synthesize_speech, window_filter,
};
pub use features::{
    FEATURE_DIM, FEATURE_NAMES, SUBBANDS_HZ, WindowFeatures, extract_signal_features,
};
pub use gmm::{
    AnalyticDetector, CorrelationDetector, DEFAULT_GMM_MAX_ITER, DEFAULT_GMM_REG_COVAR,
    DEFAULT_GMM_TOL, Detector, DiagonalGmm, GmmDetector, RandomDetector, StandardScaler,
};
pub use keys::{
    CallContext, DEFAULT_N_X, DEFAULT_N_Y, DEFAULT_SECRET_KEY, DEFAULT_START_WINDOW, Direction,
    KeyedRng, decoy_seed, derive_call_key, derive_secret_key, key_fingerprint, window_key,
};
pub use metrics::{
    EerResult, call_accept_rate, compute_eer_and_auc, fit_m_of_n_rule, m_of_n_accept_trace,
    mean_time_to_accept,
};
pub use mutual::{
    EndpointStatus, MutualCallResult, MutualScenario, MutualStatus, MutualWindowRow,
    QualityTelemetry, STALE_INACTIVE_LIMIT, SlidingPoint, compute_quality_telemetry,
    delay_aligned_snr_db, mutual_state, short_time_spectral_correlation, simulate_mutual_call,
    sliding_status,
};
pub use trainer::{
    AttackEvalRow, BUNDLE_VERSION, BenchmarkConfig, BenchmarkReport, ChannelEvalRow, CorpusSource,
    DevMetrics, GmmAblationRow, QualitySummary, TrainedBundle, TrainingConfig, run_benchmark,
    train_and_calibrate,
};
pub use wav::{
    MAX_RESAMPLED_SAMPLES, MAX_WAV_BASE64_LEN, MAX_WAV_BYTES, MAX_WAV_CHANNELS, MAX_WAV_DURATION_S,
    MAX_WAV_SAMPLE_RATE, MIN_WAV_SAMPLE_RATE, encode_wav_pcm16, parse_wav_base64_mono_16k,
    parse_wav_mono_16k, parse_wav_raw, read_wav_mono_16k,
};
