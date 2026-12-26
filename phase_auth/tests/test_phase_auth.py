"""Unit tests for Phase-Auth: keys, all-pass carrier, channels, features, detectors, and mutual auth."""

from __future__ import annotations

import hmac
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy import signal

from phase_auth.attacks import AttackKind, generate_attack, griffin_lim_resynth
from phase_auth.carrier import (
    decoy_filters,
    embed_signal,
    make_allpass,
    radius_for_group_delay,
    threshold_ms_at,
    window_filter,
)
from phase_auth.channels import ChannelKind, apply_channel
from phase_auth.config import load_config
from phase_auth.data import SideRecord
from phase_auth.detectors import CorrelationDetector, GmmDetector, RandomDetector
from phase_auth.features import (
    FEATURE_NAMES,
    active_frame_mask,
    extract_signal_features,
    lpc_residual,
    residual_group_delay_profile,
)
from phase_auth.keys import CallContext, Direction, derive_call_key, keyed_rng, window_key
from phase_auth.metrics import (
    DecisionRule,
    call_accept_rate,
    compute_eer_and_auc,
    fit_m_of_n_rule,
    m_of_n_accept_trace,
    mean_time_to_accept,
)
from phase_auth.mutual import (
    HIJACK_SECOND,
    CallPair,
    MutualScenario,
    mutual_state,
    simulate_mutual_call,
    sliding_status,
)
from phase_auth.runner import _cache_path


def _synthetic_voiced_speech(
    seconds: float, fs: int = 16000, f0: float = 135.0, seed: int = 42
) -> np.ndarray:
    """Synthetic speech-like signal: quasi-periodic glottal pulse train through a resonant vocal tract."""
    rng = np.random.default_rng(seed)
    n = int(round(seconds * fs))
    exc = np.zeros(n, dtype=np.float64)
    period = int(round(fs / f0))
    idx = 20
    while idx < n:
        exc[idx] = 1.0
        idx += period + int(rng.integers(-2, 3))
    exc += 0.02 * rng.standard_normal(n)
    # 3-formant all-pole vocal tract (500, 1500, 2500 Hz)
    poles = []
    for f, r in [(500.0, 0.92), (1500.0, 0.90), (2500.0, 0.88)]:
        th = 2.0 * np.pi * f / fs
        poles.extend([r * np.exp(1j * th), r * np.exp(-1j * th)])
    a = np.real(np.poly(poles))
    y = signal.lfilter([1.0], a, exc)
    y /= np.max(np.abs(y)) + 1e-12
    return 0.5 * y


def test_key_schedule_separation() -> None:
    ctx = CallContext(key=b"\x01" * 32, n_x=10, n_y=20, start_window=500)
    k_ab = window_key(ctx, Direction.A_TO_B, 500)
    k_ba = window_key(ctx, Direction.B_TO_A, 500)
    k_next_w = window_key(ctx, Direction.A_TO_B, 501)
    k_next_call = window_key(ctx.next_call(), Direction.A_TO_B, 500)
    k_wrong = window_key(
        CallContext(key=b"\x02" * 32, n_x=10, n_y=20, start_window=500), Direction.A_TO_B, 500
    )

    assert len(k_ab) == 32
    assert k_ab == window_key(ctx, Direction.A_TO_B, 500)
    assert len({k_ab, k_ba, k_next_w, k_next_call, k_wrong}) == 5


def test_call_key_derivation_matches_hkdf_and_separates_calls() -> None:
    k = derive_call_key(b"\x0b" * 32, 1, 2)
    # Independent HKDF-SHA256 computation (RFC 5869, one output block)
    prk = hmac.new((1).to_bytes(8, "big") + (2).to_bytes(8, "big"), b"\x0b" * 32, "sha256").digest()
    assert k == hmac.new(prk, b"phase-auth call key\x01", "sha256").digest()
    assert len({k, derive_call_key(b"\x0b" * 32, 2, 2), derive_call_key(b"\x0c" * 32, 1, 2)}) == 3
    with pytest.raises(ValueError):
        derive_call_key(b"", 1, 2)


def test_feature_cache_name_changes_with_config() -> None:
    """A changed carrier must not reuse features extracted with the old one."""
    cfg = load_config()
    other = replace(cfg, carrier=replace(cfg.carrier, min_spacing_hz=300.0))
    a = _cache_path(cfg, "test", "clean", "genuine", 1.0)
    assert a == _cache_path(cfg, "test", "clean", "genuine", 1.0)
    assert a != _cache_path(other, "test", "clean", "genuine", 1.0)


def test_key_schedule_determinism_and_validation() -> None:
    ctx = CallContext(key=b"\x0f" * 32, n_x=0, n_y=0, start_window=0)
    # Signed 64-bit window indices work including negative offsets (e.g. w = -1)
    k_neg = window_key(ctx, Direction.A_TO_B, -1)
    k_zero = window_key(ctx, Direction.A_TO_B, 0)
    assert k_neg != k_zero
    assert Direction.A_TO_B.opposite() == Direction.B_TO_A
    assert Direction.B_TO_A.opposite() == Direction.A_TO_B

    # keyed_rng is deterministic from the same 32-byte key
    a = keyed_rng(k_zero).uniform(size=5)
    b = keyed_rng(k_zero).uniform(size=5)
    np.testing.assert_array_equal(a, b)

    # Validation guards empty keys and negative counters
    with pytest.raises(ValueError, match="non-empty"):
        CallContext(key=b"", n_x=1, n_y=1, start_window=0)
    with pytest.raises(ValueError, match="non-negative"):
        CallContext(key=b"\x01" * 32, n_x=-1, n_y=0, start_window=0)
    with pytest.raises(ValueError, match="non-empty"):
        keyed_rng(b"")


@pytest.mark.parametrize("strength", [0.5, 1.0, 2.0])
def test_allpass_unit_magnitude_and_group_delay_cap(strength: float) -> None:
    cfg = load_config()
    ctx = CallContext(key=b"\xab" * 32, n_x=1, n_y=2, start_window=100)
    flt = window_filter(ctx, Direction.A_TO_B, 100, cfg.carrier, strength=strength)

    # Unit magnitude across all frequencies
    _, h = signal.sosfreqz(flt.sos, worN=2048, fs=cfg.fs)
    np.testing.assert_allclose(np.abs(h), 1.0, atol=1e-9)

    # Pole spacing respected
    diffs = np.diff(sorted(flt.freqs_hz))
    assert np.all(diffs >= cfg.carrier.min_spacing_hz - 1e-6)

    # Single-section peak group delay matches Blauert-Laws target * strength
    for f, r in zip(flt.freqs_hz, flt.radii, strict=True):
        target = threshold_ms_at(f, cfg.carrier) * strength
        r_check = radius_for_group_delay(f, target, cfg.fs)
        assert abs(r - r_check) < 1e-6

    # Inverse filter recovers the original signal in the interior
    rng = np.random.default_rng(7)
    x = rng.standard_normal(8000)
    y = flt.apply(x)
    x_rec = flt.apply_inverse(y)
    np.testing.assert_allclose(x_rec[500:-500], x[500:-500], atol=1e-5)


def test_carrier_decoys_and_edge_cases() -> None:
    cfg = load_config()
    ctx = CallContext(key=b"\xaa" * 32, n_x=3, n_y=4, start_window=50)

    # Public decoys are deterministic per window and independent of any secret key
    d1 = decoy_filters(50, 4, cfg.carrier)
    d2 = decoy_filters(50, 4, cfg.carrier)
    d_next = decoy_filters(51, 4, cfg.carrier)
    assert [f.freqs_hz for f in d1] == [f.freqs_hz for f in d2]
    assert [f.freqs_hz for f in d1] != [f.freqs_hz for f in d_next]

    # Empty and short signals preserve exact length without error
    empty = embed_signal(np.zeros(0), ctx, Direction.A_TO_B, cfg.carrier)
    assert empty.shape == (0,)
    short = embed_signal(np.ones(250), ctx, Direction.A_TO_B, cfg.carrier)
    assert short.shape == (250,)
    assert np.all(np.isfinite(short))

    # Validation checks on make_allpass and embed_signal
    with pytest.raises(ValueError, match="at least one"):
        make_allpass([], [], fs=16000)
    with pytest.raises(ValueError, match="causal stability"):
        make_allpass([1000.0], [1.05], fs=16000)
    with pytest.raises(ValueError, match="strictly inside"):
        make_allpass([8000.0], [0.8], fs=16000)
    with pytest.raises(ValueError, match="1-D"):
        embed_signal(np.zeros((2, 1000)), ctx, Direction.A_TO_B, cfg.carrier)


def test_blind_feature_extraction_edge_cases_and_invariances() -> None:
    cfg = load_config()
    ctx = CallContext(key=b"\x55" * 32, n_x=2, n_y=3, start_window=200)

    # 1. Pure silence -> inactive windows with finite zero candidates
    silent = np.zeros(2 * cfg.fs, dtype=np.float64)
    f_sil = extract_signal_features(silent, ctx, Direction.A_TO_B, cfg.carrier, cfg.detector)
    assert len(f_sil) == 2
    assert all(not f.active for f in f_sil)
    assert all(f.candidates.shape == (3, len(FEATURE_NAMES)) for f in f_sil)
    assert all(np.all(f.candidates == 0.0) for f in f_sil)

    # 2. Sub-window audio (< 1 s) returns empty list cleanly
    f_short = extract_signal_features(np.ones(cfg.fs // 2), ctx, Direction.A_TO_B, cfg.carrier, cfg.detector)
    assert f_short == []

    # 3. Low-level helpers handle short/empty inputs without NaNs
    assert np.all(~active_frame_mask(np.zeros(0), 512, 256, 30.0))
    assert lpc_residual(np.ones(100), order=16, frame_len=512, hop_len=256).shape == (100,)
    with pytest.raises(ValueError, match="pulse window"):
        residual_group_delay_profile(np.zeros(512), np.zeros((1, 128), dtype=int), 16000, 128, 250.0, 3500.0)

    # 4. Amplitude scale invariance: scaling speech by 0.25x preserves 12-D features closely
    x = _synthetic_voiced_speech(seconds=3.0, fs=cfg.fs, seed=19)
    marked = embed_signal(x, ctx, Direction.A_TO_B, cfg.carrier)
    f_ref = extract_signal_features(marked, ctx, Direction.A_TO_B, cfg.carrier, cfg.detector)
    f_scaled = extract_signal_features(0.25 * marked, ctx, Direction.A_TO_B, cfg.carrier, cfg.detector)
    assert all(a.active and b.active for a, b in zip(f_ref, f_scaled, strict=True))
    for a, b in zip(f_ref, f_scaled, strict=True):
        np.testing.assert_allclose(a.candidates, b.candidates, rtol=1e-3, atol=1e-3)


def test_metrics_eer_and_m_of_n() -> None:
    # Perfectly separated
    res_sep = compute_eer_and_auc(np.array([2.0, 3.0, 4.0]), np.array([-3.0, -2.0, -1.0]))
    assert res_sep.eer == pytest.approx(0.0, abs=1e-9)
    assert res_sep.auc == pytest.approx(1.0, abs=1e-9)

    # Identical distributions -> EER == 0.5, AUC == 0.5
    vals = np.linspace(-1.0, 1.0, 101)
    res_eq = compute_eer_and_auc(vals, vals)
    assert res_eq.eer == pytest.approx(0.5, abs=0.02)
    assert res_eq.auc == pytest.approx(0.5, abs=0.02)

    # Non-finite score guard
    with pytest.raises(ValueError, match="finite"):
        compute_eer_and_auc(np.array([1.0, np.nan]), np.array([0.0]))

    # M-of-N trace and rule validation
    rule = DecisionRule(threshold=0.0, m=3, n=5)
    scores = np.array([1.0, 1.0, -1.0, 1.0, -1.0, -1.0, -1.0])
    # Windows [0..4] -> 3 passes (True); [1..5] -> 2 passes (False); [2..6] -> 1 pass (False)
    tr = m_of_n_accept_trace(scores, rule)
    assert tr.tolist() == [True, False, False]
    assert call_accept_rate([scores], rule) == pytest.approx(1.0 / 3.0)
    assert mean_time_to_accept([scores], rule, window_s=1.0) == pytest.approx(5.0)
    assert mean_time_to_accept([np.array([-1.0] * 6)], rule, window_s=1.0) is None

    with pytest.raises(ValueError, match="DecisionRule.m"):
        DecisionRule(threshold=0.0, m=6, n=5)

    # fit_m_of_n_rule satisfies target_far on separable dev scores
    pos_sides = [np.full(10, 5.0), np.full(10, 4.0)]
    neg_sides = [np.full(10, -5.0), np.full(10, -4.0)]
    fitted = fit_m_of_n_rule(pos_sides, neg_sides, n_windows=5, target_far=0.01)
    assert call_accept_rate(neg_sides, fitted) <= 0.01
    assert call_accept_rate(pos_sides, fitted) == pytest.approx(1.0)


def test_detectors_scoring_serialization_and_edge_cases(tmp_path: Path) -> None:
    rng = np.random.default_rng(12)
    x_pos = rng.normal(loc=2.0, scale=0.5, size=(30, len(FEATURE_NAMES)))
    x_neg = rng.normal(loc=-2.0, scale=0.5, size=(30, len(FEATURE_NAMES)))

    # RandomDetector is deterministic and tolerates NaN inputs without crashing
    rdet = RandomDetector(seed=42)
    c_sample = np.stack([x_pos[:3], x_neg[:3]], axis=0)
    np.testing.assert_array_equal(rdet.score_candidates(c_sample), rdet.score_candidates(c_sample))
    nan_scores = rdet.score_candidates(np.full((3, len(FEATURE_NAMES)), np.nan))
    assert nan_scores.shape == (3,)
    assert np.all(np.isfinite(nan_scores))

    # CorrelationDetector raw vs z-score columns
    c_raw = CorrelationDetector(use_zscore=False)
    c_z = CorrelationDetector(use_zscore=True)
    np.testing.assert_array_equal(c_raw.score_candidates(x_pos), x_pos[:, 0])
    np.testing.assert_array_equal(c_z.score_candidates(x_pos), x_pos[:, 1])

    # GmmDetector unfitted guard, 0-row scoring, and save/load round-trip
    gmm = GmmDetector(n_components=2, seed=0)
    with pytest.raises(RuntimeError, match="fitted"):
        gmm.score_candidates(x_pos)
    gmm.fit(x_pos, x_neg)

    empty_llr = gmm.score_candidates(np.empty((0, 3, len(FEATURE_NAMES))))
    assert empty_llr.shape == (0, 3)

    model_file = tmp_path / "gmm_test.pkl"
    gmm.save(model_file)
    reloaded = GmmDetector.load(model_file)
    np.testing.assert_allclose(gmm.score_candidates(c_sample), reloaded.score_candidates(c_sample))


def test_pipeline_separates_genuine_from_attacks_on_synthetic_speech() -> None:
    cfg = load_config()
    x = _synthetic_voiced_speech(seconds=12.0, fs=cfg.fs, seed=11)
    ctx = CallContext(key=b"\x33" * 32, n_x=7, n_y=9, start_window=1000)
    rng = np.random.default_rng(123)

    marked = embed_signal(x, ctx, Direction.A_TO_B, cfg.carrier, strength=1.0)
    unmarked = generate_attack(x, ctx, Direction.A_TO_B, AttackKind.UNMARKED, cfg.carrier, cfg.attacks, rng)
    wrong = generate_attack(x, ctx, Direction.A_TO_B, AttackKind.WRONG_KEY, cfg.carrier, cfg.attacks, rng)
    refl = generate_attack(x, ctx, Direction.A_TO_B, AttackKind.REFLECTION, cfg.carrier, cfg.attacks, rng)

    f_pos = [
        f.candidates
        for f in extract_signal_features(marked, ctx, Direction.A_TO_B, cfg.carrier, cfg.detector)
        if f.active
    ]
    f_unm = [
        f.candidates
        for f in extract_signal_features(unmarked, ctx, Direction.A_TO_B, cfg.carrier, cfg.detector)
        if f.active
    ]
    f_wrk = [
        f.candidates
        for f in extract_signal_features(wrong, ctx, Direction.A_TO_B, cfg.carrier, cfg.detector)
        if f.active
    ]
    f_ref = [
        f.candidates
        for f in extract_signal_features(refl, ctx, Direction.A_TO_B, cfg.carrier, cfg.detector)
        if f.active
    ]

    assert len(f_pos) >= 10
    corr = CorrelationDetector()
    s_pos = np.array([corr.score_window(c) for c in f_pos])
    s_neg = np.array([corr.score_window(c) for c in (f_unm + f_wrk + f_ref)])
    res = compute_eer_and_auc(s_pos, s_neg)
    assert res.auc > 0.70

    # GMM fit and score on full 12-D phase features should beat correlation cleanly
    mid = f_pos[0].shape[0] // 2
    gmm = GmmDetector(n_components=2, seed=0).fit(
        np.vstack([c[mid] for c in f_pos]),
        np.vstack([c[mid] for c in (f_unm + f_wrk)]),
    )
    g_pos = np.array([gmm.score_window(c) for c in f_pos])
    g_neg = np.array([gmm.score_window(c) for c in f_ref])
    assert compute_eer_and_auc(g_pos, g_neg).auc > 0.90

    # Stale-1 replay falls within w +/- 1 tolerance while stale-3 and other_call are rejected
    stale1 = generate_attack(x, ctx, Direction.A_TO_B, AttackKind.STALE_1, cfg.carrier, cfg.attacks, rng)
    stale3 = generate_attack(x, ctx, Direction.A_TO_B, AttackKind.STALE_3, cfg.carrier, cfg.attacks, rng)
    other = generate_attack(x, ctx, Direction.A_TO_B, AttackKind.OTHER_CALL, cfg.carrier, cfg.attacks, rng)
    f_s1 = [
        f.candidates
        for f in extract_signal_features(stale1, ctx, Direction.A_TO_B, cfg.carrier, cfg.detector)
        if f.active
    ]
    f_s3 = [
        f.candidates
        for f in extract_signal_features(stale3, ctx, Direction.A_TO_B, cfg.carrier, cfg.detector)
        if f.active
    ]
    f_oc = [
        f.candidates
        for f in extract_signal_features(other, ctx, Direction.A_TO_B, cfg.carrier, cfg.detector)
        if f.active
    ]
    assert np.mean([gmm.score_window(c) for c in f_s1]) > np.mean([gmm.score_window(c) for c in f_s3])
    assert np.mean([gmm.score_window(c) for c in f_s1]) > np.mean([gmm.score_window(c) for c in f_oc])


@pytest.mark.parametrize("atk", list(AttackKind))
def test_all_attack_generators_shape_and_finite(atk: AttackKind) -> None:
    cfg = load_config()
    x = _synthetic_voiced_speech(seconds=2.0, fs=cfg.fs, seed=21)
    ctx = CallContext(key=b"\x77" * 32, n_x=5, n_y=8, start_window=300)
    y = generate_attack(x, ctx, Direction.A_TO_B, atk, cfg.carrier, cfg.attacks, np.random.default_rng(0))
    assert y.shape == x.shape
    assert np.all(np.isfinite(y))


def test_empty_audio_channels_and_griffin_lim() -> None:
    empty = np.zeros(0, dtype=np.float64)
    rng = np.random.default_rng(0)
    for ch in (ChannelKind.CLEAN, ChannelKind.NOISE_WHITE_20, ChannelKind.BABBLE_10, ChannelKind.REVERB_03):
        out = apply_channel(empty, ch, fs=16000, rng=rng)
        assert out.shape == (0,)
    assert griffin_lim_resynth(empty, fs=16000, n_iter=4).shape == (0,)


@pytest.mark.parametrize(
    "ch",
    [
        ChannelKind.CLEAN,
        ChannelKind.NOISE_WHITE_20,
        ChannelKind.REVERB_03,
        ChannelKind.OPUS_16K,
        ChannelKind.AMR_12K2,
        ChannelKind.G722,
        ChannelKind.GSM,
    ],
)
def test_channel_roundtrip_length_and_finite(ch: ChannelKind) -> None:
    x = _synthetic_voiced_speech(seconds=2.0, fs=16000, seed=5)
    y = apply_channel(x, ch, fs=16000, rng=np.random.default_rng(0), max_delay_s=0.02)
    assert y.shape == x.shape
    assert np.all(np.isfinite(y))
    assert float(np.std(y)) > 1e-4


def test_mutual_sliding_status_and_double_approval() -> None:
    rule = DecisionRule(threshold=0.0, m=4, n=5)
    # 4 warmup windows, then verified at index 4, then 2 failures drop count to 3/5 -> REJECTED
    active = [True, True, True, True, True, True, True]
    scores: list[float | None] = [1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0]
    tr = sliding_status(active, scores, rule)
    assert [t["status"] for t in tr] == [
        "WARMING_UP",
        "WARMING_UP",
        "WARMING_UP",
        "WARMING_UP",
        "VERIFIED",
        "VERIFIED",
        "REJECTED",
    ]

    # Short inactive pauses (< stale_inactive_limit=3) hold the sliding buffer steady
    active_gap = [True, True, True, True, True, False, False]
    scores_gap: list[float | None] = [1.0, 1.0, 1.0, 1.0, 1.0, None, None]
    tr_gap = sliding_status(active_gap, scores_gap, rule)
    assert [t["status"] for t in tr_gap[-3:]] == ["VERIFIED", "VERIFIED", "VERIFIED"]
    assert tr_gap[-1]["window_pass"] is None
    assert tr_gap[-1]["recent_pass_count"] == 5

    # Extended silence (>= stale_inactive_limit=3) clears recent_passes and drops VERIFIED -> UNVERIFIED
    active_stale = [True, True, True, True, True, False, False, False, False, True, True, True, True, True]
    scores_stale: list[float | None] = [
        1.0, 1.0, 1.0, 1.0, 1.0, None, None, None, None, 1.0, 1.0, 1.0, 1.0, 1.0
    ]
    tr_stale = sliding_status(active_stale, scores_stale, rule, stale_inactive_limit=3)
    assert tr_stale[4]["status"] == "VERIFIED"
    assert tr_stale[6]["status"] == "VERIFIED"  # 2 consecutive inactive -> still held
    assert tr_stale[7]["status"] == "UNVERIFIED"  # 3rd consecutive inactive -> stale timeout
    assert tr_stale[7]["recent_pass_count"] == 0
    assert tr_stale[7]["recent_window_count"] == 0
    assert tr_stale[8]["status"] == "UNVERIFIED"
    # Fresh active speech re-warms and restores VERIFIED after N=5 active windows
    assert tr_stale[12]["status"] == "UNVERIFIED"
    assert tr_stale[13]["status"] == "VERIFIED"

    assert mutual_state("WARMING_UP", "VERIFIED") == "WARMING_UP"
    assert mutual_state("VERIFIED", "WARMING_UP") == "WARMING_UP"
    assert mutual_state("VERIFIED", "VERIFIED") == "DOUBLE_APPROVED"
    assert mutual_state("VERIFIED", "REJECTED") == "B_REJECTED"
    assert mutual_state("VERIFIED", "UNVERIFIED") == "B_REJECTED"
    assert mutual_state("REJECTED", "VERIFIED") == "A_REJECTED"
    assert mutual_state("UNVERIFIED", "VERIFIED") == "A_REJECTED"
    assert mutual_state("REJECTED", "REJECTED") == "BOTH_FAILED"


def test_hijack_detection_delay_is_at_least_one_second(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mid-call hijack latency uses 1-indexed window completion time (>= 1.0 s)."""
    cfg = load_config()
    xa = _synthetic_voiced_speech(seconds=22.0, fs=cfg.fs, f0=125.0, seed=101)
    xb = _synthetic_voiced_speech(seconds=22.0, fs=cfg.fs, f0=185.0, seed=202)
    rec_a = SideRecord(
        side_id="syn_a", speaker_id="A", split="test", utterances=(), duration_s=22.0, fs=cfg.fs
    )
    rec_b = SideRecord(
        side_id="syn_b", speaker_id="B", split="test", utterances=(), duration_s=22.0, fs=cfg.fs
    )
    pair = CallPair(pair_id="syn_pair", label="Synthetic A <-> B", rec_a=rec_a, rec_b=rec_b)

    def _fake_load(rec: SideRecord, _cfg: object) -> np.ndarray:
        return xa if rec.side_id == "syn_a" else xb

    monkeypatch.setattr("phase_auth.mutual.load_side_audio", _fake_load)

    # Fit a quick synthetic GMM on genuine vs unmarked features
    ctx_train = CallContext(key=b"\x44" * 32, n_x=1, n_y=2, start_window=500)
    marked_a = embed_signal(xa[: 12 * cfg.fs], ctx_train, Direction.A_TO_B, cfg.carrier)
    f_pos = [
        f.candidates[1]
        for f in extract_signal_features(marked_a, ctx_train, Direction.A_TO_B, cfg.carrier, cfg.detector)
        if f.active
    ]
    f_neg = [
        f.candidates[1]
        for f in extract_signal_features(
            xa[: 12 * cfg.fs], ctx_train, Direction.A_TO_B, cfg.carrier, cfg.detector
        )
        if f.active
    ]
    gmm = GmmDetector(n_components=2, seed=0).fit(np.vstack(f_pos), np.vstack(f_neg))
    rule = DecisionRule(threshold=0.0, m=4, n=5)

    res = simulate_mutual_call(
        pair, "clean", MutualScenario.MID_CALL_HIJACK, cfg, gmm, rule, include_timeline=True
    )
    delay = res["hijack_detection_delay_s"]
    assert delay is not None
    assert delay >= 1

    # Verify exact correspondence with the first post-hijack window in which A stops verifying B
    first_drop_sec = next(
        w["second"]
        for w in res["windows"]
        if w["second"] >= HIJACK_SECOND and w["a_checks_b"]["status"] != "VERIFIED"
    )
    assert res["verified_before_hijack"]
    assert delay == (first_drop_sec - HIJACK_SECOND) + 1

    # A false rejection of Caller A by Machine B must not count as catching the hijack of Caller B
    n_ab_calls = 0
    real_status = sliding_status

    def _b_rejects_a(active, scores, rule_):  # noqa: ANN001, ANN202
        nonlocal n_ab_calls
        n_ab_calls += 1
        out = real_status(active, scores, rule_)
        for sec, t in enumerate(out):
            if n_ab_calls == 1:  # first trace is Machine B checking Caller A
                t["status"] = "REJECTED"
            else:  # Machine A drops B two windows after the splice window
                t["status"] = "VERIFIED" if sec < HIJACK_SECOND + 2 else "REJECTED"
        return out

    monkeypatch.setattr("phase_auth.mutual.sliding_status", _b_rejects_a)
    res_b = simulate_mutual_call(pair, "clean", MutualScenario.MID_CALL_HIJACK, cfg, gmm, rule)
    assert res_b["hijack_detection_delay_s"] == 3


def test_quality_gate_top_frac_and_config_bounds() -> None:
    cfg = load_config()
    x = _synthetic_voiced_speech(seconds=6.0, fs=cfg.fs, seed=33)
    ctx = CallContext(key=b"\x99" * 32, n_x=4, n_y=5, start_window=400)
    marked = embed_signal(x, ctx, Direction.A_TO_B, cfg.carrier)

    f_full = extract_signal_features(
        marked, ctx, Direction.A_TO_B, cfg.carrier, cfg.detector, quality_gate_top_frac=1.0
    )
    f_gate = extract_signal_features(
        marked, ctx, Direction.A_TO_B, cfg.carrier, cfg.detector, quality_gate_top_frac=0.65
    )
    f_gate_cfg = extract_signal_features(
        marked, ctx, Direction.A_TO_B, cfg.carrier, replace(cfg.detector, quality_gate_top_frac=0.65)
    )
    f_unm = extract_signal_features(
        x, ctx, Direction.A_TO_B, cfg.carrier, cfg.detector, quality_gate_top_frac=0.65
    )

    assert len(f_gate) == len(f_full) == 6
    assert all(np.allclose(a.candidates, b.candidates) for a, b in zip(f_gate, f_gate_cfg, strict=True))
    assert all(f.active and np.all(np.isfinite(f.candidates)) for f in f_gate)
    # Center-offset kurtosis z-score remains clearly higher on marked than unmarked under gating
    mean_gate = float(np.mean([f.candidates[1, 6] for f in f_gate]))
    mean_unm = float(np.mean([f.candidates[1, 6] for f in f_unm]))
    assert mean_gate > mean_unm

    with pytest.raises(ValueError, match="quality_gate_top_frac"):
        extract_signal_features(
            marked, ctx, Direction.A_TO_B, cfg.carrier, cfg.detector, quality_gate_top_frac=0.0
        )
    with pytest.raises(ValueError, match="quality_gate_top_frac"):
        extract_signal_features(
            marked, ctx, Direction.A_TO_B, cfg.carrier, cfg.detector, quality_gate_top_frac=1.2
        )

    # Config bounds validation
    with pytest.raises(ValueError, match="f_low_hz"):
        replace(cfg.carrier, f_low_hz=3500.0, f_high_hz=3200.0)
    with pytest.raises(ValueError, match="hop_s"):
        replace(cfg.detector, hop_s=0.05, frame_s=0.032)
    with pytest.raises(ValueError, match="gmm_components"):
        replace(cfg.detector, gmm_components=0)
    with pytest.raises(ValueError, match="min_voiced_fraction"):
        replace(cfg.detector, min_voiced_fraction=1.5)
    with pytest.raises(ValueError, match="quality_gate_top_frac"):
        replace(cfg.detector, quality_gate_top_frac=0.0)
