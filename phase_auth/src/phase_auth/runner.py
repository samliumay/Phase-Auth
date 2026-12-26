"""Reproducible benchmark runner: cached extraction, GMM training, evaluation, and CSV/JSON export.

Orchestrates the five-stage v0.1 evaluation suite:
    1. Extract training features on `TRAIN_CHANNELS` (7 representative channels) and
       fit both the multi-channel `GmmDetector` and the clean-only ablation GMM.
    2. Tune M-of-N call decision rules on the speaker-disjoint `dev` split.
    3. Measure objective audio quality (PESQ-WB, STOI) on 40 held-out test speakers.
    4. Sweep all 14 test channels across `random`, `correlation`, and `gmm` detectors,
       plus clean-only vs multi-channel GMM generalization ablation.
    5. Run the 8-attack security suite (A1-A5) and strength ablation (`0.5x, 1.0x, 2.0x`,
       scored by the `s = 1.0` multi-channel GMM without retraining per strength).
"""

from __future__ import annotations

import csv
import datetime
import functools
import hashlib
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from .attacks import AttackKind, generate_attack
from .carrier import embed_signal
from .channels import apply_channel
from .config import Config
from .data import SideRecord, load_manifest, load_side_audio
from .detectors import BaseDetector, CorrelationDetector, GmmDetector, RandomDetector
from .features import FEATURE_NAMES, extract_signal_features
from .keys import CallContext, Direction
from .metrics import (
    DecisionRule,
    audio_quality,
    call_accept_rate,
    compute_eer_and_auc,
    fit_m_of_n_rule,
    mean_time_to_accept,
)

# Representative channels used for multi-channel GMM training (excludes several test codecs
# such as opus_6k, opus_32k, amr_4k75, gsm, babble_10, reverb_06 to test generalisation)
TRAIN_CHANNELS: tuple[str, ...] = (
    "clean",
    "noise_white_20",
    "reverb_03",
    "opus_16k",
    "opus_12k",
    "g722",
    "amr_12k2",
)

ATTACK_EVAL_CHANNELS: tuple[str, ...] = (
    "clean",
    "opus_16k",
    "opus_12k",
    "amr_12k2",
)


def _side_seed(base_seed: int, tag: str) -> int:
    """Derive a deterministic 64-bit integer seed from `(base_seed, tag)` via SHA-256."""
    digest = hashlib.sha256(f"{base_seed}|{tag}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _make_context(base_seed: int, side_id: str) -> CallContext:
    """Derive a deterministic `CallContext` (256-bit key, counters, clock) for one side."""
    key = hashlib.sha256(f"key|{base_seed}|{side_id}".encode()).digest()
    rng = np.random.default_rng(_side_seed(base_seed, f"ctx|{side_id}"))
    return CallContext(
        key=key,
        n_x=int(rng.integers(1, 10_000)),
        n_y=int(rng.integers(1, 10_000)),
        start_window=int(rng.integers(1_000_000, 2_000_000)),
    )


def _process_one_side(args: tuple[SideRecord, Config, str, str, float]) -> tuple[str, np.ndarray, np.ndarray]:
    """Worker: generate genuine/attack speech, apply channel, and extract candidate features."""
    rec, cfg, channel, condition, strength = args
    x = load_side_audio(rec, cfg)
    ctx = _make_context(cfg.seed, rec.side_id)
    dir_bit = _side_seed(cfg.seed, f"dir|{rec.side_id}") & 1
    direction = Direction.A_TO_B if dir_bit == 0 else Direction.B_TO_A
    rng = np.random.default_rng(_side_seed(cfg.seed, f"{rec.side_id}|{channel}|{condition}|{strength}"))

    if condition == "genuine":
        tx = embed_signal(x, ctx, direction, cfg.carrier, strength=strength)
    else:
        tx = generate_attack(
            x, ctx, direction, AttackKind(condition), cfg.carrier, cfg.attacks, rng, strength=strength
        )

    rx = apply_channel(tx, channel, cfg.fs, rng, max_delay_s=cfg.max_delay_s)
    feats = extract_signal_features(rx, ctx, direction, cfg.carrier, cfg.detector, strength=strength)

    active = np.array([f.active for f in feats], dtype=bool)
    cands = np.stack([f.candidates for f in feats], axis=0)  # (W, 2*tol+1, D)
    return rec.side_id, active, cands


# Modules whose code decides the cached feature values
_CACHE_SOURCES = ("attacks", "carrier", "channels", "data", "features", "keys", "runner")


@functools.lru_cache(maxsize=4)
def _cache_fingerprint(cfg: Config) -> str:
    """Hash the config, manifests, and extraction code so a change never reuses stale features."""
    h = hashlib.sha256()
    parts = (cfg.seed, cfg.data.side_seconds, cfg.carrier, cfg.detector, cfg.attacks, cfg.max_delay_s)
    h.update(repr(parts).encode())
    for split in ("train", "dev", "test"):
        manifest = cfg.data.manifest_dir / f"{split}.jsonl"
        h.update(manifest.read_bytes() if manifest.exists() else b"missing")
    for name in _CACHE_SOURCES:
        h.update((Path(__file__).parent / f"{name}.py").read_bytes())
    return h.hexdigest()[:12]


def _cache_path(cfg: Config, split: str, channel: str, condition: str, strength: float) -> Path:
    """Return the `.npz` cache path for one condition, tagged with `_cache_fingerprint`."""
    s_tag = f"s{strength:.2f}".replace(".", "p")
    stem = f"{cfg.dataset_version}_{split}_{channel}_{condition}_{s_tag}"
    return cfg.cache_dir / f"{stem}_{_cache_fingerprint(cfg)}.npz"


def get_or_extract(
    cfg: Config,
    split: str,
    channel: str,
    condition: str,
    strength: float | None = None,
    pool: ProcessPoolExecutor | None = None,
) -> tuple[list[str], list[np.ndarray]]:
    """Load cached active-window candidate tensors or extract them in parallel.

    Args:
        cfg: Loaded experiment configuration.
        split: Dataset split (`"train"`, `"dev"`, or `"test"`).
        channel: Channel name from `ChannelKind`.
        condition: `"genuine"` or an `AttackKind` value string.
        strength: Optional embedding strength override (defaults to `cfg.carrier.strength`).
        pool: Optional `ProcessPoolExecutor` for parallel per-side processing.

    Returns:
        Tuple `(side_ids, active_tensors)` where each tensor has shape
        `(W_active, 2 * clock_tolerance + 1, 12)`.
    """
    s = cfg.carrier.strength if strength is None else strength
    cpath = _cache_path(cfg, split, channel, condition, s)
    if cpath.exists():
        data = np.load(cpath, allow_pickle=False)
        side_ids = [str(v) for v in data["side_ids"]]
        active_all = data["active"]
        cands_all = data["candidates"]
        return side_ids, [cands_all[i][active_all[i]] for i in range(len(side_ids))]

    recs = load_manifest(cfg, split)
    tasks = [(r, cfg, channel, condition, s) for r in recs]
    if pool is not None:
        rows = list(pool.map(_process_one_side, tasks))
    else:
        rows = [_process_one_side(t) for t in tasks]

    side_ids = [r[0] for r in rows]
    active_all = np.stack([r[1] for r in rows], axis=0)
    cands_all = np.stack([r[2] for r in rows], axis=0)

    cpath.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cpath, side_ids=np.array(side_ids), active=active_all, candidates=cands_all)
    print(f"    extracted {split}/{channel}/{condition} (s={s:.2f}, {len(side_ids)} sides)", flush=True)
    return side_ids, [cands_all[i][active_all[i]] for i in range(len(side_ids))]


def center_offset_vectors(sides: list[np.ndarray]) -> np.ndarray:
    """Select the `delta = 0` (center offset) feature vectors from all active windows."""
    chunks = []
    for arr in sides:
        if len(arr) == 0:
            continue
        mid = arr.shape[1] // 2
        chunks.append(arr[:, mid, :])
    if not chunks:
        raise ValueError("No active windows available to build feature matrix")
    return np.vstack(chunks)


def _score_sides(detector: BaseDetector, sides: list[np.ndarray]) -> list[np.ndarray]:
    """Score every active window of each side by taking the max over `w - tol .. w + tol`."""
    out: list[np.ndarray] = []
    for arr in sides:
        if len(arr) == 0:
            out.append(np.zeros(0, dtype=np.float64))
        else:
            cand_scores = detector.score_candidates(arr)  # (W_active, 2*tol+1)
            out.append(np.max(cand_scores, axis=1))
    return out


def _flatten(sides: list[np.ndarray]) -> np.ndarray:
    """Concatenate per-side 1-D score arrays into a single pooled 1-D array."""
    non_empty = [s for s in sides if len(s) > 0]
    return np.concatenate(non_empty) if non_empty else np.zeros(0, dtype=np.float64)


def _git_hash(cwd: Path) -> str:
    """Return the short HEAD hash (`-dirty` if tracked files changed), or `'unknown'`."""
    r = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=cwd, capture_output=True, text=True, check=False
    )
    if r.returncode != 0:
        return "unknown"
    d = subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=cwd, capture_output=True, check=False)
    return r.stdout.strip() + ("-dirty" if d.returncode == 1 else "")


def _quality_worker(args: tuple[SideRecord, Config, float]) -> tuple[str, float, float]:
    """Worker: embed a side at `strength` and compute `(PESQ-WB, STOI)` against clean input."""
    rec, cfg, strength = args
    x = load_side_audio(rec, cfg)
    ctx = _make_context(cfg.seed, rec.side_id)
    y = embed_signal(x, ctx, Direction.A_TO_B, cfg.carrier, strength=strength)
    p, s = audio_quality(x, y, cfg.fs)
    return rec.side_id, p, s


def _fit_gmm_detectors(cfg: Config, pool: ProcessPoolExecutor) -> tuple[GmmDetector, GmmDetector]:
    """Stage 1: extract training features on `TRAIN_CHANNELS` and fit multi/clean GMMs."""
    print("[phase-auth] 1/5 Extracting training features and fitting GMM detectors...")
    pos_train_all: list[np.ndarray] = []
    neg_train_all: list[np.ndarray] = []
    pos_train_clean: list[np.ndarray] = []
    neg_train_clean: list[np.ndarray] = []

    for ch in TRAIN_CHANNELS:
        _, pos_sides = get_or_extract(cfg, "train", ch, "genuine", pool=pool)
        pos_vec = center_offset_vectors(pos_sides)
        pos_train_all.append(pos_vec)
        if ch == "clean":
            pos_train_clean.append(pos_vec)
        for atk in cfg.attacks.gmm_absent_class:
            _, neg_sides = get_or_extract(cfg, "train", ch, atk, pool=pool)
            neg_vec = center_offset_vectors(neg_sides)
            neg_train_all.append(neg_vec)
            if ch == "clean":
                neg_train_clean.append(neg_vec)

    gmm_multi = GmmDetector(n_components=cfg.detector.gmm_components, seed=cfg.seed).fit(
        np.vstack(pos_train_all), np.vstack(neg_train_all)
    )
    gmm_clean = GmmDetector(n_components=cfg.detector.gmm_components, seed=cfg.seed).fit(
        np.vstack(pos_train_clean), np.vstack(neg_train_clean)
    )
    gmm_multi.save(cfg.cache_dir / "gmm_multi.pkl")
    gmm_clean.save(cfg.cache_dir / "gmm_clean.pkl")
    return gmm_multi, gmm_clean


def _tune_decision_rules(
    cfg: Config,
    detectors: list[tuple[str, BaseDetector]],
    pool: ProcessPoolExecutor,
) -> dict[str, DecisionRule]:
    """Stage 2: tune sliding M-of-N rules on the dev split pooled across `TRAIN_CHANNELS`."""
    print("[phase-auth] 2/5 Tuning M-of-N decision rules on dev set...")
    dev_pos_by_det: dict[str, list[np.ndarray]] = {name: [] for name, _ in detectors}
    dev_neg_by_det: dict[str, list[np.ndarray]] = {name: [] for name, _ in detectors}

    for ch in TRAIN_CHANNELS:
        _, pos_sides = get_or_extract(cfg, "dev", ch, "genuine", pool=pool)
        neg_sides_list: list[np.ndarray] = []
        for atk in cfg.attacks.gmm_absent_class:
            _, ns = get_or_extract(cfg, "dev", ch, atk, pool=pool)
            neg_sides_list.extend(ns)
        for name, det in detectors:
            dev_pos_by_det[name].extend(_score_sides(det, pos_sides))
            dev_neg_by_det[name].extend(_score_sides(det, neg_sides_list))

    rules: dict[str, DecisionRule] = {}
    for name, _ in detectors:
        rules[name] = fit_m_of_n_rule(
            dev_pos_by_det[name],
            dev_neg_by_det[name],
            n_windows=cfg.detector.n_windows,
            target_far=cfg.detector.target_far,
        )
        r = rules[name]
        print(f"    {name:12s} rule: M={r.m}/{r.n}, threshold={r.threshold:.4f}")
    return rules


def _evaluate_audio_quality(cfg: Config, pool: ProcessPoolExecutor) -> list[dict[str, Any]]:
    """Stage 3: measure wideband PESQ and STOI across strengths on 1 side per test speaker."""
    print("[phase-auth] 3/5 Measuring audio quality (PESQ-WB, STOI) across strengths...")
    test_recs = load_manifest(cfg, "test")
    one_per_spk: list[SideRecord] = []
    seen_spk: set[str] = set()
    for r in test_recs:
        if r.speaker_id not in seen_spk:
            seen_spk.add(r.speaker_id)
            one_per_spk.append(r)

    quality_rows: list[dict[str, Any]] = []
    for s in cfg.ablation_strengths:
        q_out = list(pool.map(_quality_worker, [(r, cfg, s) for r in one_per_spk]))
        pesqs = np.array([q[1] for q in q_out], dtype=np.float64)
        stois = np.array([q[2] for q in q_out], dtype=np.float64)
        quality_rows.append(
            {
                "strength": s,
                "n_speakers": len(one_per_spk),
                "pesq_wb_mean": round(float(np.mean(pesqs)), 3),
                "pesq_wb_min": round(float(np.min(pesqs)), 3),
                "stoi_mean": round(float(np.mean(stois)), 4),
                "stoi_min": round(float(np.min(stois)), 4),
            }
        )
    return quality_rows


def _evaluate_channels_and_ablation(
    cfg: Config,
    detectors: list[tuple[str, BaseDetector]],
    gmm_clean: GmmDetector,
    gmm_multi: GmmDetector,
    rules: dict[str, DecisionRule],
    pool: ProcessPoolExecutor,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stage 4: sweep all test channels across detectors and clean-only vs multi-channel GMM."""
    print("[phase-auth] 4/5 Evaluating all 14 channels on test set (40 speakers, 120 sides)...")
    channel_rows: list[dict[str, Any]] = []
    gmm_ablation_rows: list[dict[str, Any]] = []

    for ch in cfg.channels:
        _, pos_sides = get_or_extract(cfg, "test", ch, "genuine", pool=pool)
        _, unm_sides = get_or_extract(cfg, "test", ch, "unmarked", pool=pool)
        _, wk_sides = get_or_extract(cfg, "test", ch, "wrong_key", pool=pool)
        neg_sides = unm_sides + wk_sides

        for name, det in detectors:
            ps = _score_sides(det, pos_sides)
            ns = _score_sides(det, neg_sides)
            eer_res = compute_eer_and_auc(_flatten(ps), _flatten(ns))
            rule = rules[name]
            frr_call = 1.0 - call_accept_rate(ps, rule)
            far_call = call_accept_rate(ns, rule)
            tta = mean_time_to_accept(ps, rule, cfg.carrier.window_s)
            channel_rows.append(
                {
                    "channel": ch,
                    "detector": name,
                    "win_eer_pct": round(100.0 * eer_res.eer, 2),
                    "win_auc": round(eer_res.auc, 4),
                    "call_frr_pct": round(100.0 * frr_call, 2),
                    "call_far_pct": round(100.0 * far_call, 2),
                    "time_to_accept_s": None if tta is None else round(tta, 2),
                }
            )

        eer_clean = compute_eer_and_auc(
            _flatten(_score_sides(gmm_clean, pos_sides)),
            _flatten(_score_sides(gmm_clean, neg_sides)),
        )
        eer_multi = compute_eer_and_auc(
            _flatten(_score_sides(gmm_multi, pos_sides)),
            _flatten(_score_sides(gmm_multi, neg_sides)),
        )
        gmm_ablation_rows.append(
            {
                "channel": ch,
                "gmm_clean_only_eer_pct": round(100.0 * eer_clean.eer, 2),
                "gmm_multichannel_eer_pct": round(100.0 * eer_multi.eer, 2),
                "delta_eer_pct": round(100.0 * (eer_multi.eer - eer_clean.eer), 2),
            }
        )
    return channel_rows, gmm_ablation_rows


def _evaluate_attacks_and_strength(
    cfg: Config,
    detectors: list[tuple[str, BaseDetector]],
    gmm_multi: GmmDetector,
    rules: dict[str, DecisionRule],
    quality_rows: list[dict[str, Any]],
    pool: ProcessPoolExecutor,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Stage 5: run the A1-A5 attack suite and embedding-strength ablation on the test split."""
    print("[phase-auth] 5/5 Running attack suite (A1-A5) and strength ablation on test set...")
    attack_rows: list[dict[str, Any]] = []
    for ch in ATTACK_EVAL_CHANNELS:
        for atk in cfg.attacks.names:
            _, atk_sides = get_or_extract(cfg, "test", ch, atk, pool=pool)
            for name, det in detectors:
                if name == "random":
                    continue
                sc = _score_sides(det, atk_sides)
                rule = rules[name]
                flat = _flatten(sc)
                win_far = float(np.mean(flat > rule.threshold)) if len(flat) else 0.0
                c_far = call_accept_rate(sc, rule)
                attack_rows.append(
                    {
                        "channel": ch,
                        "attack": atk,
                        "detector": name,
                        "win_far_pct": round(100.0 * win_far, 2),
                        "call_far_pct": round(100.0 * c_far, 2),
                    }
                )

    strength_rows: list[dict[str, Any]] = []
    q_by_s = {row["strength"]: row for row in quality_rows}
    for s in cfg.ablation_strengths:
        for ch in cfg.ablation_channels:
            _, pos_sides = get_or_extract(cfg, "test", ch, "genuine", strength=s, pool=pool)
            _, unm_sides = get_or_extract(cfg, "test", ch, "unmarked", strength=s, pool=pool)
            _, wk_sides = get_or_extract(cfg, "test", ch, "wrong_key", strength=s, pool=pool)
            neg_sides = unm_sides + wk_sides
            corr_eer = compute_eer_and_auc(
                _flatten(_score_sides(CorrelationDetector(), pos_sides)),
                _flatten(_score_sides(CorrelationDetector(), neg_sides)),
            )
            gmm_eer = compute_eer_and_auc(
                _flatten(_score_sides(gmm_multi, pos_sides)),
                _flatten(_score_sides(gmm_multi, neg_sides)),
            )
            strength_rows.append(
                {
                    "strength": s,
                    "channel": ch,
                    "pesq_wb_mean": q_by_s[s]["pesq_wb_mean"],
                    "stoi_mean": q_by_s[s]["stoi_mean"],
                    "corr_eer_pct": round(100.0 * corr_eer.eer, 2),
                    "gmm_eer_pct": round(100.0 * gmm_eer.eer, 2),
                }
            )
    return attack_rows, strength_rows


def _save_run_outputs(
    cfg: Config,
    run_id: str,
    out_dir: Path,
    rules: dict[str, DecisionRule],
    quality_rows: list[dict[str, Any]],
    channel_rows: list[dict[str, Any]],
    attack_rows: list[dict[str, Any]],
    strength_rows: list[dict[str, Any]],
    gmm_ablation_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Export CSV tables, provenance metadata, config snapshot, and `summary.json`."""
    _write_csv(out_dir / "channel_results.csv", channel_rows)
    _write_csv(out_dir / "attack_results.csv", attack_rows)
    _write_csv(out_dir / "quality_results.csv", quality_rows)
    _write_csv(out_dir / "ablation_strength.csv", strength_rows)
    _write_csv(out_dir / "ablation_gmm_training.csv", gmm_ablation_rows)

    meta = {
        "run_id": run_id,
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "git_hash": _git_hash(cfg.code_dir.parent),
        "seed": cfg.seed,
        "dataset_version": cfg.dataset_version,
        "feature_names": list(FEATURE_NAMES),
        "train_channels": list(TRAIN_CHANNELS),
        "attack_eval_channels": list(ATTACK_EVAL_CHANNELS),
        "decision_rules": {k: asdict(v) for k, v in rules.items()},
        "config_path": str(cfg.path),
    }
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    (out_dir / "config_snapshot.toml").write_text(cfg.path.read_text())

    summary = {
        "meta": meta,
        "quality": quality_rows,
        "channels": channel_rows,
        "attacks": attack_rows,
        "ablation_strength": strength_rows,
        "ablation_gmm_training": gmm_ablation_rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def run_all_experiments(cfg: Config, run_id: str | None = None) -> Path:
    """Execute the full Phase-Auth benchmark suite and export tables to `results/runs/<run_id>/`.

    Args:
        cfg: Loaded experiment configuration.
        run_id: Optional run folder name; defaults to a local timestamp string.

    Returns:
        Path to the created run output directory.
    """
    if run_id is None:
        run_id = datetime.datetime.now().strftime("%Y-%m-%d_%H%M%S")
    out_dir = cfg.project_dir / "results" / "runs" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[phase-auth] Starting run {run_id} (workers={cfg.workers}, seed={cfg.seed})")

    with ProcessPoolExecutor(max_workers=cfg.workers) as pool:
        gmm_multi, gmm_clean = _fit_gmm_detectors(cfg, pool)
        # Keep the model with its run, so `phase-auth mutual <run_dir>` never pairs it with another run's rule
        gmm_multi.save(out_dir / "gmm_multi.pkl")
        detectors: list[tuple[str, BaseDetector]] = [
            ("random", RandomDetector(seed=cfg.seed)),
            ("correlation", CorrelationDetector(use_zscore=False)),
            ("gmm", gmm_multi),
        ]
        rules = _tune_decision_rules(cfg, detectors, pool)
        quality_rows = _evaluate_audio_quality(cfg, pool)
        channel_rows, gmm_ablation_rows = _evaluate_channels_and_ablation(
            cfg, detectors, gmm_clean, gmm_multi, rules, pool
        )
        attack_rows, strength_rows = _evaluate_attacks_and_strength(
            cfg, detectors, gmm_multi, rules, quality_rows, pool
        )

    summary = _save_run_outputs(
        cfg,
        run_id,
        out_dir,
        rules,
        quality_rows,
        channel_rows,
        attack_rows,
        strength_rows,
        gmm_ablation_rows,
    )
    print_report(summary)
    print(f"\n[phase-auth] Saved all outputs to {out_dir}")
    return out_dir


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write a non-empty list of flat dicts to a UTF-8 CSV file."""
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def print_report(summary: dict[str, Any]) -> None:
    """Print compact terminal tables matching the exported CSV/JSON summary."""
    print("\n=== Audio Quality (Marked vs Original, Test Speakers) ===")
    print(f"{'Strength':>8}  {'PESQ-WB mean':>12}  {'PESQ-WB min':>11}  {'STOI mean':>9}  {'STOI min':>8}")
    for r in summary["quality"]:
        print(
            f"{r['strength']:8.2f}  {r['pesq_wb_mean']:12.3f}  {r['pesq_wb_min']:11.3f}  "
            f"{r['stoi_mean']:9.4f}  {r['stoi_min']:8.4f}"
        )

    print("\n=== Channel Detection (Test Set: 40 speakers, 120 sides, 30 s each) ===")
    print(
        f"{'Channel':16s}  {'Corr EER%':>9}  {'GMM EER%':>8}  {'GMM AUC':>7}  "
        f"{'GMM FRR%':>8}  {'GMM FAR%':>8}  {'TTA(s)':>6}"
    )
    by_ch: dict[str, dict[str, dict[str, Any]]] = {}
    for r in summary["channels"]:
        by_ch.setdefault(r["channel"], {})[r["detector"]] = r
    for ch, d in by_ch.items():
        c, g = d["correlation"], d["gmm"]
        tta = "-" if g["time_to_accept_s"] is None else f"{g['time_to_accept_s']:.2f}"
        print(
            f"{ch:16s}  {c['win_eer_pct']:9.2f}  {g['win_eer_pct']:8.2f}  {g['win_auc']:7.4f}  "
            f"{g['call_frr_pct']:8.2f}  {g['call_far_pct']:8.2f}  {tta:>6}"
        )

    print("\n=== Security: Attack Call-Level FAR% under M-of-N (GMM) ===")
    atk_ch = summary["meta"]["attack_eval_channels"]
    header = f"{'Attack':16s}" + "".join(f"  {c:>10s}" for c in atk_ch)
    print(header)
    atk_map: dict[tuple[str, str], float] = {}
    for r in summary["attacks"]:
        if r["detector"] == "gmm":
            atk_map[(r["attack"], r["channel"])] = r["call_far_pct"]
    seen_atks = list(dict.fromkeys(r["attack"] for r in summary["attacks"]))
    for atk in seen_atks:
        line = f"{atk:16s}" + "".join(f"  {atk_map.get((atk, c), -1.0):10.2f}" for c in atk_ch)
        print(line)
