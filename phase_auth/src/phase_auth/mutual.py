"""Two-way mutual ("double-approved") call simulation and timeline export.

Pairs two distinct held-out speakers (Caller A and Caller B) inside one shared
`CallContext(K, n_X, n_Y, start_window)`:
  - Machine A marks outgoing speech with `H_w(A->B)` and verifies incoming speech
    against `H_w(B->A)` (`a_verifies_b_pct`).
  - Machine B marks outgoing speech with `H_w(B->A)` and verifies incoming speech
    against `H_w(A->B)` (`b_verifies_a_pct`).
  - Mutual integrity (`DOUBLE_APPROVED`) holds at window `w` iff BOTH machines
    simultaneously verify their peer (`>= M` of the last `N` active windows pass).
"""

from __future__ import annotations

import enum
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .attacks import AttackKind, generate_attack
from .carrier import embed_signal, window_filter
from .channels import apply_channel
from .config import Config
from .data import SideRecord, load_manifest, load_side_audio
from .detectors import GmmDetector
from .features import extract_signal_features
from .keys import CallContext, Direction
from .metrics import DecisionRule


class MutualScenario(enum.Enum):
    """Five two-way call scenarios evaluated on paired held-out speakers."""

    BOTH_GENUINE = "both_genuine"
    B_UNMARKED = "b_unmarked"
    B_WRONG_KEY = "b_wrong_key"
    REFLECTION = "reflection"
    MID_CALL_HIJACK = "mid_call_hijack"


MUTUAL_CHANNELS: tuple[str, ...] = ("clean", "opus_16k", "amr_12k2")
HIJACK_SECOND: int = 15


@dataclass(frozen=True)
class CallPair:
    """One paired two-way conversation between two distinct held-out speakers."""

    pair_id: str
    label: str
    rec_a: SideRecord
    rec_b: SideRecord


def _pair_seed(base_seed: int, tag: str) -> int:
    """Derive a deterministic 64-bit integer seed for a paired mutual call."""
    digest = hashlib.sha256(f"mutual|{base_seed}|{tag}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _pair_context(base_seed: int, pair_id: str) -> CallContext:
    """Derive a deterministic shared `CallContext` for one paired conversation."""
    key = hashlib.sha256(f"mutual_key|{base_seed}|{pair_id}".encode()).digest()
    rng = np.random.default_rng(_pair_seed(base_seed, f"ctx|{pair_id}"))
    return CallContext(
        key=key,
        n_x=int(rng.integers(1, 10_000)),
        n_y=int(rng.integers(1, 10_000)),
        start_window=int(rng.integers(1_000_000, 2_000_000)),
    )


def _select_test_pairs(cfg: Config) -> list[CallPair]:
    """Pair the 40 held-out test speakers into 20 disjoint A <-> B conversations (1 side/speaker)."""
    recs = load_manifest(cfg, "test")
    first_by_spk: dict[str, SideRecord] = {}
    for r in recs:
        if r.speaker_id not in first_by_spk:
            first_by_spk[r.speaker_id] = r
    spks = sorted(first_by_spk.keys())
    pairs: list[CallPair] = []
    for i in range(0, len(spks) - 1, 2):
        ra = first_by_spk[spks[i]]
        rb = first_by_spk[spks[i + 1]]
        idx = i // 2 + 1
        pairs.append(
            CallPair(
                pair_id=f"conv_{idx:02d}",
                label=f"Conversation {idx} (Spk {ra.speaker_id} <-> Spk {rb.speaker_id})",
                rec_a=ra,
                rec_b=rb,
            )
        )
    return pairs


def sliding_status(
    active: list[bool],
    scores: list[float | None],
    rule: DecisionRule,
    stale_inactive_limit: int | None = 3,
) -> list[dict[str, Any]]:
    """Compute per-window machine verification state using the sliding M-of-N rule.

    Short inactive (silent) pauses leave the sliding active-window buffer unchanged
    and hold the previous pass count and status. If `stale_inactive_limit`
    consecutive windows fail VAD (default 3 s), the pass buffer is cleared and any
    post-warmup endpoint drops to `"UNVERIFIED"` so silence injection cannot freeze
    `"VERIFIED"` indefinitely.

    Args:
        active: Per-window boolean VAD flags.
        scores: Per-window detector scores (`None` for inactive windows).
        rule: Sliding M-of-N `DecisionRule`.
        stale_inactive_limit: Consecutive inactive windows before clearing
            `recent_passes` (`None` or `<= 0` disables timeout).

    Returns:
        List of per-window status dicts containing `status` in
        `{"WARMING_UP", "VERIFIED", "REJECTED", "UNVERIFIED"}`.
    """
    recent_passes: list[bool] = []
    warmed_up = False
    consecutive_inactive = 0
    out: list[dict[str, Any]] = []
    for act, sc in zip(active, scores, strict=True):
        if act and sc is not None:
            consecutive_inactive = 0
            passed: bool | None = sc > rule.threshold
            recent_passes.append(passed)
            if len(recent_passes) > rule.n:
                recent_passes.pop(0)
            if len(recent_passes) >= rule.n:
                warmed_up = True
        else:
            passed = None
            consecutive_inactive += 1
            if (
                stale_inactive_limit is not None
                and stale_inactive_limit > 0
                and consecutive_inactive >= stale_inactive_limit
            ):
                recent_passes.clear()

        count = sum(1 for p in recent_passes if p)
        seen = len(recent_passes)
        if not warmed_up:
            status = "WARMING_UP"
        elif seen < rule.n:
            status = "UNVERIFIED"
        elif count >= rule.m:
            status = "VERIFIED"
        else:
            status = "REJECTED"

        out.append(
            {
                "active": act,
                "score": None if sc is None else round(float(sc), 3),
                "window_pass": passed,
                "recent_pass_count": count,
                "recent_window_count": seen,
                "status": status,
            }
        )
    return out


def mutual_state(state_b_checks_a: str, state_a_checks_b: str) -> str:
    """Combine both endpoints' statuses into the joint mutual call state.

    Returns one of `"WARMING_UP"`, `"DOUBLE_APPROVED"`, `"BOTH_FAILED"`,
    `"B_REJECTED"`, or `"A_REJECTED"`.
    """
    if state_b_checks_a == "WARMING_UP" or state_a_checks_b == "WARMING_UP":
        return "WARMING_UP"
    if state_b_checks_a == "VERIFIED" and state_a_checks_b == "VERIFIED":
        return "DOUBLE_APPROVED"
    if state_b_checks_a != "VERIFIED" and state_a_checks_b != "VERIFIED":
        return "BOTH_FAILED"
    if state_a_checks_b != "VERIFIED":
        return "B_REJECTED"
    return "A_REJECTED"


def simulate_mutual_call(
    pair: CallPair,
    channel: str,
    scenario: MutualScenario,
    cfg: Config,
    detector: GmmDetector,
    rule: DecisionRule,
    include_timeline: bool = True,
) -> dict[str, Any]:
    """Simulate one full two-way call between Caller A and Caller B.

    Note on hijack latency indexing:
        For `MID_CALL_HIJACK`, `hijack_detection_delay_s` records the 1-indexed
        window completion time `(sec - HIJACK_SECOND) + 1` of the first
        post-hijack window in which Machine A no longer verifies B (`1` means rejection
        triggered at the end of window `15`, after 1.0 s of hijacked speech
        `[15s..16s)`; `2` means rejection triggered at the end of window `16`,
        after 2.0 s of hijacked speech `[15s..17s)`). It is `None` when A never
        rejects B, and also when A did not verify B in the last window before the
        splice (`verified_before_hijack` is `False`), because that rejection was not
        caused by the hijack. A false rejection of Caller A by Machine B never counts.

    Args:
        pair: Paired speakers A and B.
        channel: Channel name applied independently to both directions.
        scenario: Mutual call scenario (`MutualScenario`).
        cfg: Loaded experiment configuration.
        detector: Fitted `GmmDetector`.
        rule: Sliding M-of-N `DecisionRule`.
        include_timeline: Whether to attach full second-by-second window traces.

    Returns:
        Dictionary of summary approval rates and optional per-second `windows`.
    """
    xa = load_side_audio(pair.rec_a, cfg)
    xb = load_side_audio(pair.rec_b, cfg)
    ctx = _pair_context(cfg.seed, pair.pair_id)
    rng_a = np.random.default_rng(_pair_seed(cfg.seed, f"{pair.pair_id}|{channel}|{scenario.value}|A"))
    rng_b = np.random.default_rng(_pair_seed(cfg.seed, f"{pair.pair_id}|{channel}|{scenario.value}|B"))

    # Caller A always sends genuine A->B speech
    tx_a = embed_signal(xa, ctx, Direction.A_TO_B, cfg.carrier)

    # Caller B depends on the scenario
    match scenario:
        case MutualScenario.BOTH_GENUINE:
            tx_b = embed_signal(xb, ctx, Direction.B_TO_A, cfg.carrier)
        case MutualScenario.B_UNMARKED:
            tx_b = xb.copy()
        case MutualScenario.B_WRONG_KEY:
            tx_b = generate_attack(
                xb, ctx, Direction.B_TO_A, AttackKind.WRONG_KEY, cfg.carrier, cfg.attacks, rng_b
            )
        case MutualScenario.REFLECTION:
            # Attacker bounces A's own A->B marked speech back toward Machine A
            tx_b = tx_a.copy()
        case MutualScenario.MID_CALL_HIJACK:
            # Genuine B->A for [0..HIJACK_SECOND), then unmarked impersonator splices in at HIJACK_SECOND
            genuine_b = embed_signal(xb, ctx, Direction.B_TO_A, cfg.carrier)
            cut = HIJACK_SECOND * cfg.fs
            tx_b = genuine_b.copy()
            tx_b[cut:] = xb[cut:]
            # 20 ms crossfade at splice point so there is no audible click
            xf = min(cfg.carrier.crossfade, cut, len(tx_b) - cut)
            if xf > 0:
                fade = 0.5 * (1.0 - np.cos(np.pi * np.arange(xf) / xf))
                tx_b[cut : cut + xf] = genuine_b[cut : cut + xf] * (1.0 - fade) + xb[cut : cut + xf] * fade

    # Both directions traverse the simulated voice channel independently
    rx_at_b = apply_channel(tx_a, channel, cfg.fs, rng_a, max_delay_s=cfg.max_delay_s)
    rx_at_a = apply_channel(tx_b, channel, cfg.fs, rng_b, max_delay_s=cfg.max_delay_s)

    # Machine B checks incoming A->B; Machine A checks incoming B->A
    feats_a_to_b = extract_signal_features(rx_at_b, ctx, Direction.A_TO_B, cfg.carrier, cfg.detector)
    feats_b_to_a = extract_signal_features(rx_at_a, ctx, Direction.B_TO_A, cfg.carrier, cfg.detector)

    n_win = min(len(feats_a_to_b), len(feats_b_to_a))
    act_ab = [f.active for f in feats_a_to_b[:n_win]]
    act_ba = [f.active for f in feats_b_to_a[:n_win]]
    sc_ab = [detector.score_window(f.candidates) if f.active else None for f in feats_a_to_b[:n_win]]
    sc_ba = [detector.score_window(f.candidates) if f.active else None for f in feats_b_to_a[:n_win]]

    # Machine B verifies Caller A (using A->B stream); Machine A verifies Caller B (using B->A stream)
    trace_b_checks_a = sliding_status(act_ab, sc_ab, rule)
    trace_a_checks_b = sliding_status(act_ba, sc_ba, rule)

    windows: list[dict[str, Any]] = []
    post_warmup_states: list[str] = []
    pre_hijack_states: list[str] = []
    post_hijack_states: list[str] = []
    first_hijack_alert_s: int | None = None
    verified_before_hijack = (
        n_win >= HIJACK_SECOND and trace_a_checks_b[HIJACK_SECOND - 1]["status"] == "VERIFIED"
    )

    for sec in range(n_win):
        w = ctx.start_window + sec
        st_b_a = trace_b_checks_a[sec]["status"]
        st_a_b = trace_a_checks_b[sec]["status"]
        m_st = mutual_state(st_b_a, st_a_b)

        if m_st != "WARMING_UP":
            post_warmup_states.append(m_st)
        if scenario == MutualScenario.MID_CALL_HIJACK:
            if sec < HIJACK_SECOND and m_st != "WARMING_UP":
                pre_hijack_states.append(m_st)
            if sec >= HIJACK_SECOND:
                post_hijack_states.append(m_st)
                if verified_before_hijack and first_hijack_alert_s is None and st_a_b != "VERIFIED":
                    first_hijack_alert_s = (sec - HIJACK_SECOND) + 1

        if include_timeline:
            flt_ab = window_filter(ctx, Direction.A_TO_B, w, cfg.carrier)
            flt_ba = window_filter(ctx, Direction.B_TO_A, w, cfg.carrier)
            windows.append(
                {
                    "second": sec,
                    "window_index": w,
                    "a_send_poles_hz": [round(f, 0) for f in flt_ab.freqs_hz],
                    "b_send_poles_hz": [round(f, 0) for f in flt_ba.freqs_hz],
                    "b_checks_a": trace_b_checks_a[sec],
                    "a_checks_b": trace_a_checks_b[sec],
                    "mutual_status": m_st,
                }
            )

    def _rate(states: list[str], target: str) -> float:
        return round(100.0 * sum(1 for s in states if s == target) / max(len(states), 1), 2)

    b_ver_a_rate = _rate([t["status"] for t in trace_b_checks_a if t["status"] != "WARMING_UP"], "VERIFIED")
    a_ver_b_rate = _rate([t["status"] for t in trace_a_checks_b if t["status"] != "WARMING_UP"], "VERIFIED")
    mutual_ok_rate = _rate(post_warmup_states, "DOUBLE_APPROVED")

    result: dict[str, Any] = {
        "pair_id": pair.pair_id,
        "label": pair.label,
        "speaker_a": pair.rec_a.speaker_id,
        "speaker_b": pair.rec_b.speaker_id,
        "channel": channel,
        "scenario": scenario.value,
        "n_windows": n_win,
        "b_verifies_a_pct": b_ver_a_rate,
        "a_verifies_b_pct": a_ver_b_rate,
        "double_approved_pct": mutual_ok_rate,
    }
    if scenario == MutualScenario.MID_CALL_HIJACK:
        result["hijack_second"] = HIJACK_SECOND
        result["pre_hijack_approved_pct"] = _rate(pre_hijack_states, "DOUBLE_APPROVED")
        result["post_hijack_rejected_pct"] = round(100.0 - _rate(post_hijack_states, "DOUBLE_APPROVED"), 2)
        result["verified_before_hijack"] = verified_before_hijack
        result["hijack_detection_delay_s"] = first_hijack_alert_s
    if include_timeline:
        result["windows"] = windows
    return result


def _worker_mutual(
    args: tuple[CallPair, str, MutualScenario, Config, Path, DecisionRule, bool],
) -> dict[str, Any]:
    """Process-pool worker loading the cached GMM and simulating one paired mutual call."""
    pair, channel, scenario, cfg, model_path, rule, include_timeline = args
    det = GmmDetector.load(model_path)
    return simulate_mutual_call(pair, channel, scenario, cfg, det, rule, include_timeline=include_timeline)


def run_mutual_experiments(cfg: Config, run_dir: Path) -> Path:
    """Run paired two-way calls on all 20 held-out speaker pairs and export `mutual_calls.json`.

    Args:
        cfg: Loaded experiment configuration.
        run_dir: Existing evaluation run directory containing `run_meta.json`.

    Returns:
        Path to the exported `mutual_calls.json` file.

    Raises:
        FileNotFoundError: If `gmm_multi.pkl` has not been trained yet.
    """
    meta = json.loads((run_dir / "run_meta.json").read_text())
    r_raw = meta["decision_rules"]["gmm"]
    rule = DecisionRule(threshold=float(r_raw["threshold"]), m=int(r_raw["m"]), n=int(r_raw["n"]))
    model_path = run_dir / "gmm_multi.pkl"
    if not model_path.exists():  # runs before 2026-12-22 kept the model only in the shared cache
        model_path = cfg.cache_dir / "gmm_multi.pkl"
    if not model_path.exists():
        raise FileNotFoundError(f"Trained GMM model not found at {model_path}; run `make eval` first.")

    pairs = _select_test_pairs(cfg)
    featured_ids = {p.pair_id for p in pairs[:2]}
    scenarios = list(MutualScenario)

    tasks = []
    for ch in MUTUAL_CHANNELS:
        for sc in scenarios:
            for pair in pairs:
                # Keep full second-by-second timelines for the 2 featured conversations
                tasks.append((pair, ch, sc, cfg, model_path, rule, pair.pair_id in featured_ids))

    print(
        f"[phase-auth] Running {len(tasks)} two-way mutual calls "
        f"({len(pairs)} speaker pairs x {len(scenarios)} scenarios x {len(MUTUAL_CHANNELS)} channels)...",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=cfg.workers) as pool:
        all_calls = list(pool.map(_worker_mutual, tasks))

    # Aggregate 20-pair summary table
    agg_rows: list[dict[str, Any]] = []
    for ch in MUTUAL_CHANNELS:
        for sc in scenarios:
            subset = [c for c in all_calls if c["channel"] == ch and c["scenario"] == sc.value]
            row: dict[str, Any] = {
                "channel": ch,
                "scenario": sc.value,
                "n_calls": len(subset),
                "b_verifies_a_pct": round(float(np.mean([c["b_verifies_a_pct"] for c in subset])), 2),
                "a_verifies_b_pct": round(float(np.mean([c["a_verifies_b_pct"] for c in subset])), 2),
                "double_approved_pct": round(float(np.mean([c["double_approved_pct"] for c in subset])), 2),
            }
            if sc == MutualScenario.MID_CALL_HIJACK:
                delays = [
                    c["hijack_detection_delay_s"] for c in subset if c["hijack_detection_delay_s"] is not None
                ]
                row["pre_hijack_approved_pct"] = round(
                    float(np.mean([c["pre_hijack_approved_pct"] for c in subset])), 2
                )
                row["post_hijack_rejected_pct"] = round(
                    float(np.mean([c["post_hijack_rejected_pct"] for c in subset])), 2
                )
                row["mean_hijack_detect_s"] = round(float(np.mean(delays)), 2) if delays else None
                # Denominator: calls in which A verified B in the last window before the splice
                row["hijacks_caught"] = f"{len(delays)}/{sum(c['verified_before_hijack'] for c in subset)}"
                row["hijack_detect_counts"] = {str(d): delays.count(d) for d in sorted(set(delays))}
            agg_rows.append(row)

    featured_calls = [c for c in all_calls if c["pair_id"] in featured_ids]

    payload = {
        "run_id": meta["run_id"],
        "rule": {"m": rule.m, "n": rule.n, "threshold": rule.threshold},
        "hijack_second": HIJACK_SECOND,
        "channels": list(MUTUAL_CHANNELS),
        "scenarios": [s.value for s in scenarios],
        "featured_pairs": [
            {
                "pair_id": p.pair_id,
                "label": p.label,
                "speaker_a": p.rec_a.speaker_id,
                "speaker_b": p.rec_b.speaker_id,
            }
            for p in pairs[:2]
        ],
        "aggregate": agg_rows,
        "featured_calls": featured_calls,
    }

    out_path = run_dir / "mutual_calls.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print_mutual_report(payload)
    print(f"\n[phase-auth] Saved mutual call results to {out_path}")
    return out_path


def print_mutual_report(payload: dict[str, Any]) -> None:
    """Print the aggregate two-way mutual approval table.

    Note that column `B->A ok%` reports `b_verifies_a_pct` (Machine B verifying
    Caller A's `A->B` stream) and `A->B ok%` reports `a_verifies_b_pct`
    (Machine A verifying Caller B's `B->A` stream).
    """
    print("\n=== Mutual Two-Way Call Verification (20 Held-Out Speaker Pairs, M=4/5 GMM) ===")
    print(
        f"{'Channel':10s}  {'Scenario':16s}  {'B->A ok%':>8}  {'A->B ok%':>8}  {'DOUBLE%':>8}  {'Extra':28s}"
    )
    for r in payload["aggregate"]:
        extra = ""
        if r["scenario"] == "mid_call_hijack":
            extra = (
                f"pre={r['pre_hijack_approved_pct']:.1f}% "
                f"caught={r['hijacks_caught']} ({r['mean_hijack_detect_s']}s)"
            )
        print(
            f"{r['channel']:10s}  {r['scenario']:16s}  {r['b_verifies_a_pct']:8.2f}  "
            f"{r['a_verifies_b_pct']:8.2f}  {r['double_approved_pct']:8.2f}  {extra}"
        )
