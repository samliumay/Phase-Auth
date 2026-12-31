"""Core simulation engine for the Phase-Auth Interactive Gradio Demo (CS 568).

Loads the locked `phase_auth` configuration, multi-channel dual-GMM detector,
sliding 4-of-5 decision rule, and held-out LibriSpeech `test-clean` speakers.
Runs two-party mutual call simulations and real-time 1-second streaming calls
using the exact cryptographic carrier, ffmpeg channel codecs, and blind LPC-STFT
verifier from `code/phase_auth`.
"""

from __future__ import annotations

import hashlib
import html
import json
import time
import warnings
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import soundfile as sf
from scipy import signal

matplotlib.use("Agg")
from matplotlib import font_manager  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from phase_auth.attacks import AttackKind, generate_attack  # noqa: E402
from phase_auth.carrier import embed_signal, window_filter  # noqa: E402
from phase_auth.channels import ChannelKind, apply_channel  # noqa: E402
from phase_auth.config import Config, load_config  # noqa: E402
from phase_auth.data import SideRecord, load_manifest, load_side_audio  # noqa: E402
from phase_auth.detectors import GmmDetector  # noqa: E402
from phase_auth.features import extract_signal_features  # noqa: E402
from phase_auth.keys import CallContext, Direction  # noqa: E402
from phase_auth.metrics import DecisionRule, audio_quality  # noqa: E402
from phase_auth.mutual import mutual_state, sliding_status  # noqa: E402

# The chart uses the font of the page and the slides (embedded, so it works offline).
for _font_file in sorted((Path(__file__).resolve().parent / "assets").glob("SlideSans-*.ttf")):
    font_manager.fontManager.addfont(_font_file)
matplotlib.rcParams["font.family"] = ["Slide Sans", "DejaVu Sans"]


def _resolve_project_paths() -> tuple[Path, Path, Path]:
    """Locate `(project_root, config_path, runs_dir)` from either `gradio_demo/` or `code/gradio_demo/`."""
    here = Path(__file__).resolve().parent
    for base in (here, *here.parents):
        for candidate in (
            base / "code" / "phase_auth" / "config.toml",
            base / "phase_auth" / "config.toml",
        ):
            if candidate.exists():
                project_root = candidate.parents[2]
                return project_root, candidate, project_root / "results" / "runs"
    raise FileNotFoundError(f"Could not locate phase_auth/config.toml above {here}")


DEMO_DIR = Path(__file__).resolve().parent
PROJECT_ROOT, CONFIG_PATH, RUNS_DIR = _resolve_project_paths()
LOCAL_GMM_CACHE = DEMO_DIR / "gmm_cache.pkl"

DEFAULT_SECRET_KEY = "phase-auth-shared-secret-2026"
DEFAULT_RULE = DecisionRule(threshold=0.8460970044743057, m=4, n=5)
BASE_N_X = 42
BASE_N_Y = 77
BASE_START_WINDOW = 1_500_000

CURATED_SPEAKER_IDS: tuple[str, ...] = (
    "1089",
    "1188",
    "121",
    "1221",
    "1284",
    "1320",
    "1580",
    "1995",
    "2094",
    "2300",
)

# Ordered channel dropdown choices: (display_label, internal_channel_name)
CHANNEL_CHOICES: tuple[tuple[str, str], ...] = (
    ("Opus 16 kbps (VoIP)", "opus_16k"),
    ("Clean (No Codec)", "clean"),
    ("Opus 32 kbps (HD VoIP)", "opus_32k"),
    ("Opus 12 kbps (Low-Bitrate VoIP)", "opus_12k"),
    ("AMR-NB 12.2 kbps (Cellular)", "amr_12k2"),
    ("G.722 64 kbps (Wideband Telephony)", "g722"),
    ("Additive White Noise (20 dB SNR)", "noise_white_20"),
    ("GSM-FR 13 kbps (Legacy 2G)", "gsm"),
)

CHANNEL_ALIASES: dict[str, str] = {
    "clean": "clean",
    "opus_16k": "opus_16k",
    "opus_32k": "opus_32k",
    "opus_12k": "opus_12k",
    "amr_12k2": "amr_12k2",
    "amr_nb_12k2": "amr_12k2",
    "g722": "g722",
    "g722_64k": "g722",
    "noise_white_20": "noise_white_20",
    "noise_white_20db": "noise_white_20",
    "gsm": "gsm",
    "gsm_13k": "gsm",
}
for _label, _cid in CHANNEL_CHOICES:
    CHANNEL_ALIASES[_label] = _cid

SCENARIO_BOTH_GENUINE = "Both Genuine (Mutual Auth)"
SCENARIO_WRONG_KEY = "Caller B Wrong Key / Impersonator (A1)"
SCENARIO_UNMARKED = "Caller B Unmarked / Deepfake Clone (A1)"
SCENARIO_STALE_3 = "Replay Attack: Stale 3s Window (A2)"
SCENARIO_OTHER_CALL = "Replay Attack: Previous Call Counters (A2)"
SCENARIO_REFLECTION = "Reflection Attack: Echo A back to A (A3)"
SCENARIO_MID_CALL_HIJACK = "Mid-Call Hijack on Caller B"

SCENARIO_CHOICES: tuple[str, ...] = (
    SCENARIO_BOTH_GENUINE,
    SCENARIO_WRONG_KEY,
    SCENARIO_UNMARKED,
    SCENARIO_STALE_3,
    SCENARIO_OTHER_CALL,
    SCENARIO_REFLECTION,
    SCENARIO_MID_CALL_HIJACK,
)

AUDIT_HEADERS: list[str] = [
    "Second",
    "A speaks",
    "B speaks",
    "Score, B checks A",
    "Score, A checks B",
    "B's check of A",
    "A's check of B",
    "Call",
]

# How the internal states are written on screen.
STATE_LABELS: dict[str, str] = {
    "WARMING_UP": "Warming up",
    "VERIFIED": "Verified",
    "REJECTED": "Rejected",
    "DOUBLE_APPROVED": "Double approved",
    "A_REJECTED": "A rejected",
    "B_REJECTED": "B rejected",
    "BOTH_FAILED": "Both rejected",
}


def _state_label(state: str) -> str:
    """Return the on-screen wording of an internal state."""
    return STATE_LABELS.get(state, state)


@dataclass
class DemoState:
    """Loaded singleton resources shared across Gradio requests."""

    cfg: Config
    detector: GmmDetector
    rule: DecisionRule
    speaker_records: dict[str, SideRecord]
    speaker_labels: list[str]
    audio_cache: dict[str, np.ndarray]
    model_source: str


_STATE: DemoState | None = None


def resolve_channel(channel_name: str) -> str:
    """Map a UI label or alias to a valid `ChannelKind` value."""
    key = channel_name.strip()
    if key in CHANNEL_ALIASES:
        return CHANNEL_ALIASES[key]
    low = key.lower()
    if low in CHANNEL_ALIASES:
        return CHANNEL_ALIASES[low]
    return ChannelKind(low).value


def channel_display_label(channel_id: str) -> str:
    """Return the readable display name for a `ChannelKind` string."""
    for label, cid in CHANNEL_CHOICES:
        if cid == channel_id:
            return label
    return channel_id


def _run_dirs_newest_first() -> list[Path]:
    """List exported run folders, newest name first."""
    if not RUNS_DIR.exists():
        return []
    return sorted(
        [p for p in RUNS_DIR.iterdir() if p.is_dir() and (p / "run_meta.json").exists()],
        reverse=True,
    )


def _load_decision_rule() -> DecisionRule:
    """Load the locked GMM 4-of-5 decision rule from the latest run metadata."""
    run_dirs = _run_dirs_newest_first()
    if run_dirs:
        for run_dir in run_dirs:
            try:
                meta = json.loads((run_dir / "run_meta.json").read_text())
                raw = meta["decision_rules"]["gmm"]
                return DecisionRule(
                    threshold=float(raw["threshold"]),
                    m=int(raw["m"]),
                    n=int(raw["n"]),
                )
            except (KeyError, ValueError, OSError):
                continue
    return DEFAULT_RULE


def _train_fallback_gmm(cfg: Config) -> GmmDetector:
    """Train the multi-channel GMM from train manifests if no pickle cache exists."""
    from phase_auth.runner import TRAIN_CHANNELS, center_offset_vectors, get_or_extract

    pos_all: list[np.ndarray] = []
    neg_all: list[np.ndarray] = []
    for ch in TRAIN_CHANNELS:
        _, pos_sides = get_or_extract(cfg, "train", ch, "genuine", pool=None)
        pos_all.append(center_offset_vectors(pos_sides))
        for atk in cfg.attacks.gmm_absent_class:
            _, neg_sides = get_or_extract(cfg, "train", ch, atk, pool=None)
            neg_all.append(center_offset_vectors(neg_sides))

    det = GmmDetector(n_components=cfg.detector.gmm_components, seed=cfg.seed).fit(
        np.vstack(pos_all), np.vstack(neg_all)
    )
    det.save(LOCAL_GMM_CACHE)
    return det


def _load_or_train_gmm(cfg: Config) -> tuple[GmmDetector, str]:
    """Load the existing multi-channel GMM pickle or train and cache locally."""
    # Prefer the model stored with the run that also supplies the decision rule
    candidates = (
        *[d / "gmm_multi.pkl" for d in _run_dirs_newest_first()[:1]],
        cfg.cache_dir / "gmm_multi.pkl",
        LOCAL_GMM_CACHE,
    )
    for path in candidates:
        if path.exists():
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                return GmmDetector.load(path), str(path)
    det = _train_fallback_gmm(cfg)
    return det, f"trained -> {LOCAL_GMM_CACHE}"


def _load_speaker_genders(corpus_dir: Path) -> dict[str, str]:
    """Parse LibriSpeech SPEAKERS.TXT for speaker gender tags (M/F)."""
    genders: dict[str, str] = {}
    meta_path = corpus_dir / "SPEAKERS.TXT"
    if not meta_path.exists():
        return genders
    for line in meta_path.read_text(errors="ignore").splitlines():
        if not line or line.startswith(";"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 2:
            genders[parts[0]] = parts[1]
    return genders


def get_demo_state() -> DemoState:
    """Initialize and return the cached `DemoState` singleton."""
    global _STATE
    if _STATE is not None:
        return _STATE

    cfg = load_config(CONFIG_PATH)
    detector, model_source = _load_or_train_gmm(cfg)
    rule = _load_decision_rule()
    genders = _load_speaker_genders(cfg.data.corpus_dir)

    recs = load_manifest(cfg, "test")
    first_by_spk: dict[str, SideRecord] = {}
    for rec in recs:
        if rec.speaker_id not in first_by_spk:
            first_by_spk[rec.speaker_id] = rec

    speaker_records: dict[str, SideRecord] = {}
    speaker_labels: list[str] = []
    chosen_ids = [sid for sid in CURATED_SPEAKER_IDS if sid in first_by_spk]
    if not chosen_ids:
        chosen_ids = sorted(first_by_spk.keys())[:10]

    for sid in chosen_ids:
        sex = genders.get(sid, "?")
        label = f"Spk {sid} ({sex}, held-out test-clean)"
        speaker_records[label] = first_by_spk[sid]
        speaker_labels.append(label)

    _STATE = DemoState(
        cfg=cfg,
        detector=detector,
        rule=rule,
        speaker_records=speaker_records,
        speaker_labels=speaker_labels,
        audio_cache={},
        model_source=model_source,
    )
    return _STATE


def list_curated_speakers() -> list[str]:
    """Return the ordered list of curated held-out test speaker labels."""
    return list(get_demo_state().speaker_labels)


def _normalize_waveform(x: np.ndarray, sr: int, target_fs: int) -> np.ndarray:
    """Convert any audio array to 1-D mono float64 at `target_fs` Hz."""
    arr = np.asarray(x)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float64)
    if np.issubdtype(arr.dtype, np.integer):
        max_val = float(np.iinfo(arr.dtype).max)
        arr = arr.astype(np.float64) / max(max_val, 1.0)
    else:
        arr = arr.astype(np.float64)

    if arr.ndim > 1:
        # Handle either (N, C) or (C, N) safely
        if arr.shape[0] < arr.shape[1] and arr.shape[0] <= 8:
            arr = arr.mean(axis=0)
        else:
            arr = arr.mean(axis=1)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    if sr != target_fs and sr > 0:
        gcd = int(np.gcd(int(sr), int(target_fs)))
        up = int(target_fs) // gcd
        down = int(sr) // gcd
        arr = signal.resample_poly(arr, up, down).astype(np.float64)

    # Remove DC offset and sub-80 Hz laptop-mic rumble/fan noise (standard telephony HPF)
    # so order-16 LPC spends its poles on vocal-tract formants rather than low-frequency hum.
    if len(arr) > 64:
        arr = arr - float(np.mean(arr))
        hp_sos = signal.butter(4, 80.0, btype="highpass", fs=float(target_fs), output="sos")
        arr = signal.sosfiltfilt(hp_sos, arr).astype(np.float64)

    peak = float(np.max(np.abs(arr))) if len(arr) > 0 else 0.0
    if peak > 0.92:
        arr = arr * (0.92 / peak)
    elif 0.0 < peak < 0.15:
        # Gently lift quiet microphone recordings so LPC and codecs behave cleanly
        arr = arr * (0.5 / peak)
    return arr


def _fit_duration(x: np.ndarray, target_samples: int, fs: int) -> np.ndarray:
    """Trim or gently loop/pad mono audio to exact `target_samples` length."""
    if len(x) == 0:
        return np.zeros(target_samples, dtype=np.float64)
    if len(x) >= target_samples:
        return x[:target_samples].copy()
    # If custom audio is shorter than requested duration, repeat with a 20 ms crossfade
    # so short microphone clips still satisfy the 4-of-5 warmup windows cleanly.
    xf = min(int(0.02 * fs), len(x) // 4)
    out = x.copy()
    while len(out) < target_samples:
        if xf > 0 and len(out) >= xf:
            fade = 0.5 * (1.0 - np.cos(np.pi * np.arange(xf) / xf))
            blended = out[-xf:] * (1.0 - fade) + x[:xf] * fade
            out = np.concatenate([out[:-xf], blended, x[xf:]])
        else:
            out = np.concatenate([out, x])
    return out[:target_samples].copy()


def load_speaker_or_custom_audio(
    speaker_choice: str,
    custom_audio: tuple[int, np.ndarray] | str | Path | None,
    duration_sec: int | float,
) -> tuple[np.ndarray, str]:
    """Load either custom audio (uploaded/recorded) or a curated `test-clean` speaker."""
    state = get_demo_state()
    fs = state.cfg.fs
    target_samples = int(round(float(duration_sec) * fs))

    if custom_audio is not None:
        if isinstance(custom_audio, (str, Path)):
            raw, sr = sf.read(custom_audio, dtype="float64")
            label = f"Custom ({Path(custom_audio).name})"
        else:
            sr, raw = custom_audio
            label = f"Custom Recording ({int(sr)} Hz -> 16 kHz)"
        wav = _normalize_waveform(raw, int(sr), fs)
        if len(wav) < fs:
            raise ValueError("Custom audio must be at least 1.0 second long.")
        return _fit_duration(wav, target_samples, fs), label

    if speaker_choice not in state.speaker_records:
        speaker_choice = state.speaker_labels[0]
    if speaker_choice not in state.audio_cache:
        rec = state.speaker_records[speaker_choice]
        state.audio_cache[speaker_choice] = load_side_audio(rec, state.cfg)
    wav = state.audio_cache[speaker_choice]
    return _fit_duration(wav, target_samples, fs), speaker_choice


def to_gradio_audio(x: np.ndarray, fs: int = 16000) -> tuple[int, np.ndarray]:
    """Convert float64 mono waveform to `(fs, int16)` tuple for Gradio Audio playback."""
    clipped = np.clip(np.asarray(x, dtype=np.float64), -0.98, 0.98)
    pcm16 = np.round(clipped * 32767.0).astype(np.int16)
    return fs, pcm16


def derive_secret_key(secret_text: str) -> bytes:
    """Hash a user passphrase string with SHA-256 to a 32-byte Phase-Auth key."""
    text = (secret_text or "").strip()
    if not text:
        text = DEFAULT_SECRET_KEY
    return hashlib.sha256(text.encode("utf-8")).digest()


def _safe_audio_quality(ref: np.ndarray, deg: np.ndarray, fs: int) -> tuple[float | None, float | None]:
    """Compute PESQ-WB and STOI safely without crashing on edge-case silence."""
    try:
        p, s = audio_quality(ref, deg, fs)
        if np.isfinite(p) and np.isfinite(s):
            return round(float(p), 3), round(float(s), 4)
    except Exception:
        pass
    return None, None


def _build_timeline_figure(
    n_win: int,
    sc_ab: list[float | None],
    sc_ba: list[float | None],
    act_ab: list[bool],
    act_ba: list[bool],
    mutual_states: list[str],
    rule: DecisionRule,
    hijack_sec: int | None,
    caught_sec: int | None,
) -> Figure:
    """Draw both directions' score per second, the threshold and the call state.

    The y axis is symmetric-log: genuine scores reach 100 or more, and on a linear axis the
    pass/fail region around the threshold would be flat.
    """
    ink, muted, grid = "#18181B", "#52525B", "#E4E4E7"
    blue, red, amber = "#1D4ED8", "#B42318", "#52525B"
    fig = Figure(figsize=(11.2, 3.9), dpi=150)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    secs = np.arange(n_win, dtype=np.float64)

    # NaN gaps, so silent seconds are skipped instead of joined
    y_ab = np.array([np.nan if (not a or s is None) else float(s) for a, s in zip(act_ab, sc_ab, strict=True)])
    y_ba = np.array([np.nan if (not a or s is None) else float(s) for a, s in zip(act_ba, sc_ba, strict=True)])

    # Background: one quiet tint per call state
    tints = {"DOUBLE_APPROVED": "#EEF2FD", "WARMING_UP": "#F4F4F5"}
    names = {"DOUBLE_APPROVED": "Double approved", "WARMING_UP": "Warming up"}
    seen: set[str] = set()
    for sec, mst in enumerate(mutual_states):
        name = names.get(mst, "Rejected")
        ax.axvspan(
            sec - 0.5,
            sec + 0.5,
            facecolor=tints.get(mst, "#FBEDEB"),
            linewidth=0,
            label=None if name in seen else name,
            zorder=0,
        )
        seen.add(name)

    ax.plot(
        secs, y_ab, color=blue, linewidth=2.0, marker="o", markersize=5, label="B checks A", zorder=4
    )
    ax.plot(
        secs, y_ba, color=red, linewidth=2.0, marker="s", markersize=5, label="A checks B", zorder=4
    )
    ax.axhline(
        rule.threshold,
        color=amber,
        linestyle=(0, (5, 3)),
        linewidth=1.4,
        label=f"Threshold {rule.threshold:.2f}",
        zorder=3,
    )

    finite_vals = np.concatenate(
        [y_ab[np.isfinite(y_ab)], y_ba[np.isfinite(y_ba)], np.array([rule.threshold])]
    )
    ax.set_yscale("symlog", linthresh=10, linscale=1.0)
    y_low = min(float(np.min(finite_vals)) * 1.6, -8.0)
    y_high = max(float(np.max(finite_vals)) * 2.4, 30.0)
    ax.set_ylim(y_low, y_high)
    ticks = [t for t in (-1000, -100, -10, -5, 0, 5, 10, 100, 1000) if y_low <= t <= y_high]
    ax.set_yticks(ticks)
    ax.set_yticklabels([str(t) for t in ticks])
    ax.minorticks_off()

    if hijack_sec is not None:
        ax.axvline(hijack_sec - 0.5, color=ink, linewidth=1.4, zorder=5)
        note = f"Hijack at {hijack_sec} s"
        if caught_sec is not None and caught_sec < n_win:
            note += f", alarm at {caught_sec + 1} s"
            if np.isfinite(y_ba[caught_sec]):
                # Ring around the score that raised the alarm
                ax.plot(
                    [caught_sec],
                    [y_ba[caught_sec]],
                    marker="o",
                    markersize=14,
                    markerfacecolor="none",
                    markeredgecolor=red,
                    markeredgewidth=1.6,
                    zorder=6,
                )
        # Outside the plot area, so the text never covers a curve
        near_end = hijack_sec > n_win * 0.7
        ax.text(
            hijack_sec - 0.5,
            1.02,
            note,
            transform=ax.get_xaxis_transform(),
            color=red,
            fontsize=10.5,
            fontweight="bold",
            va="bottom",
            ha="right" if near_end else "left",
        )

    ax.set_xlim(-0.5, n_win - 0.5)
    ax.set_xticks(np.arange(0, n_win, 1 if n_win <= 16 else 2))
    ax.set_xlabel("Second of the call", fontsize=10, color=muted, labelpad=6)
    ax.set_ylabel("Score (log-likelihood ratio)", fontsize=10, color=muted, labelpad=6)
    ax.set_title(
        "Score per second: above the dashed line passes", loc="left", fontsize=12, color=ink, pad=26
    )
    ax.grid(True, axis="y", color=grid, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(grid)
    ax.tick_params(colors=muted, labelsize=9.5, length=0)

    handles, labels = ax.get_legend_handles_labels()
    order = ["B checks A", "A checks B", labels[labels.index(f"Threshold {rule.threshold:.2f}")]]
    order += [n for n in ("Warming up", "Double approved", "Rejected") if n in labels]
    ax.legend(
        [handles[labels.index(n)] for n in order],
        order,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        ncol=len(order),
        fontsize=9.5,
        frameon=False,
        labelcolor=ink,
        handlelength=1.6,
        columnspacing=1.8,
    )
    fig.tight_layout()
    return fig


def _build_verdict_html(
    headline: str,
    subtitle: str,
    tone: str,
    metrics: list[tuple[str, str]],
) -> str:
    """Build a minimalist, theme-adaptive HTML status banner (Light & Dark safe)."""
    tone_cls = tone if tone in ("green", "red", "amber") else "amber"

    cards = "".join(
        f"""
        <div class="pa-stat-box">
            <div class="pa-stat-label">{html.escape(k)}</div>
            <div class="pa-stat-value">{html.escape(v)}</div>
        </div>
        """
        for k, v in metrics[:2]
    )
    return f"""
    <div class="pa-verdict pa-{tone_cls}">
        <div class="pa-verdict-main">
            <div class="pa-verdict-title">{html.escape(headline)}</div>
            <div class="pa-verdict-sub">{html.escape(subtitle)}</div>
        </div>
        <div class="pa-verdict-stats">
            {cards}
        </div>
    </div>
    """


def _clamp_hijack_sec(hijack_sec: int, dur: int) -> int:
    """Clamp mid-call hijack second consistently to the post-warmup range `[5, max(5, dur - 2)]`."""
    return int(np.clip(int(hijack_sec), 5, max(5, int(dur) - 2)))


def _pct(items: list[str], target: str) -> float:
    return round(100.0 * sum(1 for x in items if x == target) / max(len(items), 1), 1)


def _synthesize_caller_b_tx(
    xb: np.ndarray,
    tx_a: np.ndarray | None,
    ctx_a: CallContext,
    ctx_b_tx: CallContext,
    key_b_hex: str,
    keys_match: bool,
    scenario: str,
    dur: int,
    hijack_sec: int,
    strength_val: float,
    cfg: Config,
    rng_b: np.random.Generator,
) -> tuple[np.ndarray, CallContext, bool, int | None, str, str]:
    """Build Caller B's transmitted waveform for a given scenario and key pair."""
    effective_hijack_sec: int | None = None
    b_tx_desc = f"from `{key_b_hex.strip() or DEFAULT_SECRET_KEY}`"
    effective_scenario = scenario

    if scenario == SCENARIO_BOTH_GENUINE:
        tx_b = embed_signal(xb, ctx_b_tx, Direction.B_TO_A, cfg.carrier, strength=strength_val)
        if not keys_match:
            effective_scenario = "Key Mismatch Detected (A1 Wrong Key via Edited Key B)"
    elif scenario == SCENARIO_WRONG_KEY:
        if keys_match:
            wrong_key = hashlib.sha256((key_b_hex + "|wrong-key-impersonator").encode("utf-8")).digest()
            ctx_b_tx = replace(ctx_a, key=wrong_key)
            keys_match = False
            b_tx_desc = "derived wrong impersonator key (K_B != K_A)"
        tx_b = embed_signal(xb, ctx_b_tx, Direction.B_TO_A, cfg.carrier, strength=strength_val)
    elif scenario == SCENARIO_UNMARKED:
        tx_b = xb.copy()
        b_tx_desc = "UNMARKED (no all-pass phase embedding)"
    elif scenario == SCENARIO_STALE_3:
        tx_b = generate_attack(
            xb, ctx_a, Direction.B_TO_A, AttackKind.STALE_3, cfg.carrier, cfg.attacks, rng_b, strength=strength_val
        )
        ctx_b_tx = replace(ctx_a, start_window=ctx_a.start_window - 3)
        b_tx_desc = "STALE REPLAY (window index shifted by -3 s)"
    elif scenario == SCENARIO_OTHER_CALL:
        tx_b = generate_attack(
            xb, ctx_a, Direction.B_TO_A, AttackKind.OTHER_CALL, cfg.carrier, cfg.attacks, rng_b, strength=strength_val
        )
        ctx_b_tx = ctx_a.next_call()
        b_tx_desc = f"OLD CALL REPLAY (counters n_X={ctx_b_tx.n_x}, n_Y={ctx_b_tx.n_y})"
    elif scenario == SCENARIO_REFLECTION:
        tx_b = tx_a.copy() if tx_a is not None else np.zeros_like(xb)
        b_tx_desc = "REFLECTION (Caller A's A->B stream echoed back as B->A)"
    elif scenario == SCENARIO_MID_CALL_HIJACK:
        effective_hijack_sec = _clamp_hijack_sec(hijack_sec, dur)
        genuine_b = embed_signal(xb, ctx_a, Direction.B_TO_A, cfg.carrier, strength=strength_val)
        if keys_match:
            impostor_b = xb.copy()
            b_tx_desc = f"Genuine K_A for [0..{effective_hijack_sec}s), then UNMARKED impersonator"
        else:
            impostor_b = embed_signal(xb, ctx_b_tx, Direction.B_TO_A, cfg.carrier, strength=strength_val)
            b_tx_desc = f"Genuine K_A for [0..{effective_hijack_sec}s), then WRONG KEY K_B impersonator"
        cut = effective_hijack_sec * cfg.fs
        tx_b = genuine_b.copy()
        tx_b[cut:] = impostor_b[cut:]
        xf = min(cfg.carrier.crossfade, cut, len(tx_b) - cut)
        if xf > 0:
            fade = 0.5 * (1.0 - np.cos(np.pi * np.arange(xf) / xf))
            tx_b[cut : cut + xf] = genuine_b[cut : cut + xf] * (1.0 - fade) + impostor_b[cut : cut + xf] * fade
    else:
        raise ValueError(f"Unsupported scenario: {scenario}")

    return tx_b, ctx_b_tx, keys_match, effective_hijack_sec, b_tx_desc, effective_scenario


def _summarize_mutual_trace(
    n_win: int,
    act_ab: list[bool],
    act_ba: list[bool],
    sc_ab: list[float | None],
    sc_ba: list[float | None],
    rule: DecisionRule,
    hijack_sec: int | None,
) -> dict[str, Any]:
    """Compute sliding M-of-N traces, audit table rows, approval percentages, and hijack catch index."""
    trace_b_checks_a = sliding_status(act_ab[:n_win], sc_ab[:n_win], rule)
    trace_a_checks_b = sliding_status(act_ba[:n_win], sc_ba[:n_win], rule)

    mutual_states: list[str] = []
    audit_rows: list[list[Any]] = []
    post_warmup_states: list[str] = []
    pre_hijack_states: list[str] = []
    post_hijack_states: list[str] = []
    caught_sec: int | None = None

    for sec in range(n_win):
        st_ba_check = trace_b_checks_a[sec]["status"]
        st_ab_check = trace_a_checks_b[sec]["status"]
        m_st = mutual_state(st_ba_check, st_ab_check)
        mutual_states.append(m_st)
        if m_st != "WARMING_UP":
            post_warmup_states.append(m_st)
        if hijack_sec is not None:
            if sec < hijack_sec and m_st != "WARMING_UP":
                pre_hijack_states.append(m_st)
            if sec >= hijack_sec:
                post_hijack_states.append(m_st)
                if caught_sec is None and m_st != "DOUBLE_APPROVED":
                    caught_sec = sec
        audit_rows.append(
            [
                f"{sec}-{sec + 1}",
                "Yes" if act_ab[sec] else "No",
                "Yes" if act_ba[sec] else "No",
                "-" if sc_ab[sec] is None else f"{sc_ab[sec]:+.2f}",
                "-" if sc_ba[sec] is None else f"{sc_ba[sec]:+.2f}",
                f"{_state_label(st_ba_check)} ({trace_b_checks_a[sec]['recent_pass_count']}/{trace_b_checks_a[sec]['recent_window_count']})",
                f"{_state_label(st_ab_check)} ({trace_a_checks_b[sec]['recent_pass_count']}/{trace_a_checks_b[sec]['recent_window_count']})",
                _state_label(m_st),
            ]
        )

    return {
        "mutual_states": mutual_states,
        "audit_rows": audit_rows,
        "a_checks_b": [t["status"] for t in trace_a_checks_b],
        "b_ver_a_pct": _pct([t["status"] for t in trace_b_checks_a if t["status"] != "WARMING_UP"], "VERIFIED"),
        "a_ver_b_pct": _pct([t["status"] for t in trace_a_checks_b if t["status"] != "WARMING_UP"], "VERIFIED"),
        "double_pct": _pct(post_warmup_states, "DOUBLE_APPROVED"),
        "pre_hijack_pct": _pct(pre_hijack_states, "DOUBLE_APPROVED") if pre_hijack_states else 0.0,
        "post_hijack_rej_pct": (
            round(100.0 - _pct(post_hijack_states, "DOUBLE_APPROVED"), 1) if post_hijack_states else 0.0
        ),
        "caught_sec": caught_sec,
    }


def _build_key_telemetry_md(
    ctx_a: CallContext,
    ctx_b_tx: CallContext,
    key_a_text: str,
    key_b_text: str,
    keys_match: bool,
    b_tx_desc: str,
    cfg: Config,
    strength: float,
) -> str:
    """Render HMAC-SHA256 key-schedule telemetry comparing Window 0 and Window 5 poles."""
    fp_a = ctx_a.key.hex()[:16]
    fp_b = ctx_b_tx.key.hex()[:16]
    w0 = ctx_a.start_window
    w5 = ctx_a.start_window + 5

    match_badge = "MATCH, same key" if keys_match else "MISMATCH, different keys"
    lines = [
        "### Keys and filter poles",
        "",
        "| Parameter | Value |",
        "|---|---|",
        f"| Key Schedule | `HMAC-SHA256(K, direction, n_X={ctx_a.n_x}, n_Y={ctx_a.n_y}, window)` |",
        f"| Key Agreement | **{match_badge}** |",
        f"| Key A (`SHA-256`) | `{fp_a}...` (`{key_a_text.strip() or DEFAULT_SECRET_KEY}`) |",
        f"| Key B Effective | `{fp_b}...` ({b_tx_desc}) |",
        f"| Mark strength (x Blauert-Laws) | `{strength:.1f}x` |",
        "",
        "| Stream / Window | Pole 1 | Pole 2 | Pole 3 |",
        "|---|---|---|---|",
    ]
    rows = [
        ("A Send `A->B` (w=0)", ctx_a, Direction.A_TO_B, w0),
        ("A Send `A->B` (w=5)", ctx_a, Direction.A_TO_B, w5),
        ("A Expects `B->A` (w=0)", ctx_a, Direction.B_TO_A, w0),
        ("B Actual `B->A` (w=0)", ctx_b_tx, Direction.B_TO_A, w0),
        ("A Expects `B->A` (w=5)", ctx_a, Direction.B_TO_A, w5),
        ("B Actual `B->A` (w=5)", ctx_b_tx, Direction.B_TO_A, w5),
    ]
    for label, ctx, direction, w in rows:
        flt = window_filter(ctx, direction, w, cfg.carrier, strength=strength)
        cells = [f"`{f:.1f} Hz` (r={r:.4f})" for f, r in zip(flt.freqs_hz, flt.radii, strict=True)]
        lines.append(f"| {label} | {cells[0]} | {cells[1]} | {cells[2]} |")
    return "\n".join(lines)


def _extract_window_scores(
    rx: np.ndarray,
    ctx: CallContext,
    direction: Direction,
    cfg: Config,
    detector: GmmDetector,
    strength: float,
    quality_gate_top_frac: float,
) -> tuple[list[bool], list[float | None]]:
    """Extract per-window VAD flags and dual-GMM scores for one received audio stream."""
    feats = extract_signal_features(
        rx,
        ctx,
        direction,
        cfg.carrier,
        cfg.detector,
        strength=strength,
        quality_gate_top_frac=quality_gate_top_frac,
    )
    active = [f.active for f in feats]
    scores = [detector.score_window(f.candidates) if f.active else None for f in feats]
    return active, scores


def run_mutual_call_demo(
    caller_a_choice: str,
    caller_b_choice: str,
    custom_audio_a: tuple[int, np.ndarray] | str | Path | None = None,
    custom_audio_b: tuple[int, np.ndarray] | str | Path | None = None,
    duration_sec: int = 12,
    key_a_hex: str = DEFAULT_SECRET_KEY,
    key_b_hex: str = DEFAULT_SECRET_KEY,
    channel_name: str = "opus_16k",
    scenario: str = SCENARIO_BOTH_GENUINE,
    hijack_sec: int = 7,
    strength: float = 1.0,
    use_quality_gate: bool = False,
) -> dict[str, Any]:
    """Run one complete two-party mutual Phase-Auth call simulation.

    Returns a dictionary containing the verdict HTML, Matplotlib timeline figure,
    three playable `(16000, int16)` audio tuples, audit table rows, key telemetry
    markdown, and structured numeric metrics for verification tests.
    """
    t0 = time.perf_counter()
    state = get_demo_state()
    cfg = state.cfg
    rule = state.rule
    detector = state.detector

    dur = int(np.clip(int(duration_sec), 6, 25))
    strength_val = float(np.clip(float(strength), 0.25, 3.0))
    ch_id = resolve_channel(channel_name)
    ch_label = channel_display_label(ch_id)

    xa, label_a = load_speaker_or_custom_audio(caller_a_choice, custom_audio_a, dur)
    xb, label_b = load_speaker_or_custom_audio(caller_b_choice, custom_audio_b, dur)

    key_a = derive_secret_key(key_a_hex)
    key_b = derive_secret_key(key_b_hex)
    keys_match = key_a == key_b

    ctx_a = CallContext(key=key_a, n_x=BASE_N_X, n_y=BASE_N_Y, start_window=BASE_START_WINDOW)
    ctx_b_tx = CallContext(key=key_b, n_x=BASE_N_X, n_y=BASE_N_Y, start_window=BASE_START_WINDOW)

    # Deterministic per-run RNG so repeated identical clicks are reproducible
    seed_tag = f"{label_a}|{label_b}|{dur}|{key_a.hex()[:8]}|{key_b.hex()[:8]}|{ch_id}|{scenario}|{hijack_sec}|{strength_val:.2f}"
    seed_int = int.from_bytes(hashlib.sha256(seed_tag.encode()).digest()[:8], "big")
    rng_a = np.random.default_rng(seed_int ^ 0xA11CE)
    rng_b = np.random.default_rng(seed_int ^ 0xB0B55)

    # Caller A always embeds genuine A->B using K_A
    tx_a = embed_signal(xa, ctx_a, Direction.A_TO_B, cfg.carrier, strength=strength_val)

    # Determine Caller B outgoing signal based on scenario and K_B
    tx_b, ctx_b_tx, keys_match, effective_hijack_sec, b_tx_desc, effective_scenario = _synthesize_caller_b_tx(
        xb=xb,
        tx_a=tx_a,
        ctx_a=ctx_a,
        ctx_b_tx=ctx_b_tx,
        key_b_hex=key_b_hex,
        keys_match=keys_match,
        scenario=scenario,
        dur=dur,
        hijack_sec=hijack_sec,
        strength_val=strength_val,
        cfg=cfg,
        rng_b=rng_b,
    )

    # Pass both directions independently through the chosen simulated voice channel
    rx_at_b = apply_channel(tx_a, ch_id, cfg.fs, rng_a, max_delay_s=cfg.max_delay_s)
    rx_at_a = apply_channel(tx_b, ch_id, cfg.fs, rng_b, max_delay_s=cfg.max_delay_s)

    # Blind verification on both endpoints using the expected shared session context ctx_a
    q_top = 0.65 if use_quality_gate else 1.0
    act_ab_all, sc_ab_all = _extract_window_scores(
        rx_at_b, ctx_a, Direction.A_TO_B, cfg, detector, strength_val, q_top
    )
    act_ba_all, sc_ba_all = _extract_window_scores(
        rx_at_a, ctx_a, Direction.B_TO_A, cfg, detector, strength_val, q_top
    )

    n_win = min(len(act_ab_all), len(act_ba_all))
    act_ab = act_ab_all[:n_win]
    act_ba = act_ba_all[:n_win]
    sc_ab = sc_ab_all[:n_win]
    sc_ba = sc_ba_all[:n_win]

    tr = _summarize_mutual_trace(n_win, act_ab, act_ba, sc_ab, sc_ba, rule, effective_hijack_sec)
    mutual_states = tr["mutual_states"]
    audit_rows = tr["audit_rows"]
    b_ver_a_pct = tr["b_ver_a_pct"]
    a_ver_b_pct = tr["a_ver_b_pct"]
    double_pct = tr["double_pct"]
    pre_hijack_pct = tr["pre_hijack_pct"]
    post_hijack_rej_pct = tr["post_hijack_rej_pct"]
    caught_sec = tr["caught_sec"]

    # Measure imperceptibility on Caller A (Clean vs Phase-Marked, pre-channel)
    pesq_wb, stoi_val = _safe_audio_quality(xa, tx_a, cfg.fs)
    elapsed_s = time.perf_counter() - t0

    # Overall verdict headline & tone (receiver-realistic: reports verified/unverified without leaking attacker method)
    hijack_delay_s: float | None = None
    gate_tag = " Sharpest 65% of frames only." if use_quality_gate else ""
    if effective_hijack_sec is not None:
        if caught_sec is not None:
            hijack_delay_s = float(caught_sec - effective_hijack_sec + 1)
            headline = f"Unverified: auth lost in {hijack_delay_s:.1f} s"
            subtitle = (
                f"The hijack starts at {effective_hijack_sec} s. The alarm comes at {caught_sec + 1} s, over {ch_label}.{gate_tag}"
            )
            tone = "red"
        else:
            headline = "Hijack not caught"
            subtitle = f"The call stayed verified for all {dur} s over {ch_label}.{gate_tag}"
            tone = "red"
    elif double_pct >= 75.0:
        headline = "Double approved"
        subtitle = f"Each side verified the other over {ch_label}.{gate_tag}"
        tone = "green"
    elif b_ver_a_pct >= 60.0 and a_ver_b_pct < 30.0:
        headline = "Unverified: Caller B"
        subtitle = (
            f"Caller A passed {b_ver_a_pct:.0f}% of the checks, Caller B passed {a_ver_b_pct:.0f}%, over {ch_label}.{gate_tag}"
        )
        tone = "red"
    elif a_ver_b_pct >= 60.0 and b_ver_a_pct < 30.0:
        headline = "Unverified: Caller A"
        subtitle = (
            f"Caller B passed {a_ver_b_pct:.0f}% of the checks, Caller A passed {b_ver_a_pct:.0f}%, over {ch_label}.{gate_tag}"
        )
        tone = "red"
    else:
        headline = "Unverified call"
        subtitle = f"Caller A passed {b_ver_a_pct:.0f}% of the checks, Caller B passed {a_ver_b_pct:.0f}%, over {ch_label}.{gate_tag}"
        tone = "red"

    if effective_hijack_sec is not None:
        second_metric = (
            "Time to alarm",
            f"{hijack_delay_s:.1f} s" if hijack_delay_s is not None else "No alarm",
        )
    else:
        second_metric = (
            "Sound quality (PESQ)",
            f"{pesq_wb:.2f}" if pesq_wb is not None else "N/A",
        )

    metrics_cards = [
        ("Double approved", f"{double_pct:.0f}%"),
        second_metric,
    ]
    verdict_html = _build_verdict_html(headline, subtitle, tone, metrics_cards)

    fig = _build_timeline_figure(
        n_win=n_win,
        sc_ab=sc_ab,
        sc_ba=sc_ba,
        act_ab=act_ab,
        act_ba=act_ba,
        mutual_states=mutual_states,
        rule=rule,
        hijack_sec=effective_hijack_sec,
        caught_sec=caught_sec,
    )

    telemetry_md = _build_key_telemetry_md(
        ctx_a=ctx_a,
        ctx_b_tx=ctx_b_tx,
        key_a_text=key_a_hex,
        key_b_text=key_b_hex,
        keys_match=keys_match,
        b_tx_desc=b_tx_desc,
        cfg=cfg,
        strength=strength_val,
    )

    return {
        "verdict_html": verdict_html,
        "figure": fig,
        "audio_a_clean": to_gradio_audio(xa, cfg.fs),
        "audio_a_marked": to_gradio_audio(tx_a, cfg.fs),
        "audio_b_received": to_gradio_audio(rx_at_a, cfg.fs),
        "audit_rows": audit_rows,
        "telemetry_md": telemetry_md,
        # Caller A's view of Caller B, one entry per second
        "b_states": tr["a_checks_b"],
        "b_passes": [None if s is None else bool(s > rule.threshold) for s in sc_ba],
        "summary": {
            "channel": ch_id,
            "scenario": effective_scenario,
            "keys_match": keys_match,
            "n_windows": n_win,
            "active_a": sum(act_ab),
            "active_b": sum(act_ba),
            "b_verifies_a_pct": b_ver_a_pct,
            "a_verifies_b_pct": a_ver_b_pct,
            "double_approved_pct": double_pct,
            "pre_hijack_approved_pct": pre_hijack_pct,
            "post_hijack_rejected_pct": post_hijack_rej_pct,
            "hijack_sec": effective_hijack_sec,
            "caught_sec": caught_sec,
            "hijack_delay_s": hijack_delay_s,
            "pesq_wb": pesq_wb,
            "stoi": stoi_val,
            "runtime_s": round(elapsed_s, 3),
        },
    }


def _pad_or_trim_silence(x: np.ndarray, target_samples: int) -> np.ndarray:
    """Trim or zero-pad audio to `target_samples` without looping speech."""
    if len(x) >= target_samples:
        return x[:target_samples].copy()
    out = np.zeros(target_samples, dtype=np.float64)
    out[: len(x)] = x
    return out


# ---------------------------------------------------------------------------
# Real-time second-by-second live call streaming (tab "Real-time call")
# ---------------------------------------------------------------------------


@dataclass
class LiveStreamSession:
    """Mutable per-call buffer for real-time 1-second incremental verification."""

    caller_b_choice: str
    remote_dur: int
    key_a_hex: str
    key_b_hex: str
    channel_id: str
    channel_label: str
    scenario: str
    hijack_sec: int | None
    strength: float
    keys_match: bool
    ctx_a: CallContext
    ctx_b_tx: CallContext
    b_tx_desc: str
    rx_b_full: np.ndarray
    sc_ba_pre: list[float | None]
    act_ba_pre: list[bool]
    you_samples: np.ndarray
    tx_a_chunks: list[np.ndarray]
    sc_ab: list[float | None]
    act_ab: list[bool]
    sc_ba: list[float | None]
    act_ba: list[bool]
    processed_secs: int
    seed_int: int
    quality_gate_top_frac: float = 1.0
    active: bool = True


def _render_live_snapshot(
    n_win: int,
    sc_ab: list[float | None],
    sc_ba: list[float | None],
    act_ab: list[bool],
    act_ba: list[bool],
    rule: DecisionRule,
    ch_label: str,
    scenario: str,
    hijack_sec: int | None,
    remote_dur: int,
    in_progress: bool,
) -> tuple[str, Figure, list[list[Any]], dict[str, Any]]:
    """Build the verdict banner, timeline figure, and audit rows for the first `n_win` seconds."""
    tr = _summarize_mutual_trace(n_win, act_ab, act_ba, sc_ab, sc_ba, rule, hijack_sec)
    mutual_states = tr["mutual_states"]
    audit_rows = tr["audit_rows"]
    b_ver_you_pct = tr["b_ver_a_pct"]
    you_ver_b_pct = tr["a_ver_b_pct"]
    double_pct = tr["double_pct"]
    caught_sec = tr["caught_sec"]
    latest_state = mutual_states[-1] if mutual_states else "WARMING_UP"
    live_prefix = "Live: " if in_progress else ""
    remote_note = f" Caller B stopped talking at {remote_dur} s." if n_win > remote_dur else ""

    hijack_delay_s: float | None = None
    if hijack_sec is not None and caught_sec is not None:
        hijack_delay_s = float(caught_sec - hijack_sec + 1)
        headline = f"{live_prefix}Unverified, auth lost in {hijack_delay_s:.1f} s"
        subtitle = f"The alarm came at {caught_sec + 1} s over {ch_label}.{remote_note}"
        tone = "red"
    elif latest_state == "WARMING_UP" and in_progress:
        active_cnt = min(sum(act_ab[:n_win]), sum(act_ba[:n_win]))
        headline = f"Live: warming up ({active_cnt}/{rule.n})"
        subtitle = f"The first verdict needs {rule.n} seconds of speech, and {rule.m} of them must pass."
        tone = "amber"
    elif (in_progress and latest_state == "DOUBLE_APPROVED") or (not in_progress and double_pct >= 75.0):
        headline = f"{live_prefix}Double approved"
        subtitle = f"Each side verified the other over {ch_label}.{remote_note}"
        tone = "green"
    elif latest_state == "B_REJECTED" or (b_ver_you_pct >= 60.0 and you_ver_b_pct < 30.0):
        headline = f"{live_prefix}Unverified: Caller B"
        subtitle = f"Caller A passed {b_ver_you_pct:.0f}% of the checks, Caller B passed {you_ver_b_pct:.0f}%, over {ch_label}.{remote_note}"
        tone = "red"
    elif latest_state == "A_REJECTED" or (you_ver_b_pct >= 60.0 and b_ver_you_pct < 30.0):
        headline = f"{live_prefix}Unverified: Caller A"
        subtitle = f"Caller B passed {you_ver_b_pct:.0f}% of the checks, Caller A passed {b_ver_you_pct:.0f}%, over {ch_label}.{remote_note}"
        tone = "red"
    else:
        headline = f"{live_prefix}Unverified call"
        subtitle = f"Caller A passed {b_ver_you_pct:.0f}% of the checks, Caller B passed {you_ver_b_pct:.0f}%, over {ch_label}.{remote_note}"
        tone = "red"

    if hijack_delay_s is not None:
        metrics_cards = [("Elapsed", f"{n_win} s"), ("Time to alarm", f"{hijack_delay_s:.1f} s")]
    else:
        metrics_cards = [("Elapsed", f"{n_win} s"), ("Double approved", f"{double_pct:.0f}%")]

    verdict_html = _build_verdict_html(headline, subtitle, tone, metrics_cards)
    fig = _build_timeline_figure(
        n_win=max(n_win, 1),
        sc_ab=sc_ab[:n_win],
        sc_ba=sc_ba[:n_win],
        act_ab=act_ab[:n_win],
        act_ba=act_ba[:n_win],
        mutual_states=mutual_states,
        rule=rule,
        hijack_sec=hijack_sec if (hijack_sec is not None and n_win > hijack_sec) else None,
        caught_sec=caught_sec,
    )
    summary = {
        "n_win": n_win,
        "b_verifies_you_pct": b_ver_you_pct,
        "you_verify_b_pct": you_ver_b_pct,
        "double_approved_pct": double_pct,
        "hijack_delay_s": hijack_delay_s,
        "latest_state": latest_state,
    }
    return verdict_html, fig, audit_rows, summary


def init_live_stream_session(
    caller_b_choice: str,
    remote_dur_sec: int = 10,
    key_a_hex: str = DEFAULT_SECRET_KEY,
    key_b_hex: str = DEFAULT_SECRET_KEY,
    channel_name: str = "opus_16k",
    scenario: str = SCENARIO_BOTH_GENUINE,
    hijack_sec: int = 6,
    strength: float = 1.0,
    use_quality_gate: bool = False,
) -> tuple[LiveStreamSession, tuple[int, np.ndarray]]:
    """Pre-prepare Caller B's stream so live 1-second mic chunks verify in <100 ms each."""
    state = get_demo_state()
    cfg = state.cfg
    detector = state.detector

    remote_dur = int(np.clip(int(remote_dur_sec), 6, 20))
    strength_val = float(np.clip(float(strength), 0.25, 3.0))
    ch_id = resolve_channel(channel_name)
    ch_label = channel_display_label(ch_id)

    xb_clip, label_b = load_speaker_or_custom_audio(caller_b_choice, None, remote_dur)
    key_a = derive_secret_key(key_a_hex)
    key_b = derive_secret_key(key_b_hex)
    keys_match = key_a == key_b

    ctx_a = CallContext(key=key_a, n_x=BASE_N_X, n_y=BASE_N_Y, start_window=BASE_START_WINDOW)
    ctx_b_tx = CallContext(key=key_b, n_x=BASE_N_X, n_y=BASE_N_Y, start_window=BASE_START_WINDOW)

    seed_tag = f"rt|{label_b}|{remote_dur}|{key_a.hex()[:8]}|{key_b.hex()[:8]}|{ch_id}|{scenario}|{hijack_sec}|{strength_val:.2f}"
    seed_int = int.from_bytes(hashlib.sha256(seed_tag.encode()).digest()[:8], "big")
    rng_b = np.random.default_rng(seed_int ^ 0xB0B55)

    tx_b, ctx_b_tx, keys_match, effective_hijack_sec, b_tx_desc, _ = _synthesize_caller_b_tx(
        xb=xb_clip,
        tx_a=None,
        ctx_a=ctx_a,
        ctx_b_tx=ctx_b_tx,
        key_b_hex=key_b_hex,
        keys_match=keys_match,
        scenario=scenario,
        dur=remote_dur,
        hijack_sec=hijack_sec,
        strength_val=strength_val,
        cfg=cfg,
        rng_b=rng_b,
    )

    q_top = 0.65 if use_quality_gate else 1.0
    if scenario == SCENARIO_REFLECTION:
        rx_b_full = np.zeros_like(xb_clip)
        sc_ba_pre: list[float | None] = []
        act_ba_pre: list[bool] = []
    else:
        rx_b_full = apply_channel(tx_b, ch_id, cfg.fs, rng_b, max_delay_s=cfg.max_delay_s)
        act_ba_pre, sc_ba_pre = _extract_window_scores(
            rx_b_full, ctx_a, Direction.B_TO_A, cfg, detector, strength_val, q_top
        )

    session = LiveStreamSession(
        caller_b_choice=caller_b_choice,
        remote_dur=remote_dur,
        key_a_hex=key_a_hex,
        key_b_hex=key_b_hex,
        channel_id=ch_id,
        channel_label=ch_label,
        scenario=scenario,
        hijack_sec=effective_hijack_sec,
        strength=strength_val,
        keys_match=keys_match,
        ctx_a=ctx_a,
        ctx_b_tx=ctx_b_tx,
        b_tx_desc=b_tx_desc,
        rx_b_full=rx_b_full,
        sc_ba_pre=sc_ba_pre,
        act_ba_pre=act_ba_pre,
        you_samples=np.zeros(0, dtype=np.float64),
        tx_a_chunks=[],
        sc_ab=[],
        act_ab=[],
        sc_ba=[],
        act_ba=[],
        processed_secs=0,
        seed_int=seed_int,
        quality_gate_top_frac=q_top,
        active=True,
    )
    return session, to_gradio_audio(xb_clip, cfg.fs)


def step_live_stream_chunk(
    session: LiveStreamSession | None,
    mic_chunk: tuple[int, np.ndarray] | None,
    caller_b_choice: str,
    remote_dur_sec: int,
    key_a_hex: str,
    key_b_hex: str,
    channel_name: str,
    scenario: str,
    hijack_sec: int,
    strength: float,
    use_quality_gate: bool = False,
) -> tuple[LiveStreamSession, str, Figure | None, list[list[Any]], dict[str, Any]]:
    """Process one incoming streaming mic chunk and update the live plot whenever a new second completes."""
    state = get_demo_state()
    cfg = state.cfg
    rule = state.rule
    detector = state.detector

    if session is None or not session.active:
        session, _ = init_live_stream_session(
            caller_b_choice=caller_b_choice,
            remote_dur_sec=remote_dur_sec,
            key_a_hex=key_a_hex,
            key_b_hex=key_b_hex,
            channel_name=channel_name,
            scenario=scenario,
            hijack_sec=hijack_sec,
            strength=strength,
            use_quality_gate=use_quality_gate,
        )

    if mic_chunk is None:
        return session, "", None, [], {"n_win": session.processed_secs}

    sr, raw = mic_chunk
    wav_chunk = _normalize_waveform(raw, int(sr), cfg.fs)
    if len(wav_chunk) == 0:
        return session, "", None, [], {"n_win": session.processed_secs}

    # Cap at 30 seconds of live recording to stay responsive
    max_samples = 30 * cfg.fs
    if len(session.you_samples) < max_samples:
        session.you_samples = np.concatenate([session.you_samples, wav_chunk])[:max_samples]

    available_secs = len(session.you_samples) // cfg.fs
    while session.processed_secs < available_secs:
        w = session.processed_secs
        win_raw = session.you_samples[w * cfg.fs : (w + 1) * cfg.fs]
        ctx_w = replace(session.ctx_a, start_window=session.ctx_a.start_window + w)
        rng_w = np.random.default_rng(session.seed_int ^ (0xA11CE + w))

        tx_w = embed_signal(win_raw, ctx_w, Direction.A_TO_B, cfg.carrier, strength=session.strength)
        session.tx_a_chunks.append(tx_w)
        rx_w = apply_channel(tx_w, session.channel_id, cfg.fs, rng_w, max_delay_s=cfg.max_delay_s)
        feats_w = extract_signal_features(
            rx_w,
            ctx_w,
            Direction.A_TO_B,
            cfg.carrier,
            cfg.detector,
            strength=session.strength,
            quality_gate_top_frac=session.quality_gate_top_frac,
        )
        if feats_w and feats_w[0].active:
            session.act_ab.append(True)
            session.sc_ab.append(float(detector.score_window(feats_w[0].candidates)))
        else:
            session.act_ab.append(False)
            session.sc_ab.append(None)

        if session.scenario == SCENARIO_REFLECTION:
            feats_refl = extract_signal_features(
                rx_w,
                ctx_w,
                Direction.B_TO_A,
                cfg.carrier,
                cfg.detector,
                strength=session.strength,
                quality_gate_top_frac=session.quality_gate_top_frac,
            )
            if feats_refl and feats_refl[0].active:
                session.act_ba.append(True)
                session.sc_ba.append(float(detector.score_window(feats_refl[0].candidates)))
            else:
                session.act_ba.append(False)
                session.sc_ba.append(None)
        elif w < len(session.act_ba_pre):
            session.act_ba.append(session.act_ba_pre[w])
            session.sc_ba.append(session.sc_ba_pre[w])
        else:
            # Remote caller finished talking; trailing windows are silent and skipped by VAD
            session.act_ba.append(False)
            session.sc_ba.append(None)

        session.processed_secs += 1

    if session.processed_secs == 0:
        html = _build_verdict_html(
            "Live: listening",
            "The first score appears after one second.",
            "amber",
            [("Elapsed", "< 1 s"), ("Status", "Listening")],
        )
        return session, html, None, [], {"n_win": 0}

    verdict_html, fig, audit_rows, summary = _render_live_snapshot(
        n_win=session.processed_secs,
        sc_ab=session.sc_ab,
        sc_ba=session.sc_ba,
        act_ab=session.act_ab,
        act_ba=session.act_ba,
        rule=rule,
        ch_label=session.channel_label,
        scenario=session.scenario,
        hijack_sec=session.hijack_sec,
        remote_dur=session.remote_dur,
        in_progress=True,
    )
    return session, verdict_html, fig, audit_rows, summary


def finalize_live_stream_session(session: LiveStreamSession | None) -> dict[str, Any]:
    """Finalize a live streaming call and produce A/B audio clips plus full telemetry."""
    state = get_demo_state()
    cfg = state.cfg
    rule = state.rule

    if session is None or session.processed_secs == 0:
        html = _build_verdict_html(
            "No call yet",
            "Press Start call. The check updates every second.",
            "amber",
            [("Elapsed", "0 s"), ("Rule", "4 of 5 seconds")],
        )
        return {
            "verdict_html": html,
            "figure": None,
            "audio_you_clean": None,
            "audio_you_marked": None,
            "audio_b_received": None,
            "audit_rows": [],
            "telemetry_md": "",
            "summary": {"n_win": 0},
        }

    session.active = False
    verdict_html, fig, audit_rows, summary = _render_live_snapshot(
        n_win=session.processed_secs,
        sc_ab=session.sc_ab,
        sc_ba=session.sc_ba,
        act_ab=session.act_ab,
        act_ba=session.act_ba,
        rule=rule,
        ch_label=session.channel_label,
        scenario=session.scenario,
        hijack_sec=session.hijack_sec,
        remote_dur=session.remote_dur,
        in_progress=False,
    )

    n_samples = session.processed_secs * cfg.fs
    xa_final = session.you_samples[:n_samples]
    tx_a_final = np.concatenate(session.tx_a_chunks) if session.tx_a_chunks else xa_final
    rx_b_audio = (
        tx_a_final
        if session.scenario == SCENARIO_REFLECTION
        else _pad_or_trim_silence(session.rx_b_full, n_samples)
    )
    telemetry_md = _build_key_telemetry_md(
        ctx_a=session.ctx_a,
        ctx_b_tx=session.ctx_b_tx,
        key_a_text=session.key_a_hex,
        key_b_text=session.key_b_hex,
        keys_match=session.keys_match,
        b_tx_desc=session.b_tx_desc,
        cfg=cfg,
        strength=session.strength,
    )

    return {
        "verdict_html": verdict_html,
        "figure": fig,
        "audio_you_clean": to_gradio_audio(xa_final, cfg.fs),
        "audio_you_marked": to_gradio_audio(tx_a_final, cfg.fs),
        "audio_b_received": to_gradio_audio(rx_b_audio, cfg.fs),
        "audit_rows": audit_rows,
        "telemetry_md": telemetry_md,
        "summary": summary,
    }


def make_stereo_call_audio(xa: np.ndarray, xb: np.ndarray, fs: int) -> tuple[int, np.ndarray]:
    """Pack Caller A (left) and Caller B (right) into one clean stereo 16-bit audio track."""
    n = min(len(xa), len(xb))
    left = np.clip(xa[:n], -0.95, 0.95)
    right = np.clip(xb[:n], -0.95, 0.95)
    # Gentle 80/20 stereo separation so both voices are clear on speakers or headphones
    ch_l = 0.85 * left + 0.15 * right
    ch_r = 0.15 * left + 0.85 * right
    stereo = np.column_stack([ch_l, ch_r])
    pcm = np.round(np.clip(stereo, -0.95, 0.95) * 32767.0).astype(np.int16)
    return int(fs), pcm


def build_realtime_studio_frames(
    caller_a_choice: str,
    caller_b_choice: str,
    remote_dur_sec: int = 12,
    key_a_hex: str = DEFAULT_SECRET_KEY,
    key_b_hex: str = DEFAULT_SECRET_KEY,
    channel_name: str = "opus_16k",
    scenario: str = SCENARIO_BOTH_GENUINE,
    hijack_sec: int = 7,
    strength: float = 1.0,
    use_quality_gate: bool = False,
) -> dict[str, Any]:
    """Precompute a two-party real-time call (Caller A <-> Caller B) for live 1 s playback."""
    state = get_demo_state()
    call_dur = int(np.clip(int(remote_dur_sec), 8, 20))
    xa_clip, _ = load_speaker_or_custom_audio(caller_a_choice, None, call_dur)
    xb_clip, _ = load_speaker_or_custom_audio(caller_b_choice, None, call_dur)
    session, _ = init_live_stream_session(
        caller_b_choice=caller_b_choice,
        remote_dur_sec=call_dur,
        key_a_hex=key_a_hex,
        key_b_hex=key_b_hex,
        channel_name=channel_name,
        scenario=scenario,
        hijack_sec=hijack_sec,
        strength=strength,
        use_quality_gate=use_quality_gate,
    )
    stereo_call = make_stereo_call_audio(xa_clip, xb_clip, state.cfg.fs)
    return {
        "session": session,
        "xa_clip": xa_clip,
        "stereo_call": stereo_call,
        "call_dur": call_dur,
    }
