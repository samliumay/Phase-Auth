"""LibriSpeech speaker-disjoint manifest builder, validation gate, and audio loader.

Packs consecutive utterances from each speaker into fixed-length 30 s call sides
with zero utterance reuse and strictly disjoint speaker sets across `train`
(20 `dev-clean` speakers), `dev` (20 other `dev-clean` speakers), and `test`
(all 40 `test-clean` speakers).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from .config import Config


@dataclass(frozen=True)
class SideRecord:
    """Metadata describing one fixed-length call side concatenated from one speaker's utterances.

    Attributes:
        side_id: Unique identifier formatted as `"{split}_{speaker_id}_{idx:02d}"`.
        split: Dataset split (`"train"`, `"dev"`, or `"test"`).
        speaker_id: LibriSpeech speaker ID string.
        utterances: Tuple of FLAC paths relative to `cfg.data.corpus_dir`.
        duration_s: Packed speech duration in seconds (capped at `side_seconds`).
        fs: Audio sample rate in Hz (16000).
    """

    side_id: str
    split: str
    speaker_id: str
    utterances: tuple[str, ...]  # paths relative to corpus_dir
    duration_s: float
    fs: int


def _collect_speakers(split_dir: Path, corpus_dir: Path) -> dict[str, list[tuple[str, float]]]:
    """Map `speaker_id -> sorted list of (rel_path, duration_s)` for all 16 kHz FLAC files."""
    if not split_dir.exists():
        raise FileNotFoundError(f"LibriSpeech split directory not found: {split_dir}")
    by_spk: dict[str, list[tuple[str, float]]] = {}
    for flac in sorted(split_dir.rglob("*.flac")):
        info = sf.info(flac)
        if info.samplerate != 16000:
            continue
        spk = flac.parts[-3]
        rel = str(flac.relative_to(corpus_dir))
        by_spk.setdefault(spk, []).append((rel, float(info.duration)))
    return by_spk


def _pack_sides(
    split_name: str,
    speakers: list[str],
    by_spk: dict[str, list[tuple[str, float]]],
    target_s: float,
    sides_per_speaker: int,
    fs: int,
) -> list[SideRecord]:
    """Greedily pack non-overlapping utterances per speaker into `target_s`-second call sides."""
    records: list[SideRecord] = []
    for spk in speakers:
        utts = by_spk[spk]
        cursor = 0
        for s_idx in range(sides_per_speaker):
            chosen: list[str] = []
            acc = 0.0
            while cursor < len(utts) and acc < target_s:
                rel, dur = utts[cursor]
                chosen.append(rel)
                acc += dur
                cursor += 1
            if acc < target_s * 0.8:
                break
            records.append(
                SideRecord(
                    side_id=f"{split_name}_{spk}_{s_idx:02d}",
                    split=split_name,
                    speaker_id=spk,
                    utterances=tuple(chosen),
                    duration_s=round(min(acc, target_s), 3),
                    fs=fs,
                )
            )
    return records


def build_manifests(cfg: Config) -> dict[str, list[SideRecord]]:
    """Build speaker-disjoint train, dev, and test manifests from LibriSpeech.

    Shuffles `dev-clean` speakers deterministically with `cfg.seed`, assigns the
    first `train_speakers` to `train` and the next `dev_speakers` to `dev`, assigns
    all `test-clean` speakers to `test`, and writes JSONL manifests under
    `cfg.data.manifest_dir`.

    Args:
        cfg: Loaded experiment configuration.

    Returns:
        Mapping `{"train": [...], "dev": [...], "test": [...]}` of `SideRecord` lists.

    Raises:
        FileNotFoundError: If `dev-clean` or `test-clean` is missing.
        ValueError: If `train_speakers + dev_speakers` exceeds available `dev-clean` speakers.
    """
    dev_by_spk = _collect_speakers(cfg.data.corpus_dir / "dev-clean", cfg.data.corpus_dir)
    test_by_spk = _collect_speakers(cfg.data.corpus_dir / "test-clean", cfg.data.corpus_dir)

    rng = np.random.default_rng(cfg.seed)
    dev_spks = sorted(dev_by_spk.keys())
    rng.shuffle(dev_spks)

    n_train = cfg.data.train_speakers
    n_dev = cfg.data.dev_speakers
    if n_train + n_dev > len(dev_spks):
        raise ValueError(f"Requested {n_train}+{n_dev} speakers, only {len(dev_spks)} in dev-clean")

    train_spks = sorted(dev_spks[:n_train])
    val_spks = sorted(dev_spks[n_train : n_train + n_dev])
    test_spks = sorted(test_by_spk.keys())

    splits = {
        "train": _pack_sides(
            "train", train_spks, dev_by_spk, cfg.data.side_seconds, cfg.data.sides_per_speaker, cfg.fs
        ),
        "dev": _pack_sides(
            "dev", val_spks, dev_by_spk, cfg.data.side_seconds, cfg.data.sides_per_speaker, cfg.fs
        ),
        "test": _pack_sides(
            "test", test_spks, test_by_spk, cfg.data.side_seconds, cfg.data.sides_per_speaker, cfg.fs
        ),
    }

    cfg.data.manifest_dir.mkdir(parents=True, exist_ok=True)
    for name, recs in splits.items():
        out_path = cfg.data.manifest_dir / f"{name}.jsonl"
        with out_path.open("w") as f:
            for r in recs:
                f.write(json.dumps(asdict(r)) + "\n")
    return splits


def load_manifest(cfg: Config, split: str) -> list[SideRecord]:
    """Load `SideRecord` entries from `{manifest_dir}/{split}.jsonl`."""
    path = cfg.data.manifest_dir / f"{split}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Manifest not found: {path} (run `phase-auth data` first)")
    records: list[SideRecord] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        records.append(
            SideRecord(
                side_id=str(raw["side_id"]),
                split=str(raw["split"]),
                speaker_id=str(raw["speaker_id"]),
                utterances=tuple(raw["utterances"]),
                duration_s=float(raw["duration_s"]),
                fs=int(raw["fs"]),
            )
        )
    return records


def validate_manifests(cfg: Config) -> dict[str, int]:
    """Run the dataset validation gate across train, dev, and test manifests.

    Verifies non-empty splits, matching split labels and sample rates, zero
    cross-split speaker leakage, zero utterance reuse, and existence of every
    referenced FLAC file on disk.

    Args:
        cfg: Loaded experiment configuration.

    Returns:
        Dictionary of side and speaker counts per split.

    Raises:
        ValueError: On schema mismatch, speaker leakage, or utterance reuse.
        FileNotFoundError: On missing manifest or FLAC files.
    """
    seen_speakers: dict[str, str] = {}
    seen_utts: dict[str, str] = {}
    counts: dict[str, int] = {}

    for split in ("train", "dev", "test"):
        recs = load_manifest(cfg, split)
        if not recs:
            raise ValueError(f"Empty split: {split}")
        split_spks = set()
        for r in recs:
            if r.split != split:
                raise ValueError(f"Record {r.side_id} has split={r.split} inside {split}.jsonl")
            if r.fs != cfg.fs:
                raise ValueError(f"Record {r.side_id} has fs={r.fs} != {cfg.fs}")
            if r.speaker_id in seen_speakers and seen_speakers[r.speaker_id] != split:
                raise ValueError(
                    f"Speaker leakage: {r.speaker_id} in both {seen_speakers[r.speaker_id]} and {split}"
                )
            seen_speakers[r.speaker_id] = split
            split_spks.add(r.speaker_id)
            for u in r.utterances:
                if u in seen_utts:
                    raise ValueError(f"Utterance reuse: {u} already in {seen_utts[u]}")
                seen_utts[u] = f"{split}/{r.side_id}"
                full = cfg.data.corpus_dir / u
                if not full.exists():
                    raise FileNotFoundError(f"Missing audio file referenced in manifest: {full}")
        counts[f"{split}_sides"] = len(recs)
        counts[f"{split}_speakers"] = len(split_spks)
    return counts


def load_side_audio(rec: SideRecord, cfg: Config) -> np.ndarray:
    """Concatenate a side's utterances into a mono float64 waveform of exact target length.

    Truncates or zero-pads to `round(cfg.data.side_seconds * cfg.fs)` samples and
    soft peak-normalizes signals exceeding `0.95` to prevent PCM-16 codec clipping.

    Args:
        rec: Side manifest record.
        cfg: Loaded experiment configuration.

    Returns:
        1-D float64 mono waveform of length `round(side_seconds * fs)`.

    Raises:
        ValueError: If any utterance's sample rate does not match `cfg.fs`.
    """
    target_len = int(round(cfg.data.side_seconds * cfg.fs))
    chunks: list[np.ndarray] = []
    total = 0
    for rel in rec.utterances:
        x, sr = sf.read(cfg.data.corpus_dir / rel, dtype="float64")
        if sr != cfg.fs:
            raise ValueError(f"Unexpected sample rate {sr} in {rel}")
        if x.ndim > 1:
            x = x.mean(axis=1)
        chunks.append(x)
        total += len(x)
        if total >= target_len:
            break
    y = np.concatenate(chunks) if chunks else np.zeros(target_len, dtype=np.float64)
    if len(y) >= target_len:
        y = y[:target_len]
    else:
        y = np.pad(y, (0, target_len - len(y)))
    # Peak-normalize softly so clipping never occurs in codecs
    peak = float(np.max(np.abs(y)))
    if peak > 0.95:
        y = y * (0.95 / peak)
    return y
