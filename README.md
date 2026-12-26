# Phase-Auth

**Both sides of a voice call prove who they are continuously, using a secret phase pattern no one can hear.**

Phase-Auth hides a secret, time-varying phase pattern inside each caller's own live speech. A shared 256-bit key,
per-call counters, and a synchronized 1 s clock determine a fresh 3-section all-pass filter for every second and every
direction (`A->B`, `B->A`). Both phones verify each other blindly throughout the call without access to the original
waveform. A cloned voice, a recording of an old call, a stale window, or your own voice reflected back carries the
wrong phase signature and fails verification.

> **Status:** working research implementation (`v0.1`, CS 568 Speech Processing, TED University, Fall 2026).
> The keyed all-pass carrier, 14-channel simulator, A1-A5 attack suite, blind LPC-STFT feature extractor, dual-GMM
> detector, mutual two-way simulator, and evaluation harness are implemented and verified. This is a research
> prototype, not a production telephony security library.

## Architecture

### Mutual Two-Way Protocol

```mermaid
flowchart LR
    A["Caller A<br/>speech"] --> EA["Machine A Embedder<br/>H_w^(A->B) all-pass"]
    EA -- "channel: codec, noise, jitter" --> VB["Machine B Verifier<br/>LPC-16 + 12-D phase + GMM (w +/- 1)"]
    B["Caller B<br/>speech"] --> EB["Machine B Embedder<br/>H_w^(B->A) all-pass"]
    EB -- "channel: codec, noise, jitter" --> VA["Machine A Verifier<br/>LPC-16 + 12-D phase + GMM (w +/- 1)"]
    K(["Shared K + (n_X, n_Y) + clock w<br/>HMAC-SHA256"]) -.-> EA & EB & VA & VB
    VB --> MUT["Mutual 4-of-5 AND<br/>DOUBLE_APPROVED"]
    VA --> MUT
```

### Signal Processing Pipeline (Per 1 s Window)

```text
Sender (Tx)
  speech x[n] (16 kHz)
    --> HMAC-SHA256(K, dir | n_X | n_Y | w) --> 3 spaced poles in [400, 3200] Hz
    --> radii solved to Blauert-Laws peak group-delay curve (strength s = 1.0)
    --> causal 3-section all-pass H_w(z) (50 ms run-in, 20 ms raised-cosine crossfade)
    --> marked speech y[n]  (|H_w(e^jw)| == 1 identically; PESQ-WB 4.498, STOI 0.9975)

Channel
  y[n] --> codec (Opus / G.722 / AMR-NB / GSM) or noise/reverb + 0-20 ms random delay --> r[n]

Receiver (Rx, blind)
  r[n] --> energy VAD gate (>= 25% active 32 ms frames within 30 dB of 95th percentile)
       --> order-16 Levinson-Durbin LPC whitening --> glottal residual e[n]
       --> evaluate D = 8 public decoys + candidate offsets {w-1, w, w+1}:
             * 8 ms pulse-aligned STFT group-delay correlation (2 features)
             * peak-centered STFT phase coherence gain via H^{-1} (3 features)
             * inverse-filter residual log-kurtosis & log-crest gains (4 features)
             * sub-band log-kurtosis z-scores across 400-1200 / 1200-2200 / 2200-3200 Hz (3 features)
       --> dual 8-component diagonal GMM LLR: max over {w-1, w, w+1}
       --> sliding M-of-N rule (M = 4, N = 5, theta = 0.9487) --> VERIFIED / REJECTED
```

## Security Coverage (A1-A5)

| Attack | Threat family | Why it fails |
|---|---|---|
| `unmarked` | A1 (unmarked voice; no synthetic clone tested) | No keyed phase dispersion; 0.00-0.20% Call FAR |
| `wrong_key` | A1 (wrong secret key) | Independent random poles; 0.59-2.46% Call FAR |
| `stale_1` | A2 (1 s replay) | Intentionally inside `w +/- 1` clock tolerance (documented trade-off) |
| `stale_3`, `other_call` | A2 (stale window / old call) | Window index `w` and counters `(n_X, n_Y)` rotate the HMAC key |
| `reflection` | A3 (opposite direction) | Domain tag `A->B` vs `B->A` isolates directions completely |
| `random_strong` | A4 (strong random all-pass) | 8 public decoys normalize away unkeyed phase dispersion (0.00-0.49% FAR) |
| `griffin_lim` | A5 (phase removal) | Destroying phase fails safely to rejection (0.00-1.72% FAR) |

Out of scope: a live man-in-the-middle who relays the real caller's audio in real time or copies the current window
onto different words (Phase-Auth certifies continuous key possession by both endpoints, not word-level binding).

## Module Map

```text
code/
  Makefile                          Reproducible pipeline targets
  README.md                         This file
  phase_auth/
    pyproject.toml / uv.lock        Python 3.12 package managed with uv
    config.toml                     Single experiment config for all runs (seed 20261201)
    src/phase_auth/
      __init__.py                   Package version (`0.1.0`)
      config.py                     Frozen typed dataclasses loaded from `config.toml`
      keys.py                       `Direction`, `CallContext`, HMAC-SHA256 `window_key`, `keyed_rng`
      carrier.py                    `AllPassFilter`, Blauert-Laws solver, public decoys, `embed_signal`
      channels.py                   14 simulated channels (Opus, G.722, AMR-NB, GSM, noise, RIR, delay)
      attacks.py                    A1-A5 attack generators (`generate_attack`, `griffin_lim_resynth`)
      features.py                   LPC-16 residual, 8 ms pulse-aligned GD/coherence, 12-D decoy features
      detectors.py                  `RandomDetector`, `CorrelationDetector`, `GmmDetector` (dual-GMM LLR)
      metrics.py                    Exact ROC EER/AUC, sliding M-of-N rule fitter, TTA, PESQ-WB, STOI
      data.py                       LibriSpeech speaker-disjoint manifest builder, validation gate, loader
      runner.py                     Parallel 5-stage benchmark runner and CSV/JSON exporter
      mutual.py                     20-pair two-way call simulator (`both_genuine` through `mid_call_hijack`)
      cli.py                        `phase-auth` CLI (`data`, `validate`, `run`, `mutual`, `report`)
    tests/
      test_phase_auth.py            Unit and integration tests covering every module and edge case
```

## Reproduction Commands

Requirements: Python 3.12, `uv`, and `ffmpeg` compiled with `libopus`, `g722`, `libopencore_amrnb`, and `libgsm`.
Place LibriSpeech `dev-clean` and `test-clean` under `../benchmark/raw/LibriSpeech/`.

Run from `code/`:

```bash
make sync          # Install locked dependencies into phase_auth/.venv
make data          # Build speaker-disjoint train/dev/test JSONL manifests (20 / 20 / 40 speakers)
make validate      # Run the validation gate (zero speaker overlap, zero utterance reuse)
make lint          # Run ruff static checks across src/ and tests/
make test          # Run the pytest unit test suite
make eval          # Run the full 14-channel, 8-attack, and ablation benchmark -> results/runs/<run_id>/
make mutual        # Run 300 paired two-way mutual calls on the latest run -> mutual_calls.json
make report        # Reprint terminal summary tables from the latest summary.json
make clean-cache   # Remove cached .npz feature tensors and pickled GMMs under phase_auth/cache/
```

To reproduce a named run directly via the CLI:

```bash
uv --directory phase_auth run phase-auth run --run-id v0.1_repro
uv --directory phase_auth run phase-auth mutual ../results/runs/v0.1_repro
uv --directory phase_auth run phase-auth report ../results/runs/v0.1_repro/summary.json
```

## Quick Python Demo

Embed a keyed all-pass phase pattern into mono 16 kHz speech, pass it through 16 kbit/s Opus with random jitter, and
extract the blind 12-D verification features:

```python
import numpy as np
from phase_auth.carrier import embed_signal
from phase_auth.channels import ChannelKind, apply_channel
from phase_auth.config import load_config
from phase_auth.detectors import CorrelationDetector
from phase_auth.features import extract_signal_features
from phase_auth.keys import CallContext, Direction

cfg = load_config()
ctx = CallContext(key=b"\x33" * 32, n_x=7, n_y=9, start_window=1000)

# Replace with any 16 kHz mono float64 speech waveform (for example via soundfile.read)
t = np.arange(5 * cfg.fs) / cfg.fs
speech = 0.3 * np.sin(2 * np.pi * 150 * t) * (1.0 + 0.5 * np.sin(2 * np.pi * 3 * t))

marked = embed_signal(speech, ctx, Direction.A_TO_B, cfg.carrier)
received = apply_channel(marked, ChannelKind.OPUS_16K, cfg.fs, np.random.default_rng(0))

windows = extract_signal_features(received, ctx, Direction.A_TO_B, cfg.carrier, cfg.detector)
det = CorrelationDetector()
scores = [round(det.score_window(w.candidates), 3) for w in windows if w.active]
print("Active windows:", len(scores), "Correlation scores:", scores)
```

## Interactive Gradio Demo

A live call (you speak into a headset, a recorded voice answers, keys and attacks change during the call), a two-party call simulator and an A/B listening screen live in `gradio_demo/` (with its own isolated `.venv` so `phase_auth/uv.lock` stays untouched):

```bash
gradio_demo/run_demo.sh
```

See `gradio_demo/README.md` for the live call, presets, CLI flags (`--no-browser`, `--share`), and verification tests.

## Author

Umay Şamlı, TED University (CS 568 Speech Processing). The project idea came from the CS 568 course advisor.

## License

Apache License 2.0. See [LICENSE](LICENSE).
