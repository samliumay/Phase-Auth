# Phase-Auth

Continuous mutual voice-call authentication using keyed, inaudible all-pass phase patterns.

Each caller embeds a fresh 3-section all-pass filter into live 16 kHz speech every second. The filter is derived from a shared 256-bit secret, per-call counters `(n_X, n_Y)`, direction (`A->B` vs `B->A`), and a synchronized 1 s clock `w`. Both endpoints verify each other blindly without the original waveform. Unmarked speech, wrong secrets, stale windows, old calls, and reflected audio fail verification.

> Research prototype (`v0.1`, CS 568 Speech Processing, TED University, Fall 2026). Built for offline benchmarks and an interactive demo; unhardened for production telephony.

## How it works

1. **Embed:** Every 1 s window hashes `HMAC-SHA256(K, dir | n_X | n_Y | w)` to pick 3 spaced poles in `[400, 3200]` Hz, with radii solved to the Blauert-Laws peak group-delay curve at `strength = 1.0`. Speech runs through the causal all-pass cascade `H_w(z)` with 50 ms run-in and 20 ms raised-cosine crossfade. Unit magnitude (`|H_w(e^jw)| == 1`) preserves audio quality at **PESQ-WB 4.498** and **STOI 0.9975**.
2. **Channel:** Speech traverses one of 14 simulated channels covering Opus 6-32 kbps, G.722, AMR-NB 4.75/12.2 kbps, GSM, white/babble noise, and reverb, plus a random 0-20 ms delay.
3. **Verify:** An energy VAD keeps windows where at least 25% of 32 ms frames sit within 30 dB of the 95th percentile. Order-16 Levinson-Durbin LPC whitens each active window into a glottal residual. Across offsets `{w-1, w, w+1}`, the verifier normalizes 12 features against `D = 8` public decoys: 8 ms pulse-aligned STFT group-delay correlation, phase coherence gain under `H^{-1}`, residual log-kurtosis and log-crest gains, and sub-band log-kurtosis z-scores across 400-1200, 1200-2200, and 2200-3200 Hz.
4. **Decide:** A dual 8-component diagonal GMM outputs the max log-likelihood ratio across `{w-1, w, w+1}`. Each side applies a sliding M-of-N rule (`M = 4`, `N = 5`, `theta = 0.9487`). Both sides must verify simultaneously for `DOUBLE_APPROVED`.

## Security coverage (A1-A5)

| Attack | Threat family | Result |
|---|---|---|
| `unmarked` | A1 (unmarked voice; no synthetic clone tested) | 0.00-0.20% Call FAR; lacks keyed phase dispersion |
| `wrong_key` | A1 (wrong secret) | 0.59-2.46% Call FAR; independent random poles |
| `stale_1` | A2 (1 s replay) | Inside `w +/- 1` clock tolerance (documented trade-off) |
| `stale_3`, `other_call` | A2 (stale window / old call) | Window `w` and counters `(n_X, n_Y)` rotate the HMAC input |
| `reflection` | A3 (opposite direction) | Domain tag `A->B` vs `B->A` isolates directions |
| `random_strong` | A4 (strong random all-pass) | 0.00-0.49% Call FAR; 8 public decoys normalize unkeyed dispersion |
| `griffin_lim` | A5 (phase removal) | 0.00-1.72% Call FAR; phase destruction fails to rejection |

Out of scope: a live man-in-the-middle relaying the real caller's audio in real time or copying the current window onto different words. Phase-Auth certifies continuous endpoint secret possession; it does not bind individual words.

## Quickstart

Requires Python 3.12, `uv`, and `ffmpeg` compiled with `libopus`, `g722`, `libopencore_amrnb`, and `libgsm`.

```bash
make sync    # Install locked dependencies into phase_auth/.venv
make test    # Run the pytest unit and integration suite
make lint    # Run ruff checks on src/ and tests/
```

Minimal embed-channel-verify snippet (`uv --directory phase_auth run python`):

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

t = np.arange(5 * cfg.fs) / cfg.fs
speech = 0.3 * np.sin(2 * np.pi * 150 * t) * (1.0 + 0.5 * np.sin(2 * np.pi * 3 * t))

marked = embed_signal(speech, ctx, Direction.A_TO_B, cfg.carrier)
received = apply_channel(marked, ChannelKind.OPUS_16K, cfg.fs, np.random.default_rng(0))

windows = extract_signal_features(received, ctx, Direction.A_TO_B, cfg.carrier, cfg.detector)
det = CorrelationDetector()
scores = [round(det.score_window(w.candidates), 3) for w in windows if w.active]
print("Active windows:", len(scores), "Correlation scores:", scores)
```

For the live headset call and call simulator in `gradio_demo/` (isolated `.venv`, see [gradio_demo/README.md](gradio_demo/README.md)):

```bash
gradio_demo/run_demo.sh
```

## Rust engine & CLI

A standalone pure-Rust workspace lives in `rust/` (`rust/crates/phase-auth-core` + `phase-auth-cli`) implementing the keyed all-pass carrier, 12-D LPC-STFT extractor, Dual-GMM EM trainer, 14 channels, and A1-A5 attacks with zero Python dependency. Release profiling (`phase-auth speed`) runs at **12.8 ms/window** (**77.9x real-time**) with **2.7 µs** Dual-GMM LLR inference per window.

```bash
cd rust && cargo run --release --bin phase-auth -- train      # Fit Dual-GMM + calibrate M-of-N
cd rust && cargo run --release --bin phase-auth -- benchmark  # 14-channel & 8-attack sweep
cd rust && cargo run --release --bin phase-auth -- verify --wav clip.wav --embed-first
cd rust && cargo run --release --bin phase-auth -- speed      # Per-window & GMM latency profile
```

## Desktop app

A Tauri 2 desktop workbench in `desktop/` links directly to `phase-auth-core` for in-app Dual-GMM EM training, all 14 channels, A1-A5 attacks + mid-call hijack, WAV verification, and interactive phase/score timelines.

```bash
cd desktop && npm install && npm run dev    # Launch desktop app (or `npm run test` / `npm run lint`)
```

To reproduce the LibriSpeech benchmark, place `dev-clean` and `test-clean` at `../benchmark/raw/LibriSpeech/` and run:

```bash
make data      # Speaker-disjoint manifests (20 / 20 / 40 speakers, seed 20261201)
make validate  # Zero speaker overlap and zero utterance reuse gate
make eval      # 14 channels, 8 attacks, and ablations -> ../results/runs/<run_id>/
make mutual    # 300 paired two-way calls on the latest run -> mutual_calls.json
make report    # Reprint terminal tables from the latest summary.json
```

## Project layout

```text
Makefile                   Sync, test, lint, and benchmark targets
phase_auth/
  config.toml              Experiment configuration (seed 20261201)
  pyproject.toml / uv.lock Python 3.12 package managed with uv
  src/phase_auth/
    config.py              Frozen typed dataclasses loaded from config.toml
    keys.py                Direction, CallContext, HMAC-SHA256 window_key, keyed_rng
    carrier.py             AllPassFilter, Blauert-Laws solver, public decoys, embed_signal
    channels.py            14 simulated channels (Opus, G.722, AMR-NB, GSM, noise, RIR, delay)
    attacks.py             A1-A5 attack generators and Griffin-Lim phase destruction
    features.py            Order-16 LPC residual, 8 ms GD/coherence, 12-D decoy features
    detectors.py           RandomDetector, CorrelationDetector, GmmDetector
    metrics.py             Exact ROC EER/AUC, sliding M-of-N fitter, TTA, PESQ-WB, STOI
    data.py                LibriSpeech speaker-disjoint manifest builder and validation gate
    runner.py              Parallel 5-stage evaluation runner and CSV/JSON exporter
    mutual.py              20-pair two-way call simulator
    cli.py                 phase-auth CLI (data, validate, run, mutual, report)
  tests/test_phase_auth.py Unit and integration tests
gradio_demo/               Interactive live-call and call-simulator web demo
rust/                      Pure-Rust phase-auth-core library and phase-auth-cli workspace
desktop/                   Tauri 2 desktop workbench linked to phase-auth-core (`src-tauri/`, `ui/`)
LICENSE                    Apache License 2.0
```

## Author and license

Umay Şamlı, TED University, CS 568 Speech Processing. Project idea by the CS 568 course advisor.

Licensed under the [Apache License 2.0](LICENSE).
