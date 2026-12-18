# Phase-Auth Interactive Gradio Demo (CS 568)

Live two-party mutual voice-call authentication simulator built on the verified `phase_auth` research package (`code/phase_auth`).

## One-Command Launch

From this folder (`gradio_demo/`):

```bash
./run_demo.sh
```

By default the server binds to `http://127.0.0.1:7860` and automatically opens your web browser.

### Optional Flags and Environment Variables

```bash
# Headless launch (no browser popup, useful for remote SSH or CI checks)
./run_demo.sh --no-browser

# Custom port or public Gradio share link
PHASE_AUTH_DEMO_PORT=7866 ./run_demo.sh --no-browser
./run_demo.sh --share
```

On first run, `run_demo.sh` automatically creates an isolated `uv` virtual environment at `gradio_demo/.venv` and installs `requirements.txt` (leaving `code/phase_auth/uv.lock` completely untouched). Startup loads the cached multi-channel dual-GMM detector (`code/phase_auth/cache/gmm_multi.pkl`) in under 0.1 s.

## What You Can Demonstrate Live

### Tab 1: Mutual Two-Party Call Simulator
- **4 One-Click Presets:**
  1. **Genuine Mutual Call (Opus 16k):** Both callers hold the shared key (`phase-auth-shared-secret-2026`) and reach `DOUBLE APPROVED` over real `ffmpeg` Opus 16 kbps VoIP + random 0-20 ms jitter.
  2. **Wrong Key Impersonator (A1):** Caller B's key differs by a single character (`2027` vs `2026`). Machine B verifies Caller A, while Machine A immediately rejects Caller B (`0% Double Approval`).
  3. **Reflection Attack (A3):** Caller A's genuine `A->B` stream is echoed back to Machine A expecting `B->A`. Domain separation rejects the reflection immediately.
  4. **Mid-Call Hijack @ 7s (Opus 16k):** Caller B starts genuine (`DOUBLE APPROVED`) and is spliced over by an unmarked impersonator at 7 s with a 20 ms raised-cosine crossfade. The 4-of-5 dual-GMM detector trips the alarm within 1-2 s.
- **Interactive Controls:** Edit Caller A or Caller B passphrases live (even 1 character rotates all 3 all-pass poles via `HMAC-SHA256`), switch across 10 held-out `LibriSpeech test-clean` speakers or upload/record custom audio, test 8 real voice channels (`clean`, `opus_16k`, `opus_32k`, `opus_12k`, `amr_12k2`, `g722`, `noise_white_20`, `gsm`), and vary Blauert-Laws embedding strength (`0.5x` to `2.0x`).
- **Outputs:** Verdict banner with live PESQ-WB / STOI and runtime, dual-GMM LLR timeline plot, 3 playable audio clips (Clean A vs Phase-Marked A for A/B listening, plus Post-Channel/Post-Attack B), per-second 4-of-5 audit table, and exact Window 0 / Window 5 pole-frequency telemetry.

### Tab 2: Single-Stream A/B Listening & Custom Voice Test
- Record live from a microphone or upload any audio file (automatically converted to mono 16 kHz float64).
- Compare **Original Clean Audio** vs **Phase-Marked Audio** at `1.0x` vs `2.0x` strength alongside the analytic group-delay curve plotted against the Blauert-Laws (1978) audibility limit.

## Verification Tests

Run the automated test suite from `gradio_demo/`:

```bash
.venv/bin/pytest -v test_demo.py
```
