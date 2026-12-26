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

### Tab 1: Talk live
You speak into a headset, a recorded held-out speaker answers, and both directions are checked every second.

1. Pick the **headset** as microphone and press **Test microphone** (the first **Start call** does it by itself; a headset is picked automatically): 8 s of normal speech. It measures the room noise in the pauses and tries the whole method on your voice (`Ready`, `Weak` or too little speech).
2. Press **Start call** and talk. Both sides need 5 s of speech before **Double approved**.
3. During the call: **Change one key character** (both directions fail), **Perfect voice clone** (the same recording without the mark), **Old pattern** (right key, 3 s old), **Real caller** (back to normal). Both keys can also be typed.

- Without a microphone, choose "No microphone: recorded voice speaks for you".
- Keep the phone line on **G.722** (HD voice). On headset calls recorded after the rule was fixed, both sides were approved 100% of the time over G.722, 94% over Opus 32k and 61% over Opus 16k (`results/analysis/paper_1.5_derived/real_headset_check.json`; one voice, one headset).
- Single seconds still turn red with a real headset (about 3 in 10). Part of the reason is lost treble (`real_headset_cause.json`); the five-second mean absorbs it.
- Speak close to the microphone. A far microphone fails, because the room is recorded before the mark is added. Simulated headset and laptop microphones reach 100% (`live_call_simulation.json`).
- Every microphone test and call is saved in `recordings/` (microphone sound, the other caller as heard, result of every second). The folder is ignored by git and nothing is uploaded; delete it whenever you like.
- Differences from the package: the verdict is the mean score of the last 5 spoken seconds (approved above 0.85, lost below -1) instead of 4 of 5 passes; only the current second's pattern is accepted, because both phones share one clock; speech must be 9 dB above the room noise; a verdict is cleared after 10 s of silence instead of 3 s.
- Code: `live_call.py` (engine and routes under `/live`) and `assets/live_call.html` (page).

### Tab 2: Demo call
You hear the call as Caller A, and the boxes and the verdict move with the sound (`call_player.py`, `assets/call_player.js`). A scenario button or **Play the call** starts it.

- **4 One-Click Presets:**
  1. **Genuine call (Opus 16k):** Both callers hold the shared key (`phase-auth-shared-secret-2026`) and reach **Double approved** over real `ffmpeg` Opus 16 kbps VoIP + random 0-20 ms jitter.
  2. **Wrong key (impersonator, A1):** Caller B's key differs by a single character (`2027` vs `2026`). Machine B verifies Caller A, while Machine A immediately rejects Caller B (`0% Double Approval`).
  3. **Reflection attack (A3):** Caller A's genuine `A->B` stream is echoed back to Machine A expecting `B->A`. Domain separation rejects the reflection immediately.
  4. **Mid-call hijack @ 7s (Opus 16k):** Caller B starts genuine (**Double approved**) and is spliced over by an unmarked impersonator at 7 s with a 20 ms raised-cosine crossfade. The 4-of-5 dual-GMM detector trips the alarm within 1-2 s.
- **Interactive Controls** (keys and channel are always visible, the rest is under "More settings"): Edit Caller A or Caller B passphrases live (even 1 character rotates all 3 all-pass poles via `HMAC-SHA256`), switch across 10 held-out `LibriSpeech test-clean` speakers or upload/record custom audio, test 8 real voice channels (`clean`, `opus_16k`, `opus_32k`, `opus_12k`, `amr_12k2`, `g722`, `noise_white_20`, `gsm`), toggle the optional **Frame-Quality Gate** (top 65% sharpest glottal frames), and vary Blauert-Laws embedding strength (`0.5x` to `2.0x`).
- **Outputs:** Verdict banner with Double Approved % and PESQ-WB (or time to alarm), score-per-second chart (symmetric-log axis), clean vs. phase-marked A/B listening deck, and a closed "Technical details" section with post-channel received audio, per-second 4-of-5 audit table, and exact Window 0 / Window 5 pole-frequency telemetry.

### Tab 3: Real-time call
- Plays both callers simultaneously in stereo (Caller A left, Caller B right) while stepping through 1-second authentication windows live.
- Plots the dual-GMM LLR timeline and 4-of-5 verification state every second so warmup, **Double approved**, and mid-call hijack alarms appear in real time.

## Verification Tests

Run the automated test suite from `gradio_demo/`:

```bash
.venv/bin/pytest -v test_demo.py
```
