"""Live call: the visitor speaks into a microphone and a recorded voice answers.

The browser sends one second of microphone audio at a time. For every second `k` the server
marks the visitor's voice, passes it through the channel and lets the other phone check it, then
does the same in the other direction and returns the next second of the other caller's voice.
Keys and attacks can change during the call and apply to the next second of the other caller.

Microphone tests and calls started from the page are saved in `recordings/` on this computer (ignored
by git, never uploaded), so that a weak microphone can be examined afterwards.
"""

from __future__ import annotations

import base64
import enum
import json
import secrets
import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import engine as E
import numpy as np
import soundfile as sf
from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from scipy import signal
from starlette.routing import Route

from phase_auth.carrier import window_filter

ASSETS = Path(__file__).resolve().parent / "assets"
RECORDINGS = Path(__file__).resolve().parent / "recordings"

PRE_S = 0.05            # the resampler may look this far ahead, so windows start this much earlier
MIN_GATE_RMS = 0.0015   # quietest level that can count as speech without a microphone check
GATE_DB = 9.0           # speech must be this far above the measured room noise
MIN_LOUD_FRAMES = 0.25  # share of 20 ms frames above the gate, as `min_voiced_fraction`
# Pause after which a verdict is cleared. The package uses 3 s. People take turns here, so it is longer.
SILENCE_LIMIT_S = 10
# Verdict: the mean score (log-likelihood ratio) of the last five spoken seconds, each cut to +-10.
# It approves above the package's threshold. An approval is lost below -1, so it does not jump.
# The package counts passes instead (4 of 5 above 0.85). The mean was chosen on 2026-12-26 from the
# researcher's own headset recording, checked with wrong keys and unmarked speech.
SCORE_LIMIT = 10.0
MEAN_ON, MEAN_OFF = 0.85, -1.0
DEFAULT_CHANNEL = "g722"                                 # HD voice; Opus 16k removes the pattern from a muffled headset voice
TALK_S = 8              # the other caller talks for this long, then waits for the visitor
WAIT_S = 7              # ... but not longer than this. Must stay below SILENCE_LIMIT_S, or waiting clears the verdict
MAX_CALL_S = 600
MAX_SESSIONS = 4


class OtherMode(enum.Enum):
    """What is speaking on the other side of the line."""

    GENUINE = "genuine"
    CLONE = "clone"      # the same voice without any mark, as a perfect clone would be
    REPLAY = "replay"    # the right key, but the pattern of three seconds ago


@dataclass
class Side:
    """Checks of one direction of the call, one entry per second."""

    active: list[bool] = field(default_factory=list)
    scores: list[float | None] = field(default_factory=list)
    recent: list[float] = field(default_factory=list)    # scores of the last `n` spoken seconds
    state: str = "WARMING_UP"
    silent: int = 0

    def add(self, active: bool, score: float | None) -> None:
        self.active.append(active)
        self.scores.append(score if active else None)

    def summary(self, rule: Any) -> dict[str, Any]:
        """State after the newest second, with the last `n` spoken seconds as passes."""
        score = self.scores[-1]
        if score is not None:
            self.silent = 0
            self.recent = [*self.recent, float(np.clip(score, -SCORE_LIMIT, SCORE_LIMIT))][-rule.n :]
        else:
            self.silent += 1
            if self.silent >= SILENCE_LIMIT_S and self.recent:
                self.recent, self.state = [], "UNVERIFIED"
        if len(self.recent) == rule.n:
            mean = sum(self.recent) / rule.n
            keep = self.state == "VERIFIED" and mean > MEAN_OFF
            self.state = "VERIFIED" if mean > MEAN_ON or keep else "REJECTED"
        elif self.recent:
            self.state = "WARMING_UP"
        return {
            "active": self.active[-1],
            "score": None if score is None else round(score, 2),
            "passed": None if score is None else score > MEAN_ON,
            "state": self.state,
            "votes": [x > MEAN_ON for x in self.recent],
        }


def _loud_share(x: np.ndarray, gate_rms: float, fs: int) -> float:
    """Share of 20 ms frames whose level is above the gate."""
    n = int(0.02 * fs)
    frames = x[: len(x) // n * n].reshape(-1, n)
    return float(np.mean(np.sqrt(np.mean(frames**2, axis=1)) > gate_rms)) if len(frames) else 0.0


class LiveCall:
    """State of one live call."""

    def __init__(
        self,
        sr: int,
        channel: str,
        key_you: str,
        key_other: str,
        other_voice: str,
        noise_rms: float | None = None,
        recorded_you: str | None = None,
        seed: int | None = None,
    ) -> None:
        self.state = E.get_demo_state()
        self.cfg = self.state.cfg
        self.fs = self.cfg.fs
        if not 8000 <= sr <= 192000:
            raise ValueError("unsupported sample rate")
        self.sr = sr
        self.channel = E.resolve_channel(channel)
        self.lock = threading.Lock()
        self.rng, self.rng_other = np.random.default_rng(seed).spawn(2)
        self.start_window = E.BASE_START_WINDOW + int(self.rng.integers(0, 100_000))
        self.key_you = E.derive_secret_key(key_you)
        self.key_other = E.derive_secret_key(key_other)
        self.mode = OtherMode.GENUINE
        self.gate = max(MIN_GATE_RMS, (noise_rms or 0.0) * 10 ** (GATE_DB / 20))
        self.gain = 0.0

        self.raw = np.zeros(int(PRE_S * sr) + sr)          # start-up padding plus one past second
        # Removes hum below 80 Hz. Linear phase on purpose: an ordinary filter smears the glottal pulses in
        # time, and the pattern of a real headset voice was then found half as often (2026-12-26).
        self.hp = signal.firwin(2 * int(PRE_S * self.fs) + 1, 80.0, pass_zero=False, fs=self.fs)
        self.mic_prev = np.zeros(self.fs)

        self.recorded = None if recorded_you is None else E.load_speaker_or_custom_audio(recorded_you, None, 30)[0]
        self.voice = E.load_speaker_or_custom_audio(other_voice, None, 30)[0]
        self.voice_pos = 0
        self.talk_left = TALK_S
        self.wait_left = 0
        self.visitor_spoke = False
        self.visitor_quiet = 0

        delay = 0 if self.channel == "clean" else int(self.rng.integers(0, int(self.cfg.max_delay_s * self.fs) + 1))
        self.delay = delay                                   # constant for the call, like a real line
        self.other_dry = np.zeros(2 * self.fs)               # previous second and this one
        self.other_plan: dict[int, dict[str, Any]] = {}
        self.you, self.other = Side(), Side()
        self.k = 0
        self.events: list[dict[str, Any]] = []
        self.was_double = False
        self.watch: dict[str, Any] | None = None
        self.pool = ThreadPoolExecutor(1)                    # the other caller is prepared in parallel
        self._make_other(0)

    def close(self) -> None:
        """Release the background worker thread used to prepare the other caller's audio."""
        self.pool.shutdown(wait=False)

    # -- marking -------------------------------------------------------------------------------
    def _ctx(self, key: bytes, w: int) -> E.CallContext:
        return E.CallContext(key=key, n_x=E.BASE_N_X, n_y=E.BASE_N_Y, start_window=self.start_window + w)

    def _poles(self, key: bytes, direction: E.Direction, w: int) -> list[int]:
        flt = window_filter(self._ctx(key, 0), direction, self.start_window + w, self.cfg.carrier)
        return sorted(round(f) for f in flt.freqs_hz)

    def _through_channel(self, two_seconds: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """Send a second with one second of lead-in, so the codec has settled, and return the last second."""
        y = E.apply_channel(two_seconds, self.channel, self.fs, rng, max_delay_s=0.0)
        return y[self.fs - self.delay : 2 * self.fs - self.delay]

    def _score(self, rx: np.ndarray, key: bytes, direction: E.Direction, w: int) -> tuple[bool, float | None]:
        f = E.extract_signal_features(rx, self._ctx(key, w), direction, self.cfg.carrier, self.cfg.detector)[0]
        # Both phones run here on one clock, so only this second's pattern is accepted. The package also
        # accepts the seconds before and after, which gives a wrong key three chances.
        mid = len(f.candidates) // 2
        return (True, float(self.state.detector.score_window(f.candidates[mid : mid + 1]))) if f.active else (False, None)

    # -- the other caller ----------------------------------------------------------------------
    def _other_turn(self) -> bool:
        """Decide whether the other caller talks in the next second."""
        if self.talk_left > 0:
            self.talk_left -= 1
            if self.talk_left == 0:
                self.wait_left, self.visitor_spoke = WAIT_S, False
            return True
        self.wait_left -= 1
        if self.wait_left <= 0 or (self.visitor_spoke and self.visitor_quiet >= 2):
            self.talk_left = TALK_S
        return False

    def _make_other(self, w: int) -> None:
        """Prepare second `w` of the other caller's voice."""
        talking = self._other_turn()
        dry = np.zeros(self.fs)
        if talking:
            idx = (self.voice_pos + np.arange(self.fs)) % len(self.voice)
            dry = self.voice[idx].copy()
            self.voice_pos = int((self.voice_pos + self.fs) % len(self.voice))
            ramp = np.linspace(0.0, 1.0, int(0.02 * self.fs))
            if not (w and self.other_plan.get(w - 1, {}).get("talking")):
                dry[: len(ramp)] *= ramp
            if self.talk_left == 0:
                dry[-len(ramp) :] *= ramp[::-1]
        self.other_dry = np.concatenate([self.other_dry[self.fs :], dry])
        match self.mode:
            case OtherMode.GENUINE:
                shift: int | None = 0
            case OtherMode.CLONE:
                shift = None
            case OtherMode.REPLAY:
                shift = -3
        if shift is None:
            marked, poles = self.other_dry, []
        else:
            ctx = self._ctx(self.key_other, w - 1 + shift)
            marked = E.embed_signal(self.other_dry, ctx, E.Direction.B_TO_A, self.cfg.carrier)
            poles = self._poles(self.key_other, E.Direction.B_TO_A, w + shift)
        rx = self._through_channel(marked, self.rng_other)
        self.other_plan[w] = {"talking": talking, "rx": rx, "poles": poles}
        self.other_plan.pop(w - 3, None)

    def other_audio(self, w: int) -> np.ndarray:
        """The received second `w`, which is what the visitor hears."""
        return self.other_plan[w]["rx"]

    # -- controls ------------------------------------------------------------------------------
    def control(self, key_you: str, key_other: str, mode: str) -> None:
        """Apply new keys or a new attack from the next second on."""
        new = (E.derive_secret_key(key_you), E.derive_secret_key(key_other), OtherMode(mode))
        if new == (self.key_you, self.key_other, self.mode):
            return
        # The visitor's running second uses a new key at once; the other caller's is already made.
        at = self.k if new[:2] != (self.key_you, self.key_other) else self.k + 1
        bad_before = self.key_you != self.key_other or self.mode is not OtherMode.GENUINE
        self.key_you, self.key_other, self.mode = new
        if self.key_you != self.key_other:
            text = "Keys differ"
        else:
            text = {
                OtherMode.GENUINE: "Same key again",
                OtherMode.CLONE: "Clone, no mark",
                OtherMode.REPLAY: "3 s old pattern",
            }[self.mode]
        bad = text != "Same key again"
        self.events.append({"k": at, "text": text, "bad": bad})
        if bad and not bad_before and self.was_double:
            self.watch = {"k": at, "alarm": None}
        elif not bad:
            self.watch = None
        self.talk_left, self.wait_left = max(self.talk_left, TALK_S), 0   # keep talking, so there is speech to check

    # -- one second ----------------------------------------------------------------------------
    def _next_mic_second(self, raw: np.ndarray | None) -> tuple[np.ndarray, bool]:
        """Return the next 16 kHz second of the visitor, and whether it holds speech."""
        if self.recorded is not None:
            idx = (self.k * self.fs + np.arange(self.fs)) % len(self.recorded)
            return self.recorded[idx], True
        if raw is None or len(raw) != self.sr:
            raise ValueError("a block must hold exactly one second of audio")
        raw = np.clip(np.nan_to_num(np.asarray(raw, dtype=np.float64)), -1.0, 1.0)
        self.raw = np.concatenate([self.raw, raw])
        pad = int(PRE_S * self.sr)
        # [pad | this second | pad]: the pads only feed the two filters
        piece = self.raw[-(self.sr + 2 * pad) :]
        g = int(np.gcd(self.sr, self.fs))
        x = signal.resample_poly(piece, self.fs // g, self.sr // g)
        x = signal.fftconvolve(x, self.hp, mode="valid")     # exactly one second is left
        self.raw = self.raw[-(self.sr + 2 * pad) :]
        speech = _loud_share(x, self.gate, self.fs) >= MIN_LOUD_FRAMES
        if speech:
            wanted = 0.5 / max(float(np.max(np.abs(x))), 1e-6)
            self.gain = wanted if self.gain == 0.0 else min(self.gain, 1.8 * wanted)
        return x * (self.gain or 1.0), speech

    def step(self, raw: np.ndarray | None) -> dict[str, Any]:
        """Process second `k` in both directions and prepare second `k + 1` of the other caller."""
        k = self.k
        mic, speech = self._next_mic_second(raw)
        marked = E.embed_signal(
            np.concatenate([self.mic_prev, mic]), self._ctx(self.key_you, k - 1), E.Direction.A_TO_B, self.cfg.carrier
        )
        self.mic_prev = mic
        self.visitor_quiet = 0 if speech else self.visitor_quiet + 1
        self.visitor_spoke = self.visitor_spoke or speech
        following = self.pool.submit(self._make_other, k + 1)
        if speech:
            self.you.add(*self._score(self._through_channel(marked, self.rng), self.key_other, E.Direction.A_TO_B, k))
        else:
            self.you.add(False, None)

        plan = self.other_plan[k]
        if plan["talking"]:
            self.other.add(*self._score(plan["rx"], self.key_you, E.Direction.B_TO_A, k))
        else:
            self.other.add(False, None)

        rule = self.state.rule
        you, other = self.you.summary(rule), self.other.summary(rule)
        double = you["state"] == other["state"] == "VERIFIED"
        # A clone or an old pattern is caught only by rejecting the other caller, not by a weak microphone here.
        caught = other["state"] == "REJECTED" or (self.key_you != self.key_other and you["state"] == "REJECTED")
        if self.watch and self.watch["alarm"] is None and k >= self.watch["k"] and caught:
            self.watch["alarm"] = k
        self.was_double = double
        following.result()
        self.k += 1
        return {
            "k": k,
            "you": you | {"sent": self._poles(self.key_you, E.Direction.A_TO_B, k),
                          "expected": self._poles(self.key_other, E.Direction.A_TO_B, k)},
            "other": other | {"talking": plan["talking"], "sent": plan["poles"],
                              "expected": self._poles(self.key_you, E.Direction.B_TO_A, k)},
            "double": double,
            "events": self.events,
            "alarm": self.watch,
            "alarm_s": None if not self.watch or self.watch["alarm"] is None else self.watch["alarm"] - self.watch["k"] + 1,
        }


class Recorder:
    """Writes one call second by second, so that nothing is lost when the page is closed."""

    def __init__(self, call: LiveCall, info: dict[str, Any]) -> None:
        self.dir = _new_folder("call")
        self.rows = self.dir / "seconds.jsonl"
        (self.dir / "info.json").write_text(json.dumps(info | {"noise_gate_rms": call.gate}, indent=1), encoding="utf-8")
        self.you = sf.SoundFile(self.dir / "you_microphone.wav", "w", call.sr, 1, "PCM_24")
        self.other = sf.SoundFile(self.dir / "other_caller_heard.wav", "w", call.fs, 1, "PCM_16")

    def add(self, raw: np.ndarray | None, heard: np.ndarray, row: dict[str, Any]) -> None:
        for wav, x in ((self.you, raw), (self.other, heard)):
            if x is not None:
                wav.write(np.clip(x, -1.0, 1.0))
                wav.flush()
        with self.rows.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")

    def close(self) -> None:
        self.you.close()
        self.other.close()


def _new_folder(kind: str) -> Path:
    path = RECORDINGS / f"{datetime.now():%Y-%m-%d_%H-%M-%S-%f}_{kind}"
    path.mkdir(parents=True)
    return path


def save_check(raw: np.ndarray, sr: int, result: dict[str, Any]) -> None:
    """Keep one microphone test: the sound and its result."""
    folder = _new_folder("test")
    sf.write(folder / "you_microphone.wav", np.clip(raw, -1.0, 1.0), sr, subtype="PCM_24")
    (folder / "result.json").write_text(json.dumps(result, indent=1), encoding="utf-8")


def check_microphone(raw: np.ndarray, sr: int, channel: str) -> dict[str, Any]:
    """Measure the room noise in the short pauses of the speech, and try the whole method on it."""
    if len(raw) < 6 * sr:
        raise ValueError("the test needs at least six seconds of speech")
    st = E.get_demo_state()
    fs = st.cfg.fs
    g = int(np.gcd(sr, fs))
    x = signal.resample_poly(np.nan_to_num(np.asarray(raw, dtype=np.float64)), fs // g, sr // g)
    x = signal.sosfilt(signal.butter(4, 80.0, btype="highpass", fs=fs, output="sos"), x)
    n = int(0.02 * fs)
    levels = np.sqrt(np.mean(x[: len(x) // n * n].reshape(-1, n) ** 2, axis=1))
    levels = levels[levels > 1e-6]                       # a Bluetooth microphone can start with digital silence
    if not len(levels):
        levels = np.zeros(1)
    noise = float(np.percentile(levels, 10))
    snr = 20 * np.log10(max(float(np.percentile(levels, 90)), 1e-7) / max(noise, 1e-7))
    probe = LiveCall(sr, channel, "check", "check", st.speaker_labels[0], noise, seed=0)
    try:
        for i in range(len(raw) // sr):
            probe.k = i
            mic, speech = probe._next_mic_second(raw[i * sr : (i + 1) * sr])
            two = np.concatenate([probe.mic_prev, mic])
            probe.mic_prev = mic
            if speech:
                tx = E.embed_signal(two, probe._ctx(probe.key_you, i - 1), E.Direction.A_TO_B, probe.cfg.carrier)
                hit = probe._score(probe._through_channel(tx, probe.rng), probe.key_you, E.Direction.A_TO_B, i)
                probe.you.add(*hit)
    finally:
        probe.close()
    scores = [s for s in probe.you.scores if s is not None]
    spoken = [s > MEAN_ON for s in scores]
    mean = float(np.mean(np.clip(scores, -SCORE_LIMIT, SCORE_LIMIT))) if scores else 0.0
    if len(spoken) < 4:
        verdict = "quiet"
    elif mean > MEAN_ON + 0.5:
        verdict = "good"
    else:
        verdict = "weak"
    return {"verdict": verdict, "passed": sum(spoken), "spoken": len(spoken), "mean_score": round(mean, 2), "snr_db": round(snr, 1), "noise_rms": noise}


# ---------------------------------------------------------------------------------------------
# HTTP routes, added to the server that Gradio starts
# ---------------------------------------------------------------------------------------------
_SESSIONS: OrderedDict[str, LiveCall] = OrderedDict()
_RECORDERS: dict[str, Recorder] = {}


def _same_site(request: Request) -> None:
    """Refuse requests that another website makes from the visitor's browser."""
    origin = request.headers.get("origin")
    if origin and urlsplit(origin).netloc != request.headers.get("host"):
        raise HTTPException(403, "cross-site request")


async def _floats(request: Request, limit_s: int = 20) -> tuple[np.ndarray, int]:
    sr = int(request.query_params.get("sr", "0"))
    body = await request.body()
    if not 8000 <= sr <= 192000 or len(body) % 4 or len(body) > limit_s * sr * 4:
        raise HTTPException(400, "bad audio block")
    return np.frombuffer(body, dtype="<f4"), sr


def _pcm(x: np.ndarray) -> str:
    return base64.b64encode((np.clip(x, -0.98, 0.98) * 32767).astype("<i2").tobytes()).decode()


def _session(request: Request) -> LiveCall:
    call = _SESSIONS.get(request.query_params.get("sid", ""))
    if call is None:
        raise HTTPException(404, "this call has ended")
    return call


def _page() -> str:
    st = E.get_demo_state()
    options = {
        "voices": [{"id": v, "label": v.split("(")[0].replace("Spk", "Speaker").strip()} for v in st.speaker_labels],
        "channels": [{"label": label, "id": cid} for label, cid in E.CHANNEL_CHOICES],
        "key": E.DEFAULT_SECRET_KEY,
        "need": st.rule.n,
        "channel": DEFAULT_CHANNEL,
    }
    html = (ASSETS / "live_call.html").read_text(encoding="utf-8")
    return html.replace("/*OPTIONS*/null", json.dumps(options).replace("</", "<\\/"))


def add_live_routes(app: FastAPI) -> None:
    """Add the live call page and its three endpoints in front of Gradio's own routes."""

    async def page(request: Request) -> HTMLResponse:
        return HTMLResponse(_page(), headers={"Cache-Control": "no-store"})

    async def font(request: Request) -> FileResponse:
        return FileResponse(ASSETS / "slide_sans.css", media_type="text/css")

    async def guarded(request: Request, work: Any) -> Any:
        try:
            _same_site(request)
            return JSONResponse(await work())
        except HTTPException as exc:
            return JSONResponse({"error": exc.detail}, status_code=exc.status_code)
        except (ValueError, KeyError, TypeError) as exc:
            return JSONResponse({"error": str(exc)}, status_code=400)

    async def check(request: Request) -> Any:
        async def work() -> dict[str, Any]:
            raw, sr = await _floats(request)
            channel = request.query_params.get("channel", DEFAULT_CHANNEL)

            def run() -> dict[str, Any]:
                result = check_microphone(raw, sr, channel)
                save_check(raw, sr, result | {"channel": channel, "microphone": request.query_params.get("mic", "")})
                return result

            return await run_in_threadpool(run)

        return await guarded(request, work)

    async def start(request: Request) -> Any:
        async def work() -> dict[str, Any]:
            o = await request.json()
            call = await run_in_threadpool(
                LiveCall, int(o["sr"]), o["channel"], o["key_you"], o["key_other"], o["voice"],
                o.get("noise_rms"), o.get("recorded_you"),
            )
            sid = secrets.token_urlsafe(16)
            _SESSIONS[sid] = call
            info = {k: o.get(k) for k in ("sr", "channel", "voice", "noise_rms", "recorded_you", "mic")}
            _RECORDERS[sid] = Recorder(call, info)
            while len(_SESSIONS) > MAX_SESSIONS:
                old, old_call = _SESSIONS.popitem(last=False)
                old_call.close()
                old_rec = _RECORDERS.pop(old, None)
                if old_rec is not None:
                    old_rec.close()
            return {"sid": sid, "pcm": _pcm(call.other_audio(0))}

        return await guarded(request, work)

    async def block(request: Request) -> Any:
        async def work() -> dict[str, Any]:
            sid = request.query_params.get("sid", "")
            call = _session(request)
            recorder = _RECORDERS.get(sid)
            raw = None if call.recorded is not None else (await _floats(request, 1))[0]

            def run() -> dict[str, Any]:
                with call.lock:
                    if call.k >= MAX_CALL_S:
                        raise ValueError("the call reached its longest length")
                    heard = call.other_audio(call.k)
                    res = call.step(raw)
                    if recorder is not None:
                        recorder.add(raw, heard, res)
                    return res | {"pcm": _pcm(call.other_audio(call.k))}

            return await run_in_threadpool(run)

        return await guarded(request, work)

    async def control(request: Request) -> Any:
        async def work() -> dict[str, Any]:
            call, o = _session(request), await request.json()

            def run() -> dict[str, Any]:
                with call.lock:
                    call.control(o["key_you"], o["key_other"], o["mode"])
                    return {"events": call.events}

            return await run_in_threadpool(run)

        return await guarded(request, work)

    app.router.routes[:0] = [
        Route("/live", page),
        Route("/live/font.css", font),
        Route("/live/check", check, methods=["POST"]),
        Route("/live/start", start, methods=["POST"]),
        Route("/live/block", block, methods=["POST"]),
        Route("/live/control", control, methods=["POST"]),
    ]
