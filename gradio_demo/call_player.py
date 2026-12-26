"""Player of the "Demo call" tab: hear the call as Caller A and watch the check second by second.

The HTML is filled here; the small script that moves it with the sound is `assets/call_player.js`.
"""

from __future__ import annotations

import base64
import html
import io
import json
from typing import Any

import numpy as np
import soundfile as sf

import engine as E

# What happens in each scenario, as Caller A would be told it.
STORIES: dict[str, str] = {
    E.SCENARIO_BOTH_GENUINE: "Caller B is the real person and has the same key as you.",
    E.SCENARIO_WRONG_KEY: "Caller B sounds right, but uses a wrong key.",
    E.SCENARIO_UNMARKED: "Caller B is a perfect voice clone: the same voice, without the hidden pattern.",
    E.SCENARIO_STALE_3: "Caller B's voice carries the pattern of three seconds ago.",
    E.SCENARIO_OTHER_CALL: "Caller B replays the pattern of an earlier call.",
    E.SCENARIO_REFLECTION: "The attacker sends your own marked voice back to you.",
    E.SCENARIO_MID_CALL_HIJACK: "The call starts with the real Caller B. At {hijack} s an attacker with the same voice takes over.",
}
WRONG_KEY_STORY = "The two keys differ, so Caller B's pattern is not the one you expect."


def _wav_base64(fs: int, pcm: np.ndarray) -> str:
    buf = io.BytesIO()
    sf.write(buf, pcm, fs, format="WAV", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode()


def build_player_html(res: dict[str, Any], scenario: str, autoplay: bool) -> str:
    """Return the player for one simulated call (result of `engine.run_mutual_call_demo`)."""
    s = res["summary"]
    fs, pcm = res["audio_b_received"]
    hijack = s["hijack_sec"]
    genuine_but_keys_differ = scenario == E.SCENARIO_BOTH_GENUINE and not s["keys_match"]
    story = WRONG_KEY_STORY if genuine_but_keys_differ else STORIES[scenario].format(hijack=hijack)
    cells = "".join(
        f'<i class="{"" if p is None else "y" if p else "n"}" title="Second {i + 1}"></i>'
        for i, p in enumerate(res["b_passes"])
    )
    n = len(res["b_passes"])
    mark = "" if hijack is None else f'<b class="pa-cut" style="left:{100 * hijack / n:.2f}%"><span>attacker takes over</span></b>'
    data = html.escape(json.dumps({"states": res["b_states"], "hijack": hijack}), quote=True)
    return f"""
<div class="pa-player" data-call="{data}" data-autoplay="{int(autoplay)}">
  <audio preload="auto" src="data:audio/wav;base64,{_wav_base64(fs, pcm)}"></audio>
  <div class="pa-player-top">
    <button type="button" class="pa-play">Play</button>
    <div>
      <div class="pa-now">You are Caller A. Press Play to hear Caller B</div>
      <div class="pa-story">{html.escape(story)}</div>
    </div>
  </div>
  <div class="pa-strip"><div class="pa-cells">{cells}</div>{mark}<em class="pa-head"></em></div>
  <div class="pa-key">One box is one second of Caller B's voice. Blue: the pattern matches your key. Red: it does not. Grey: silence.</div>
</div>"""
