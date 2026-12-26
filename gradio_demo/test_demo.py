"""End-to-end verification tests for the Phase-Auth Interactive Gradio Demo."""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from fastapi import FastAPI
from fastapi.testclient import TestClient
from scipy import signal

import app
import call_player
import engine
import live_call


@pytest.fixture(scope="module")
def default_speakers() -> tuple[str, str]:
    speakers = engine.list_curated_speakers()
    assert len(speakers) >= 8
    return speakers[0], speakers[1]


def test_startup_and_model_loaded() -> None:
    """GMM detector, locked 4-of-5 rule, and curated test speakers load cleanly."""
    state = engine.get_demo_state()
    assert state.rule.m == 4
    assert state.rule.n == 5
    # The rule must come from the newest exported run, which also supplies the model
    run_dir = engine._run_dirs_newest_first()[0]
    raw = json.loads((run_dir / "run_meta.json").read_text())["decision_rules"]["gmm"]
    assert state.rule.threshold == pytest.approx(raw["threshold"], rel=1e-9)
    assert (run_dir / "gmm_multi.pkl").exists()
    assert len(state.speaker_labels) >= 8


def test_mutual_genuine_clean_and_opus16k(default_speakers: tuple[str, str]) -> None:
    """Both Genuine achieves high Double Approval on Clean and Opus 16k."""
    spk_a, spk_b = default_speakers
    for ch in ("clean", "opus_16k"):
        res = engine.run_mutual_call_demo(
            caller_a_choice=spk_a,
            caller_b_choice=spk_b,
            duration_sec=12,
            channel_name=ch,
            scenario=engine.SCENARIO_BOTH_GENUINE,
        )
        s = res["summary"]
        assert s["keys_match"] is True
        assert s["b_verifies_a_pct"] >= 80.0
        assert s["a_verifies_b_pct"] >= 80.0
        assert s["double_approved_pct"] >= 80.0
        assert s["pesq_wb"] is not None and s["pesq_wb"] > 4.0
        assert "DOUBLE APPROVED" in res["verdict_html"].upper()
        assert len(res["audit_rows"]) == 12


def test_mutual_wrong_key_a1(default_speakers: tuple[str, str]) -> None:
    """Wrong Key (A1): Machine B approves A, Machine A rejects B (0% Double Approval)."""
    spk_a, spk_b = default_speakers
    res = engine.run_mutual_call_demo(
        caller_a_choice=spk_a,
        caller_b_choice=spk_b,
        duration_sec=12,
        key_a_hex=engine.DEFAULT_SECRET_KEY,
        key_b_hex="phase-auth-shared-secret-2027",
        channel_name="opus_16k",
        scenario=engine.SCENARIO_WRONG_KEY,
    )
    s = res["summary"]
    assert s["keys_match"] is False
    assert s["b_verifies_a_pct"] >= 80.0
    assert s["a_verifies_b_pct"] == 0.0
    assert s["double_approved_pct"] == 0.0
    assert "UNVERIFIED" in res["verdict_html"].upper()
    assert "MISMATCH" in res["telemetry_md"]


def test_mutual_reflection_a3(default_speakers: tuple[str, str]) -> None:
    """Reflection Attack (A3): Echoing A->B back as B->A is rejected."""
    spk_a, spk_b = default_speakers
    res = engine.run_mutual_call_demo(
        caller_a_choice=spk_a,
        caller_b_choice=spk_b,
        duration_sec=12,
        channel_name="opus_16k",
        scenario=engine.SCENARIO_REFLECTION,
    )
    s = res["summary"]
    assert s["b_verifies_a_pct"] >= 80.0
    assert s["a_verifies_b_pct"] <= 15.0
    assert s["double_approved_pct"] <= 15.0


def test_mutual_mid_call_hijack(default_speakers: tuple[str, str]) -> None:
    """Mid-Call Hijack: approved before hijack at 7s, caught immediately after hijack."""
    spk_a, spk_b = default_speakers
    res = engine.run_mutual_call_demo(
        caller_a_choice=spk_a,
        caller_b_choice=spk_b,
        duration_sec=12,
        channel_name="opus_16k",
        scenario=engine.SCENARIO_MID_CALL_HIJACK,
        hijack_sec=7,
    )
    s = res["summary"]
    assert s["pre_hijack_approved_pct"] >= 80.0
    assert s["post_hijack_rejected_pct"] >= 60.0
    assert s["hijack_delay_s"] is not None
    assert s["hijack_delay_s"] <= 3.0
    assert "UNVERIFIED" in res["verdict_html"].upper()
    assert "AUTH LOST" in res["verdict_html"].upper()

    # Verify optional Frame-Quality Gate runs cleanly and maintains high Double Approval
    res_qg = engine.run_mutual_call_demo(
        caller_a_choice=spk_a,
        caller_b_choice=spk_b,
        duration_sec=12,
        channel_name="opus_16k",
        scenario=engine.SCENARIO_BOTH_GENUINE,
        use_quality_gate=True,
    )
    assert res_qg["summary"]["double_approved_pct"] >= 80.0
    assert "DOUBLE APPROVED" in res_qg["verdict_html"].upper()


def test_custom_48khz_stereo_resampling_in_mutual_call(default_speakers: tuple[str, str]) -> None:
    """Custom 48 kHz stereo audio is resampled cleanly to 16 kHz mono and verified end-to-end."""
    spk_a, spk_b = default_speakers
    wav_16k, _ = engine.load_speaker_or_custom_audio(spk_a, None, duration_sec=10)
    wav_48k = np.repeat(wav_16k, 3)
    stereo_48k = np.column_stack([wav_48k, wav_48k])
    pcm16_48k = np.round(np.clip(stereo_48k, -0.95, 0.95) * 32767.0).astype(np.int16)

    res_gen = engine.run_mutual_call_demo(
        caller_a_choice=spk_a,
        caller_b_choice=spk_b,
        custom_audio_a=(48000, pcm16_48k),
        duration_sec=10,
        channel_name="opus_16k",
        strength=1.0,
        scenario=engine.SCENARIO_BOTH_GENUINE,
    )
    assert res_gen["summary"]["b_verifies_a_pct"] >= 80.0
    assert res_gen["summary"]["double_approved_pct"] >= 80.0
    assert res_gen["audio_a_clean"][0] == 16000
    assert res_gen["audio_a_marked"][0] == 16000

    res_unm = engine.run_mutual_call_demo(
        caller_a_choice=spk_a,
        caller_b_choice=spk_b,
        custom_audio_a=(48000, pcm16_48k),
        duration_sec=10,
        channel_name="clean",
        strength=1.0,
        scenario=engine.SCENARIO_UNMARKED,
    )
    assert res_unm["summary"]["a_verifies_b_pct"] == 0.0
    assert res_unm["summary"]["double_approved_pct"] == 0.0


def test_realtime_streaming_hijack_quality_gate_and_clamping(default_speakers: tuple[str, str]) -> None:
    """Live streaming forwards `use_quality_gate` and clamps hijack_sec consistently (>= 5 s)."""
    spk_a, spk_b = default_speakers
    wav_16k, _ = engine.load_speaker_or_custom_audio(spk_a, None, duration_sec=10)

    # Auto-initialization through step_live_stream_chunk forwards use_quality_gate and clamps hijack_sec >= 5
    session = None
    html = ""
    for sec in range(10):
        chunk = wav_16k[sec * 16000 : (sec + 1) * 16000]
        session, html, _fig, _rows, _summary = engine.step_live_stream_chunk(
            session=session,
            mic_chunk=(16000, chunk),
            caller_b_choice=spk_b,
            remote_dur_sec=10,
            key_a_hex=engine.DEFAULT_SECRET_KEY,
            key_b_hex=engine.DEFAULT_SECRET_KEY,
            channel_name="opus_16k",
            scenario=engine.SCENARIO_MID_CALL_HIJACK,
            hijack_sec=2,  # Below post-warmup floor -> clamped to 5 s
            strength=1.0,
            use_quality_gate=True,
        )
    assert session is not None
    assert session.quality_gate_top_frac == pytest.approx(0.65)
    assert session.hijack_sec == 5
    assert "UNVERIFIED" in html.upper()
    final = engine.finalize_live_stream_session(session)
    assert final["summary"]["hijack_delay_s"] is not None
    assert final["summary"]["hijack_delay_s"] >= 1.0


def test_realtime_streaming_session(default_speakers: tuple[str, str]) -> None:
    """Real-time 1-second incremental streaming verifies second-by-second and finalizes cleanly."""
    spk_a, spk_b = default_speakers
    wav_16k, _ = engine.load_speaker_or_custom_audio(spk_a, None, duration_sec=8)
    session, preview = engine.init_live_stream_session(
        caller_b_choice=spk_b,
        remote_dur_sec=6,
        channel_name="opus_16k",
        scenario=engine.SCENARIO_BOTH_GENUINE,
    )
    assert preview[0] == 16000
    for sec in range(8):
        chunk = wav_16k[sec * 16000 : (sec + 1) * 16000]
        session, html, fig, rows, summary = engine.step_live_stream_chunk(
            session=session,
            mic_chunk=(16000, chunk),
            caller_b_choice=spk_b,
            remote_dur_sec=6,
            key_a_hex=engine.DEFAULT_SECRET_KEY,
            key_b_hex=engine.DEFAULT_SECRET_KEY,
            channel_name="opus_16k",
            scenario=engine.SCENARIO_BOTH_GENUINE,
            hijack_sec=6,
            strength=1.0,
        )
        assert summary["n_win"] == sec + 1
        assert fig is not None
        assert len(rows) == sec + 1
    assert "LIVE: DOUBLE APPROVED" in html.upper()
    final = engine.finalize_live_stream_session(session)
    assert final["summary"]["double_approved_pct"] >= 75.0
    assert final["audio_you_clean"][0] == 16000
    assert final["audio_you_marked"][0] == 16000

    pack = engine.build_realtime_studio_frames(
        caller_a_choice=spk_a,
        caller_b_choice=spk_b,
        remote_dur_sec=12,
        channel_name="opus_16k",
        scenario=engine.SCENARIO_BOTH_GENUINE,
    )
    assert pack["call_dur"] == 12
    sr_stereo, stereo_pcm = pack["stereo_call"]
    assert sr_stereo == 16000
    assert stereo_pcm.ndim == 2 and stereo_pcm.shape[1] == 2
    assert stereo_pcm.shape[0] == 12 * 16000


def test_gradio_app_builds_and_serves_http_200() -> None:
    """Gradio `build_app()` constructs cleanly, boots on 127.0.0.1:7866, serves HTTP 200, and closes."""
    demo = app.build_app()
    port = 7866
    url = f"http://127.0.0.1:{port}/"

    def _launch() -> None:
        demo.launch(
            server_name="127.0.0.1",
            server_port=port,
            inbrowser=False,
            prevent_thread_lock=True,
            quiet=True,
            theme=app.APP_THEME,
            css=app.APP_CSS,
        )

    t = threading.Thread(target=_launch, daemon=True)
    t.start()
    try:
        status_code = None
        body = ""
        deadline = time.time() + 15.0
        while time.time() < deadline:
            try:
                with urllib.request.urlopen(url, timeout=2.0) as resp:
                    status_code = resp.status
                    body = resp.read(4096).decode("utf-8", errors="ignore")
                    break
            except Exception:
                time.sleep(0.25)
        assert status_code == 200, f"Gradio server did not return HTTP 200 on {url}"
        assert "Phase-Auth" in body or "gradio" in body.lower()
    finally:
        demo.close()
        t.join(timeout=5.0)


# ---------------------------------------------------------------------------------------------
# Live call (live_call.py)
# ---------------------------------------------------------------------------------------------


def _live_mic(speaker: str, seconds: int, sr: int = 48000) -> np.ndarray:
    """A recorded speaker as raw microphone blocks at the rate a browser delivers."""
    x, _ = engine.load_speaker_or_custom_audio(speaker, None, seconds)
    return signal.resample_poly(x, sr // 16000, 1).reshape(seconds, sr) * 0.3


def _live(speakers: tuple[str, str], **kw: object) -> live_call.LiveCall:
    key = engine.DEFAULT_SECRET_KEY
    return live_call.LiveCall(48000, "opus_16k", key, key, speakers[1], noise_rms=0.0005, seed=7, **kw)


@pytest.mark.parametrize("attack", ["key", "clone", "replay"])
def test_live_call_approves_then_alarms_then_recovers(default_speakers: tuple[str, str], attack: str) -> None:
    """Both sides verify, the attack is caught within a few seconds, and the real caller is approved again."""
    key = engine.DEFAULT_SECRET_KEY
    mic, call = _live_mic(default_speakers[0], 28), _live(default_speakers)
    rows = [call.step(mic[k]) for k in range(9)]
    assert rows[-1]["double"]
    call.control(key, key[:-1] + "7" if attack == "key" else key, "genuine" if attack == "key" else attack)
    rows = [call.step(mic[k]) for k in range(9, 15)]
    assert not rows[-1]["double"] and rows[-1]["other"]["state"] == "REJECTED"
    assert 1 <= rows[-1]["alarm_s"] <= 5
    assert (rows[-1]["you"]["state"] == "REJECTED") == (attack == "key")
    call.control(key, key, "genuine")
    rows = [call.step(mic[k]) for k in range(15, 24)]
    assert any(r["double"] for r in rows)


def test_live_call_quiet_room_is_not_judged(default_speakers: tuple[str, str]) -> None:
    """Room noise while the visitor listens is silence, not a failed check."""
    mic, call = _live_mic(default_speakers[0], 6), _live(default_speakers)
    noise = np.random.default_rng(1).standard_normal((4, 48000)) * 0.0005
    for k in range(6):
        call.step(mic[k])
    rows = [call.step(n) for n in noise]
    assert not any(r["you"]["active"] for r in rows)
    assert rows[-1]["you"]["state"] == "VERIFIED"


def test_live_call_rejects_bad_blocks(default_speakers: tuple[str, str]) -> None:
    call = _live(default_speakers)
    for bad in (None, np.zeros(10)):
        with pytest.raises(ValueError):
            call.step(bad)


def test_live_microphone_check(default_speakers: tuple[str, str]) -> None:
    rng = np.random.default_rng(2)
    speech = _live_mic(default_speakers[0], 7).ravel()
    raw = np.concatenate([np.zeros(96000), speech]) + rng.standard_normal(9 * 48000) * 0.0005
    good = live_call.check_microphone(raw, 48000, "opus_16k")
    assert good["verdict"] == "good" and good["snr_db"] > 20
    assert live_call.check_microphone(raw * 0 + rng.standard_normal(len(raw)) * 0.0005, 48000, "clean")["verdict"] == "quiet"


def test_live_call_is_saved(default_speakers: tuple[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A call started from the page leaves both voices and the result of every second."""
    monkeypatch.setattr(live_call, "RECORDINGS", tmp_path)
    server = FastAPI()
    live_call.add_live_routes(server)
    web, key = TestClient(server), engine.DEFAULT_SECRET_KEY
    body = {"sr": 48000, "channel": "clean", "key_you": key, "key_other": key, "voice": default_speakers[1], "mic": "test"}
    sid = web.post("/live/start", json=body).json()["sid"]
    for second in _live_mic(default_speakers[0], 2):
        assert web.post(f"/live/block?sid={sid}&sr=48000", content=second.astype("<f4").tobytes()).status_code == 200
    (folder,) = tmp_path.iterdir()
    assert sf.info(folder / "you_microphone.wav").duration == 2.0
    assert sf.info(folder / "other_caller_heard.wav").duration == 2.0
    assert len((folder / "seconds.jsonl").read_text().splitlines()) == 2
    assert key not in (folder / "info.json").read_text()


def test_live_routes_refuse_other_websites() -> None:
    server = FastAPI()
    live_call.add_live_routes(server)
    web = TestClient(server)
    assert web.get("/live").status_code == 200 and "/*OPTIONS*/" not in web.get("/live").text
    assert web.post("/live/start", json={}, headers={"Origin": "http://other.example"}).status_code == 403
    assert web.post("/live/start", json={}).status_code == 400
    assert web.post("/live/block?sid=none&sr=16000").status_code == 404


def test_live_verdict_does_not_jump() -> None:
    """The mean of five seconds decides: weak seconds keep an approval, a run of failures loses it."""
    rule, side, seen = engine.get_demo_state().rule, live_call.Side(), []
    for score in [5, 5, 5, 5, 5] + [-3, 4, -3, 5] + [-10, -10, -10] + [9, 9, 9, 9]:
        side.add(True, float(score))
        seen.append(side.summary(rule)["state"][0])
    assert "".join(seen) == "WWWWV" "VVVV" "RRR" "RRVV"
    for _ in range(live_call.SILENCE_LIMIT_S):
        side.add(False, None)
        state = side.summary(rule)["state"]
    assert state == "UNVERIFIED"


def test_live_microphone_check_ignores_empty_start(default_speakers: tuple[str, str]) -> None:
    """Digital silence of a Bluetooth microphone must not count as the room noise."""
    rng = np.random.default_rng(4)
    raw = np.concatenate([np.zeros(96000), _live_mic(default_speakers[0], 7).ravel()]) + rng.standard_normal(9 * 48000) * 0.002
    raw[:72000] = 0.0
    assert live_call.check_microphone(raw, 48000, "clean")["noise_rms"] > 0.0005


@pytest.mark.parametrize("scenario", engine.SCENARIO_CHOICES)
def test_player_tells_each_scenario(default_speakers: tuple[str, str], scenario: str) -> None:
    """Every scenario has a sentence, one box per second and sound."""
    res = engine.run_mutual_call_demo(*default_speakers, duration_sec=12, scenario=scenario, channel_name="clean")
    page = call_player.build_player_html(res, scenario, autoplay=True)
    assert page.count("<i class=") == 12 and "data:audio/wav;base64," in page and "{hijack}" not in page
    assert (res["b_states"][-1] == "VERIFIED") == (scenario == engine.SCENARIO_BOTH_GENUINE)


def test_live_other_caller_keeps_its_verdict_while_waiting() -> None:
    """The visitor may talk without a pause: the other caller answers before its verdict is cleared."""
    call = live_call.LiveCall(16000, "clean", "a", "a", engine.get_demo_state().speaker_labels[0], seed=1)
    run = longest = 0
    call.visitor_spoke, call.visitor_quiet = True, 0
    for _ in range(60):
        run = 0 if call._other_turn() else run + 1
        call.visitor_spoke = True
        longest = max(longest, run)
    assert 0 < longest < live_call.SILENCE_LIMIT_S
