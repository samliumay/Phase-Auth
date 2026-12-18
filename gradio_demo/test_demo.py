"""End-to-end verification tests for the Phase-Auth Interactive Gradio Demo."""

from __future__ import annotations

import threading
import time
import urllib.request

import numpy as np
import pytest

import app
import engine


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
    assert state.rule.threshold == pytest.approx(0.9487114417777341, rel=1e-4)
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
        assert "DOUBLE APPROVED" in res["verdict_html"]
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
    assert "UNVERIFIED" in res["verdict_html"]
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
    assert "UNVERIFIED" in res["verdict_html"]
    assert "AUTH LOST" in res["verdict_html"]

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
    assert "DOUBLE APPROVED" in res_qg["verdict_html"]


def test_single_stream_and_custom_resampling(default_speakers: tuple[str, str]) -> None:
    """Tab 2 single-stream test works with both curated speakers and 48 kHz custom stereo audio."""
    spk_a, _ = default_speakers
    # Simulate a 48 kHz stereo microphone recording by upsampling curated speech
    wav_16k, _ = engine.load_speaker_or_custom_audio(spk_a, None, duration_sec=6)
    wav_48k = np.repeat(wav_16k, 3)
    stereo_48k = np.column_stack([wav_48k, wav_48k])
    pcm16_48k = np.round(np.clip(stereo_48k, -0.95, 0.95) * 32767.0).astype(np.int16)

    res_gen = engine.run_single_stream_demo(
        speaker_choice=spk_a,
        custom_audio=(48000, pcm16_48k),
        duration_sec=6,
        channel_name="opus_16k",
        strength=1.0,
        mode=engine.SINGLE_MODE_GENUINE,
    )
    assert res_gen["summary"]["verified_pct"] >= 50.0
    assert res_gen["audio_clean"][0] == 16000
    assert res_gen["audio_marked"][0] == 16000

    res_unm = engine.run_single_stream_demo(
        speaker_choice=spk_a,
        custom_audio=None,
        duration_sec=6,
        channel_name="clean",
        strength=1.0,
        mode=engine.SINGLE_MODE_UNMARKED,
    )
    assert res_unm["summary"]["verified_pct"] == 0.0


def test_live_call_with_you(default_speakers: tuple[str, str]) -> None:
    """Tab 2: a 48 kHz mic recording longer than the remote caller is verified both ways; hang-up logic holds."""
    spk_a, spk_b = default_speakers
    wav_16k, _ = engine.load_speaker_or_custom_audio(spk_a, None, duration_sec=12)
    pcm16_48k = np.round(np.clip(np.repeat(wav_16k, 3), -0.95, 0.95) * 32767.0).astype(np.int16)
    mic = (48000, pcm16_48k)

    res = engine.run_live_call_with_you(mic, spk_b, remote_dur_sec=8, scenario=engine.SCENARIO_BOTH_GENUINE)
    s = res["summary"]
    assert s["call_dur"] == 12 and s["remote_ended_early"] is True
    assert s["double_approved_pct"] >= 75.0
    assert "DOUBLE APPROVED" in res["verdict_html"]
    assert res["audio_you_marked"][0] == 16000

    res_wk = engine.run_live_call_with_you(mic, spk_b, remote_dur_sec=8, scenario=engine.SCENARIO_WRONG_KEY)
    assert res_wk["summary"]["b_verifies_you_pct"] >= 75.0
    assert res_wk["summary"]["you_verify_b_pct"] == 0.0

    res_hj = engine.run_live_call_with_you(
        mic, spk_b, remote_dur_sec=10, scenario=engine.SCENARIO_MID_CALL_HIJACK, hijack_sec=6
    )
    assert "UNVERIFIED" in res_hj["verdict_html"]
    assert "AUTH LOST" in res_hj["verdict_html"]

    assert engine.run_live_call_with_you(None, spk_b)["summary"]["waiting"] is True
    short = (16000, np.zeros(8000, dtype=np.int16))
    assert engine.run_live_call_with_you(short, spk_b)["summary"]["too_short"] is True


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
    assert "LIVE: DOUBLE APPROVED" in html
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
