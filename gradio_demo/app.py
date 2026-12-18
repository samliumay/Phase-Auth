"""Interactive Gradio web demo for Phase-Auth (CS 568 Speech Processing Term Project).

Run directly:
    python app.py
Or headless for testing:
    python app.py --host 127.0.0.1 --port 7866 --no-browser
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import gradio as gr

from engine import (
    AUDIT_HEADERS,
    CHANNEL_CHOICES,
    DEFAULT_SECRET_KEY,
    SCENARIO_BOTH_GENUINE,
    SCENARIO_CHOICES,
    SCENARIO_MID_CALL_HIJACK,
    SCENARIO_REFLECTION,
    SCENARIO_WRONG_KEY,
    SCENARIO_UNMARKED,
    build_realtime_studio_frames,
    finalize_live_stream_session,
    get_demo_state,
    list_curated_speakers,
    run_mutual_call_demo,
    step_live_stream_chunk,
)

APP_TITLE = "Phase-Auth: Live Voice-Call Authentication"

APP_THEME = gr.themes.Soft(
    primary_hue="blue",
    secondary_hue="slate",
    neutral_hue="slate",
)

APP_CSS = """
/* ===== Calm, Minimalist Container ===== */
.gradio-container {
    max-width: 1200px !important;
    margin: 0 auto !important;
    padding: 16px 22px 36px 22px !important;
}

/* ===== Header ===== */
.phase-auth-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 14px;
    background: #0F172A;
    border: 1px solid #1E293B;
    border-left: 5px solid #3B82F6;
    color: #F8FAFC !important;
    border-radius: 12px;
    padding: 16px 22px;
    margin-bottom: 14px;
}
.phase-auth-header h1 {
    margin: 0;
    font-size: 21px;
    font-weight: 750;
    color: #FFFFFF !important;
    letter-spacing: -0.01em;
    line-height: 1.25;
}
.phase-auth-header p {
    margin: 4px 0 0 0;
    font-size: 13.5px;
    color: #94A3B8 !important;
    line-height: 1.4;
}
.pa-chips { display: flex; gap: 8px; flex-wrap: wrap; }
.pa-chip {
    font-size: 12px;
    font-weight: 600;
    color: #E2E8F0 !important;
    background: #1E293B;
    border: 1px solid #334155;
    border-radius: 999px;
    padding: 4px 11px;
    white-space: nowrap;
}

/* ===== Tabs ===== */
.tab-nav button, button[role="tab"] {
    font-weight: 650 !important;
    font-size: 14.5px !important;
}

/* ===== Live Call tab ===== */
.live-steps {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 10px;
    margin: 4px 0 10px 0;
}
.live-step {
    display: flex;
    gap: 10px;
    align-items: flex-start;
    border: 1px solid var(--border-color-primary);
    background: var(--block-background-fill);
    border-radius: 10px;
    padding: 10px 12px;
    font-size: 13px;
    line-height: 1.4;
}
.live-step-n {
    flex: 0 0 26px;
    height: 26px;
    border-radius: 50%;
    background: #2563EB;
    color: #FFFFFF;
    font-weight: 700;
    display: flex;
    align-items: center;
    justify-content: center;
}
@media (max-width: 760px) { .live-steps { grid-template-columns: 1fr; } }
.you-card { border-left: 4px solid #2563EB !important; }
.start-call-btn button, button.start-call-btn,
.end-call-btn button, button.end-call-btn {
    min-height: 42px !important;
    font-weight: 700 !important;
    border-radius: 10px !important;
}
.start-call-btn, .start-call-btn button {
    border-color: #16A34A !important;
    color: #15803D !important;
}
.dark .start-call-btn, .dark .start-call-btn button { color: #86EFAC !important; }
.live-dot {
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 50%;
    background: #DC2626;
    margin-right: 9px;
    vertical-align: middle;
    animation: pa-blink 1.2s step-start infinite;
}
@keyframes pa-blink { 50% { opacity: 0.25; } }
.pa-verdict.pa-idle {
    background: var(--block-background-fill);
    border: 2px dashed var(--border-color-primary);
}
.pa-verdict.pa-live {
    background: #EFF6FF;
    border: 2px solid #2563EB;
}
.pa-verdict.pa-live .pa-verdict-title { color: #1E3A8A !important; }
.pa-verdict.pa-live .pa-verdict-sub { color: #1E40AF !important; }
.dark .pa-verdict.pa-live { background: #0B1B36; border-color: #3B82F6; }
.dark .pa-verdict.pa-live .pa-verdict-title { color: #BFDBFE !important; }
.dark .pa-verdict.pa-live .pa-verdict-sub { color: #DBEAFE !important; }

/* ===== Quick Demo Preset Row ===== */
.preset-row {
    gap: 10px !important;
    margin-bottom: 10px !important;
}
.preset-row button, button.preset-genuine, button.preset-wrong-key,
button.preset-reflection, button.preset-hijack {
    font-weight: 650 !important;
    border-radius: 10px !important;
    min-height: 46px !important;
    justify-content: flex-start !important;
    text-align: left !important;
    padding-left: 16px !important;
    transition: transform 0.12s ease, border-color 0.12s ease;
}
.preset-row button:hover { transform: translateY(-1px); }
.preset-genuine, .preset-genuine button { border-left: 5px solid #16A34A !important; }
.preset-wrong-key, .preset-wrong-key button { border-left: 5px solid #DC2626 !important; }
.preset-reflection, .preset-reflection button { border-left: 5px solid #E11D48 !important; }
.preset-hijack, .preset-hijack button { border-left: 5px solid #D97706 !important; }
.pa-section-label {
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--body-text-color-subdued);
    margin: 6px 2px 6px 2px;
}

/* ===== Compact 1-Row Core Controls ===== */
.core-controls-row {
    align-items: stretch !important;
    gap: 12px !important;
    margin-bottom: 10px !important;
    border: 1px solid var(--border-color-primary);
    border-radius: 12px;
    background: var(--block-background-fill);
    padding: 10px 12px !important;
}
.core-controls-row > .form, .core-controls-row .block { border: none !important; box-shadow: none !important; }
.run-call-btn, .run-call-btn button { align-self: flex-end !important; }
.secret-key-input input,
.secret-key-input textarea {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace !important;
    font-size: 13.5px !important;
    font-weight: 600 !important;
}
.run-call-btn button {
    min-height: 44px !important;
    font-size: 15px !important;
    font-weight: 700 !important;
    border-radius: 10px !important;
}

/* ===== Theme-Adaptive Cards (Light + Dark Safe) ===== */
.panel-box {
    border: 1px solid var(--border-color-primary) !important;
    border-radius: 12px !important;
    padding: 14px 16px !important;
    background: var(--block-background-fill) !important;
}
.panel-box h3 {
    margin: 0 0 8px 0 !important;
    font-size: 15px !important;
    font-weight: 700 !important;
}
.plot-card {
    border: 1px solid var(--border-color-primary) !important;
    border-radius: 14px !important;
    overflow: hidden;
    background: var(--block-background-fill) !important;
    padding: 8px !important;
    margin: 8px 0 !important;
}

/* ===== Minimalist Verdict Banner (Light & Dark >= 7:1 Contrast) ===== */
.pa-verdict {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 16px;
    border-radius: 14px;
    padding: 16px 22px;
    margin: 8px 0 6px 0;
    font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}
.pa-verdict-main {
    display: flex;
    flex-direction: column;
    gap: 4px;
    flex: 1 1 320px;
}
.pa-verdict-title {
    font-size: 22px;
    font-weight: 800;
    letter-spacing: -0.015em;
    line-height: 1.2;
}
.pa-verdict-sub {
    font-size: 14px;
    font-weight: 500;
    line-height: 1.4;
}
.pa-verdict-stats {
    display: flex;
    gap: 12px;
    flex-wrap: wrap;
}
.pa-stat-box {
    min-width: 132px;
    background: rgba(255, 255, 255, 0.80);
    border: 1px solid rgba(15, 23, 42, 0.12);
    border-radius: 10px;
    padding: 9px 14px;
    text-align: left;
}
.pa-stat-label {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #334155 !important;
}
.pa-stat-value {
    font-size: 20px;
    font-weight: 800;
    margin-top: 2px;
    line-height: 1.2;
}

/* Light Mode Verdict Tones */
.pa-verdict.pa-green {
    background: #ECFDF5;
    border: 2px solid #16A34A;
}
.pa-verdict.pa-green .pa-verdict-title,
.pa-verdict.pa-green .pa-stat-value {
    color: #065F46 !important;
}
.pa-verdict.pa-green .pa-verdict-sub {
    color: #064E3B !important;
}

.pa-verdict.pa-red {
    background: #FEF2F2;
    border: 2px solid #DC2626;
}
.pa-verdict.pa-red .pa-verdict-title,
.pa-verdict.pa-red .pa-stat-value {
    color: #991B1B !important;
}
.pa-verdict.pa-red .pa-verdict-sub {
    color: #7F1D1D !important;
}

.pa-verdict.pa-amber {
    background: #FFFBEB;
    border: 2px solid #D97706;
}
.pa-verdict.pa-amber .pa-verdict-title,
.pa-verdict.pa-amber .pa-stat-value {
    color: #92400E !important;
}
.pa-verdict.pa-amber .pa-verdict-sub {
    color: #78350F !important;
}

/* Dark Mode Verdict Overrides */
.dark .pa-stat-box {
    background: rgba(15, 23, 42, 0.62);
    border: 1px solid rgba(255, 255, 255, 0.14);
}
.dark .pa-stat-label {
    color: #CBD5E1 !important;
}

.dark .pa-verdict.pa-green {
    background: #0D261A;
    border-color: #22C55E;
}
.dark .pa-verdict.pa-green .pa-verdict-title,
.dark .pa-verdict.pa-green .pa-stat-value {
    color: #BBF7D0 !important;
}
.dark .pa-verdict.pa-green .pa-verdict-sub {
    color: #DCFCE7 !important;
}

.dark .pa-verdict.pa-red {
    background: #2B1116;
    border-color: #EF4444;
}
.dark .pa-verdict.pa-red .pa-verdict-title,
.dark .pa-verdict.pa-red .pa-stat-value {
    color: #FECACA !important;
}
.dark .pa-verdict.pa-red .pa-verdict-sub {
    color: #FEE2E2 !important;
}

.dark .pa-verdict.pa-amber {
    background: #2B1F0B;
    border-color: #F59E0B;
}
.dark .pa-verdict.pa-amber .pa-verdict-title,
.dark .pa-verdict.pa-amber .pa-stat-value {
    color: #FDE68A !important;
}
.dark .pa-verdict.pa-amber .pa-verdict-sub {
    color: #FEF3C7 !important;
}

/* ===== Telemetry Table Inside Accordion ===== */
.telemetry-card table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12.5px;
    margin-top: 8px;
}
.telemetry-card th,
.telemetry-card td {
    border: 1px solid var(--border-color-primary);
    padding: 6px 8px;
    text-align: left;
}
.telemetry-card th {
    background: var(--background-fill-secondary);
    font-weight: 700;
}
.telemetry-card code {
    font-size: 11.5px;
}
"""


def _channel_labels() -> list[str]:
    return [label for label, _cid in CHANNEL_CHOICES]


def _default_channel_label() -> str:
    return CHANNEL_CHOICES[0][0]


def _on_run_mutual(
    caller_a_choice: str,
    custom_audio_a: tuple[int, Any] | str | None,
    key_a_hex: str,
    caller_b_choice: str,
    custom_audio_b: tuple[int, Any] | str | None,
    key_b_hex: str,
    channel_label: str,
    scenario: str,
    duration_sec: int,
    hijack_sec: int,
    strength: float,
    use_quality_gate: bool,
) -> tuple[Any, ...]:
    """Gradio callback executing the mutual two-party call simulation."""
    res = run_mutual_call_demo(
        caller_a_choice=caller_a_choice,
        caller_b_choice=caller_b_choice,
        custom_audio_a=custom_audio_a,
        custom_audio_b=custom_audio_b,
        duration_sec=int(duration_sec),
        key_a_hex=key_a_hex,
        key_b_hex=key_b_hex,
        channel_name=channel_label,
        scenario=scenario,
        hijack_sec=int(hijack_sec),
        strength=float(strength),
        use_quality_gate=bool(use_quality_gate),
    )
    return (
        res["verdict_html"],
        res["figure"],
        res["audio_a_clean"],
        res["audio_a_marked"],
        res["audio_b_received"],
        res["audit_rows"],
        res["telemetry_md"],
    )


LIVE_SCENARIO_CHOICES: tuple[str, ...] = (
    SCENARIO_BOTH_GENUINE,
    SCENARIO_WRONG_KEY,
    SCENARIO_UNMARKED,
    SCENARIO_REFLECTION,
    SCENARIO_MID_CALL_HIJACK,
)

_LIVE_IDLE_HTML = """
<div class="pa-verdict pa-idle">
  <div class="pa-verdict-main">
    <div class="pa-verdict-title">Ready to start live call</div>
    <div class="pa-verdict-sub">Choose Caller A, Caller B, scenario, and channel above, then press <b>Start Live Call</b> to hear both speakers and watch authentication update every second.</div>
  </div>
</div>
"""

_LIVE_ACTIVE_HTML = """
<div class="pa-verdict pa-live">
  <div class="pa-verdict-main">
    <div class="pa-verdict-title"><span class="live-dot"></span>Live call in progress...</div>
    <div class="pa-verdict-sub">Both speakers are talking over the channel. Watch the Dual-GMM verification scores and 4-of-5 decision update live every second below.</div>
  </div>
</div>
"""


def _on_live_start(
    caller_a_choice: str,
    caller_b_choice: str,
    call_dur_sec: int,
    key_a_hex: str,
    key_b_hex: str,
    channel_label: str,
    scenario: str,
    hijack_sec: int,
    strength: float,
    use_quality_gate: bool,
):
    """Run a real-time two-party call (Caller A <-> Caller B), playing stereo audio while plotting every second."""
    pack = build_realtime_studio_frames(
        caller_a_choice=caller_a_choice,
        caller_b_choice=caller_b_choice,
        remote_dur_sec=int(call_dur_sec),
        key_a_hex=key_a_hex,
        key_b_hex=key_b_hex,
        channel_name=channel_label,
        scenario=scenario,
        hijack_sec=int(hijack_sec),
        strength=float(strength),
        use_quality_gate=bool(use_quality_gate),
    )
    session = pack["session"]
    xa_clip = pack["xa_clip"]
    stereo_call = pack["stereo_call"]
    call_dur = pack["call_dur"]
    fs = get_demo_state().cfg.fs

    # Immediately begin stereo playback (Caller A left, Caller B right)
    yield (
        session,
        stereo_call,
        _LIVE_ACTIVE_HTML,
        None,
        None,
        None,
        None,
        [],
        "",
    )

    for sec in range(call_dur):
        t_tick = time.perf_counter()
        chunk = xa_clip[sec * fs : (sec + 1) * fs]
        session, v_html, fig, rows, _ = step_live_stream_chunk(
            session=session,
            mic_chunk=(fs, chunk),
            caller_b_choice=caller_b_choice,
            remote_dur_sec=int(call_dur_sec),
            key_a_hex=key_a_hex,
            key_b_hex=key_b_hex,
            channel_name=channel_label,
            scenario=scenario,
            hijack_sec=int(hijack_sec),
            strength=float(strength),
        )
        yield (
            session,
            gr.update(),
            v_html,
            fig,
            gr.update(),
            gr.update(),
            gr.update(),
            rows,
            gr.update(),
        )
        elapsed = time.perf_counter() - t_tick
        if sec + 1 < call_dur and elapsed < 0.88:
            time.sleep(0.88 - elapsed)

    final_res = finalize_live_stream_session(session)
    yield (
        session,
        gr.update(),
        final_res["verdict_html"],
        final_res["figure"],
        final_res["audio_you_clean"],
        final_res["audio_you_marked"],
        final_res["audio_b_received"],
        final_res["audit_rows"],
        final_res["telemetry_md"],
    )


def _on_live_end(session: Any) -> tuple[Any, ...]:
    """Stop the live call early and show results gathered so far."""
    res = finalize_live_stream_session(session)
    return (
        session,
        res["verdict_html"],
        res["figure"],
        res["audio_you_clean"],
        res["audio_you_marked"],
        res["audio_b_received"],
        res["audit_rows"],
        res["telemetry_md"],
    )


def _toggle_hijack_slider(scenario: str) -> Any:
    """Enable the hijack time slider when Mid-Call Hijack is selected."""
    return gr.update(interactive=(scenario == SCENARIO_MID_CALL_HIJACK))


def build_app() -> gr.Blocks:
    """Construct and return the complete Phase-Auth Gradio `Blocks` application."""
    get_demo_state()
    speakers = list_curated_speakers()
    default_a = speakers[0]
    default_b = speakers[1] if len(speakers) > 1 else speakers[0]
    channel_labels = _channel_labels()
    default_channel = _default_channel_label()

    with gr.Blocks(title=APP_TITLE) as demo:
        gr.HTML(
            """
            <div class="phase-auth-header">
                <div>
                    <h1>Phase-Auth: Live Voice-Call Authentication</h1>
                    <p>Both callers carry an inaudible, keyed phase pattern. Each side checks the other every second.</p>
                </div>
                <div class="pa-chips">
                    <span class="pa-chip">CS 568</span>
                    <span class="pa-chip">All-pass phase mark</span>
                    <span class="pa-chip">Dual-GMM &middot; 4-of-5 rule</span>
                </div>
            </div>
            """
        )

        with gr.Tabs():
            # ==================================================================
            # TAB 1: Live Call Demo (Clean, Calm Primary View)
            # ==================================================================
            with gr.Tab("Live Call Demo"):
                gr.HTML('<div class="pa-section-label">One-click scenarios</div>')
                with gr.Row(elem_classes=["preset-row"]):
                    btn_preset_genuine = gr.Button(
                        "Genuine call",
                        variant="secondary",
                        elem_classes=["preset-genuine"],
                    )
                    btn_preset_wrong_key = gr.Button(
                        "Wrong key (impersonator)",
                        variant="secondary",
                        elem_classes=["preset-wrong-key"],
                    )
                    btn_preset_reflection = gr.Button(
                        "Reflection attack",
                        variant="secondary",
                        elem_classes=["preset-reflection"],
                    )
                    btn_preset_hijack = gr.Button(
                        "Mid-call hijack",
                        variant="secondary",
                        elem_classes=["preset-hijack"],
                    )

                # Compact 1-Row Core Controls (ONLY 4 things visible)
                with gr.Row(elem_classes=["core-controls-row"]):
                    key_a_tb = gr.Textbox(
                        value=DEFAULT_SECRET_KEY,
                        label="Caller A Key",
                        scale=2,
                        elem_classes=["secret-key-input"],
                    )
                    key_b_tb = gr.Textbox(
                        value=DEFAULT_SECRET_KEY,
                        label="Caller B Key (edit 1 char live)",
                        scale=2,
                        elem_classes=["secret-key-input"],
                    )
                    channel_dd = gr.Dropdown(
                        choices=channel_labels,
                        value=default_channel,
                        label="Channel",
                        scale=2,
                    )
                    run_mutual_btn = gr.Button(
                        "Run Call",
                        variant="primary",
                        scale=1,
                        elem_classes=["run-call-btn"],
                    )

                # All Secondary Call Settings Tucked Cleanly Inside ONE Accordion
                with gr.Accordion(
                    "Call Settings & Custom Voice (Speakers, Scenario, Duration, Hijack Time, Strength)",
                    open=False,
                ):
                    with gr.Row():
                        caller_a_dd = gr.Dropdown(
                            choices=speakers,
                            value=default_a,
                            label="Caller A Speaker",
                        )
                        caller_b_dd = gr.Dropdown(
                            choices=speakers,
                            value=default_b,
                            label="Caller B Speaker",
                        )
                        scenario_dd = gr.Dropdown(
                            choices=list(SCENARIO_CHOICES),
                            value=SCENARIO_BOTH_GENUINE,
                            label="Scenario",
                        )
                    with gr.Row():
                        duration_sl = gr.Slider(
                            minimum=8,
                            maximum=20,
                            step=1,
                            value=12,
                            label="Duration (s)",
                        )
                        hijack_sl = gr.Slider(
                            minimum=5,
                            maximum=15,
                            step=1,
                            value=7,
                            label="Hijack Time (s)",
                            interactive=False,
                        )
                        strength_sl = gr.Slider(
                            minimum=0.5,
                            maximum=2.0,
                            step=0.5,
                            value=1.0,
                            label="Strength (x Blauert-Laws)",
                        )
                        qgate_cb = gr.Checkbox(
                            value=False,
                            label="Frame-Quality Gate (Top 65% Sharpest Glottal Frames)",
                            info="Optional receiver gate: keeps sharpest residual pulses to boost LLR margin under codecs/noise.",
                        )
                    with gr.Row():
                        custom_a_audio = gr.Audio(
                            sources=["upload", "microphone"],
                            type="numpy",
                            label="Custom Caller A Audio (optional)",
                        )
                        custom_b_audio = gr.Audio(
                            sources=["upload", "microphone"],
                            type="numpy",
                            label="Custom Caller B Audio (optional)",
                        )

                # Clean Hero Results Stage
                verdict_html = gr.HTML(label="Verification Verdict")

                with gr.Column(elem_classes=["plot-card"]):
                    timeline_plot = gr.Plot(
                        label="Dual-GMM Mutual Verification Timeline",
                        show_label=False,
                    )

                # Simple 2-Column A/B Listening Deck
                with gr.Row(equal_height=True):
                    with gr.Column(scale=1, elem_classes=["panel-box"]):
                        gr.Markdown("### Original speech")
                        out_a_clean = gr.Audio(
                            label="Original Speech",
                            show_label=False,
                            type="numpy",
                            interactive=False,
                        )
                    with gr.Column(scale=1, elem_classes=["panel-box"]):
                        gr.Markdown("### Phase-marked speech (sounds the same)")
                        out_a_marked = gr.Audio(
                            label="Phase-Marked Speech",
                            show_label=False,
                            type="numpy",
                            interactive=False,
                        )

                # Deep Technical Telemetry Tucked Inside Collapsed Accordion
                with gr.Accordion(
                    "Technical Details (Post-Channel Audio, Per-Second 4-of-5 Table & HMAC Pole Telemetry)",
                    open=False,
                ):
                    with gr.Column(elem_classes=["panel-box"]):
                        gr.Markdown("### Caller B Received Audio (Post-Channel / Attack)")
                        out_b_rx = gr.Audio(
                            label="Caller B Received Audio",
                            show_label=False,
                            type="numpy",
                            interactive=False,
                        )
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=3, elem_classes=["panel-box"]):
                            gr.Markdown("### Per-Second 4-of-5 Audit Table")
                            audit_table = gr.Dataframe(
                                headers=AUDIT_HEADERS,
                                datatype=["str"] * len(AUDIT_HEADERS),
                                interactive=False,
                                wrap=True,
                            )
                        with gr.Column(scale=2, elem_classes=["panel-box", "telemetry-card"]):
                            telemetry_md = gr.Markdown(label="HMAC-SHA256 All-Pass Pole Telemetry")

                mutual_inputs = [
                    caller_a_dd,
                    custom_a_audio,
                    key_a_tb,
                    caller_b_dd,
                    custom_b_audio,
                    key_b_tb,
                    channel_dd,
                    scenario_dd,
                    duration_sl,
                    hijack_sl,
                    strength_sl,
                    qgate_cb,
                ]
                mutual_outputs = [
                    verdict_html,
                    timeline_plot,
                    out_a_clean,
                    out_a_marked,
                    out_b_rx,
                    audit_table,
                    telemetry_md,
                ]

                scenario_dd.change(
                    fn=_toggle_hijack_slider,
                    inputs=[scenario_dd],
                    outputs=[hijack_sl],
                )
                run_mutual_btn.click(
                    fn=_on_run_mutual,
                    inputs=mutual_inputs,
                    outputs=mutual_outputs,
                )
                key_a_tb.submit(
                    fn=_on_run_mutual,
                    inputs=mutual_inputs,
                    outputs=mutual_outputs,
                )
                key_b_tb.submit(
                    fn=_on_run_mutual,
                    inputs=mutual_inputs,
                    outputs=mutual_outputs,
                )

                # Helper to apply a preset and immediately run the simulation
                def _apply_preset(
                    sc: str, ch: str, kb: str, dur: int, hj: int
                ) -> tuple[Any, ...]:
                    return (
                        DEFAULT_SECRET_KEY,
                        kb,
                        ch,
                        sc,
                        dur,
                        gr.update(value=hj, interactive=(sc == SCENARIO_MID_CALL_HIJACK)),
                        1.0,
                    )

                preset_targets = [
                    key_a_tb,
                    key_b_tb,
                    channel_dd,
                    scenario_dd,
                    duration_sl,
                    hijack_sl,
                    strength_sl,
                ]

                btn_preset_genuine.click(
                    fn=lambda: _apply_preset(
                        SCENARIO_BOTH_GENUINE, default_channel, DEFAULT_SECRET_KEY, 12, 7
                    ),
                    outputs=preset_targets,
                ).then(fn=_on_run_mutual, inputs=mutual_inputs, outputs=mutual_outputs)

                btn_preset_wrong_key.click(
                    fn=lambda: _apply_preset(
                        SCENARIO_WRONG_KEY, default_channel, "phase-auth-shared-secret-2027", 12, 7
                    ),
                    outputs=preset_targets,
                ).then(fn=_on_run_mutual, inputs=mutual_inputs, outputs=mutual_outputs)

                btn_preset_reflection.click(
                    fn=lambda: _apply_preset(
                        SCENARIO_REFLECTION, default_channel, DEFAULT_SECRET_KEY, 12, 7
                    ),
                    outputs=preset_targets,
                ).then(fn=_on_run_mutual, inputs=mutual_inputs, outputs=mutual_outputs)

                btn_preset_hijack.click(
                    fn=lambda: _apply_preset(
                        SCENARIO_MID_CALL_HIJACK, default_channel, DEFAULT_SECRET_KEY, 12, 7
                    ),
                    outputs=preset_targets,
                ).then(fn=_on_run_mutual, inputs=mutual_inputs, outputs=mutual_outputs)

                # Auto-run the default Genuine Opus 16k call on initial page load
                demo.load(
                    fn=_on_run_mutual,
                    inputs=mutual_inputs,
                    outputs=mutual_outputs,
                )

            # ==================================================================
            # TAB 2: Real-Time Two-Party Call Simulator (Caller A <-> Caller B)
            # ==================================================================
            with gr.Tab("Live Call (Real-Time)"):
                live_session_state = gr.State(value=None)
                gr.HTML(
                    """
                    <div class="live-steps">
                        <div class="live-step"><span class="live-step-n">1</span>
                            <div><b>Pick Callers &amp; Scenario</b><br>Choose Caller A, Caller B, channel, and Genuine or Attack mode.</div></div>
                        <div class="live-step"><span class="live-step-n">2</span>
                            <div><b>Press Start Live Call</b><br>Both sides speak in stereo (A left, B right) as scores plot live every second.</div></div>
                        <div class="live-step"><span class="live-step-n">3</span>
                            <div><b>Watch 4-of-5 Decision</b><br>See warmup, Double Approval, or instant hijack alarm happen in real time.</div></div>
                    </div>
                    """
                )

                with gr.Row(elem_classes=["core-controls-row"]):
                    live_a_dd = gr.Dropdown(
                        choices=speakers,
                        value=default_a,
                        label="Caller A (Left)",
                        scale=2,
                    )
                    live_b_dd = gr.Dropdown(
                        choices=speakers,
                        value=default_b,
                        label="Caller B (Right)",
                        scale=2,
                    )
                    live_scenario_dd = gr.Dropdown(
                        choices=list(LIVE_SCENARIO_CHOICES),
                        value=SCENARIO_BOTH_GENUINE,
                        label="Call Scenario",
                        scale=3,
                    )
                    live_channel_dd = gr.Dropdown(
                        choices=channel_labels,
                        value=default_channel,
                        label="Channel",
                        scale=2,
                    )

                with gr.Row(equal_height=True):
                    with gr.Column(scale=2, elem_classes=["panel-box", "call-card"]):
                        gr.Markdown("### Live Two-Party Call Audio (Caller A Left &harr; Caller B Right)")
                        live_call_audio = gr.Audio(
                            label="Live Two-Party Call Audio",
                            show_label=False,
                            type="numpy",
                            interactive=False,
                            autoplay=True,
                        )
                    with gr.Column(scale=1, elem_classes=["panel-box", "call-card"]):
                        gr.Markdown("### Call Controls")
                        live_start_btn = gr.Button(
                            "Start Live Call", variant="primary", elem_classes=["start-call-btn"]
                        )
                        live_end_btn = gr.Button(
                            "Stop Call", variant="stop", elem_classes=["end-call-btn"]
                        )

                with gr.Accordion("Advanced (Keys, Call Duration, Hijack Time, Strength)", open=False):
                    with gr.Row():
                        live_key_a_tb = gr.Textbox(
                            value=DEFAULT_SECRET_KEY, label="Caller A Key", elem_classes=["secret-key-input"]
                        )
                        live_key_b_tb = gr.Textbox(
                            value=DEFAULT_SECRET_KEY, label="Caller B Key", elem_classes=["secret-key-input"]
                        )
                    with gr.Row():
                        live_dur_sl = gr.Slider(
                            minimum=8, maximum=20, step=1, value=12, label="Call Duration (s)"
                        )
                        live_hijack_sl = gr.Slider(
                            minimum=5, maximum=15, step=1, value=7, label="Hijack Time (s)", interactive=False
                        )
                        live_strength_sl = gr.Slider(
                            minimum=0.5, maximum=2.0, step=0.5, value=1.0, label="Strength (x Blauert-Laws)"
                        )
                        live_qgate_cb = gr.Checkbox(
                            value=False,
                            label="Frame-Quality Gate (Top 65% Sharpest Frames)",
                        )

                live_verdict_html = gr.HTML(value=_LIVE_IDLE_HTML)

                with gr.Column(elem_classes=["plot-card"]):
                    live_plot = gr.Plot(label="Live Call Timeline", show_label=False)

                with gr.Row(equal_height=True):
                    with gr.Column(scale=1, elem_classes=["panel-box"]):
                        gr.Markdown("### Caller A voice, original")
                        live_out_clean = gr.Audio(show_label=False, type="numpy", interactive=False)
                    with gr.Column(scale=1, elem_classes=["panel-box"]):
                        gr.Markdown("### Caller A voice, phase-marked (sounds the same)")
                        live_out_marked = gr.Audio(show_label=False, type="numpy", interactive=False)

                with gr.Accordion(
                    "Technical Details (What Reached A, Per-Second 4-of-5 Table & Pole Telemetry)",
                    open=False,
                ):
                    with gr.Column(elem_classes=["panel-box"]):
                        gr.Markdown("### What reached A from B (post-channel / attack)")
                        live_out_b_rx = gr.Audio(show_label=False, type="numpy", interactive=False)
                    with gr.Row(equal_height=False):
                        with gr.Column(scale=3, elem_classes=["panel-box"]):
                            gr.Markdown("### Per-Second 4-of-5 Audit Table")
                            live_audit_table = gr.Dataframe(
                                headers=AUDIT_HEADERS,
                                datatype=["str"] * len(AUDIT_HEADERS),
                                interactive=False,
                                wrap=True,
                            )
                        with gr.Column(scale=2, elem_classes=["panel-box", "telemetry-card"]):
                            live_telemetry_md = gr.Markdown()

                live_scenario_dd.change(
                    fn=lambda sc: gr.update(interactive=(sc == SCENARIO_MID_CALL_HIJACK)),
                    inputs=[live_scenario_dd],
                    outputs=[live_hijack_sl],
                )
                start_event = live_start_btn.click(
                    fn=_on_live_start,
                    inputs=[
                        live_a_dd,
                        live_b_dd,
                        live_dur_sl,
                        live_key_a_tb,
                        live_key_b_tb,
                        live_channel_dd,
                        live_scenario_dd,
                        live_hijack_sl,
                        live_strength_sl,
                        live_qgate_cb,
                    ],
                    outputs=[
                        live_session_state,
                        live_call_audio,
                        live_verdict_html,
                        live_plot,
                        live_out_clean,
                        live_out_marked,
                        live_out_b_rx,
                        live_audit_table,
                        live_telemetry_md,
                    ],
                )
                live_end_btn.click(
                    fn=_on_live_end,
                    inputs=[live_session_state],
                    outputs=[
                        live_session_state,
                        live_verdict_html,
                        live_plot,
                        live_out_clean,
                        live_out_marked,
                        live_out_b_rx,
                        live_audit_table,
                        live_telemetry_md,
                    ],
                    cancels=[start_event],
                )

    return demo


def parse_args() -> argparse.Namespace:
    """Parse CLI launch flags for the Phase-Auth Gradio server."""
    parser = argparse.ArgumentParser(description=APP_TITLE)
    parser.add_argument("--host", default="127.0.0.1", help="Server bind address (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=7860, help="Server TCP port (default: 7860)")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share tunnel")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the web browser on launch (useful for headless testing)",
    )
    return parser.parse_args()


def main() -> None:
    """Warm up the GMM detector and launch the Gradio web server."""
    args = parse_args()
    get_demo_state()
    demo = build_app()
    demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        inbrowser=not args.no_browser,
        theme=APP_THEME,
        css=APP_CSS,
    )


if __name__ == "__main__":
    main()
