"""Interactive Gradio web demo for Phase-Auth (CS 568 Speech Processing Term Project).

Run directly:
    python app.py
Or headless for testing:
    python app.py --host 127.0.0.1 --port 7866 --no-browser
"""

from __future__ import annotations

import argparse
import webbrowser
from functools import partial
import time
from pathlib import Path
from typing import Any

import gradio as gr

from engine import (
    AUDIT_HEADERS,
    CHANNEL_CHOICES,
    DEFAULT_SECRET_KEY,
    SCENARIO_BOTH_GENUINE,
    SCENARIO_CHOICES,
    SCENARIO_MID_CALL_HIJACK,
    SCENARIO_OTHER_CALL,
    SCENARIO_REFLECTION,
    SCENARIO_STALE_3,
    SCENARIO_WRONG_KEY,
    SCENARIO_UNMARKED,
    build_realtime_studio_frames,
    finalize_live_stream_session,
    get_demo_state,
    list_curated_speakers,
    run_mutual_call_demo,
    step_live_stream_chunk,
)

from call_player import build_player_html
from live_call import add_live_routes

APP_TITLE = "Phase-Auth"

_SYSTEM_SANS = ["Slide Sans", "ui-sans-serif", "system-ui", "-apple-system", "Segoe UI", "Roboto", "sans-serif"]
_SYSTEM_MONO = ["ui-monospace", "SFMono-Regular", "Menlo", "Consolas", "monospace"]

# Same look as the slides. The font is embedded in assets/slide_sans.css, so it works offline.
APP_THEME = gr.themes.Default(
    primary_hue="blue",
    secondary_hue="zinc",
    neutral_hue="zinc",
    radius_size="sm",
    font=_SYSTEM_SANS,
    font_mono=_SYSTEM_MONO,
).set(
    button_primary_background_fill="*primary_700",
    button_primary_background_fill_hover="*primary_800",
    button_primary_background_fill_dark="*primary_700",
    button_primary_background_fill_hover_dark="*primary_600",
    body_background_fill="white",
    block_shadow="none",
    block_border_color="#d4d4d8",
    border_color_primary="#d4d4d8",
    block_label_background_fill="white",
    block_label_border_width="0px",
    block_label_text_color="#52525b",
    block_title_text_color="#52525b",
    input_background_fill="white",
    input_border_color="#d4d4d8",
    button_secondary_background_fill="white",
    button_secondary_border_color="#d4d4d8",
    table_even_background_fill="white",
    table_odd_background_fill="white",
)

APP_CSS_PATH = Path(__file__).resolve().parent / "assets" / "style.css"
APP_CSS = APP_CSS_PATH.with_name("slide_sans.css").read_text(encoding="utf-8") + APP_CSS_PATH.read_text(encoding="utf-8")
# The pages are designed white, like the slides; `?__theme=dark` in the address still works.
APP_HEAD = """<script>
if (!new URLSearchParams(location.search).has("__theme")) {
  const u = new URL(location.href); u.searchParams.set("__theme", "light"); location.replace(u);
}
</script>
<script>""" + APP_CSS_PATH.with_name("call_player.js").read_text(encoding="utf-8") + "</script>"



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
    autoplay: bool = True,
) -> tuple[Any, ...]:
    """Simulate the call, then play it from Caller A's side (not on page load, `autoplay=False`)."""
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
        build_player_html(res, scenario, autoplay),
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

# Plain names for the menus. The engine keeps its own scenario strings.
SCENARIO_LABELS: dict[str, str] = {
    SCENARIO_BOTH_GENUINE: "Genuine call",
    SCENARIO_WRONG_KEY: "Wrong key (impersonator)",
    SCENARIO_UNMARKED: "Unmarked voice, no key",
    SCENARIO_STALE_3: "Replay, 3 seconds old",
    SCENARIO_OTHER_CALL: "Replay from an earlier call",
    SCENARIO_REFLECTION: "Reflection attack",
    SCENARIO_MID_CALL_HIJACK: "Mid-call hijack",
}

# The four scenarios with their own button, in the order they are shown.
PRESET_SCENARIOS: tuple[str, ...] = (
    SCENARIO_BOTH_GENUINE,
    SCENARIO_WRONG_KEY,
    SCENARIO_REFLECTION,
    SCENARIO_MID_CALL_HIJACK,
)


def _scenario_menu(scenarios: tuple[str, ...]) -> list[tuple[str, str]]:
    """Return (label, engine value) pairs for a scenario dropdown."""
    return [(SCENARIO_LABELS[sc], sc) for sc in scenarios]


def _preset_classes(scenario: str, selected: str) -> list[str]:
    """CSS classes of one scenario button; the running scenario is marked."""
    return ["preset", "is-on"] if scenario == selected else ["preset"]


_LIVE_IDLE_HTML = """
<div class="pa-verdict pa-idle">
  <div class="pa-verdict-main">
    <div class="pa-verdict-title">No call yet</div>
    <div class="pa-verdict-sub">Press Start call. You hear Caller A on the left and Caller B on the right, and the check updates every second.</div>
  </div>
</div>
"""

_LIVE_ACTIVE_HTML = """
<div class="pa-verdict pa-idle">
  <div class="pa-verdict-main">
    <div class="pa-verdict-title">Call started</div>
    <div class="pa-verdict-sub">The first score appears after one second.</div>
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
            use_quality_gate=bool(use_quality_gate),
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


def _on_scenario_change(scenario: str) -> tuple[Any, ...]:
    """Unlock the hijack time when it applies and mark the matching scenario button."""
    marks = [gr.update(elem_classes=_preset_classes(sc, scenario)) for sc in PRESET_SCENARIOS]
    return (_toggle_hijack_slider(scenario), *marks)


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
            <header class="pa-header">
                <h1>Phase-Auth</h1>
                <p>Both callers hide a keyed pattern in the phase of their speech. Each side checks the other every second.</p>
            </header>
            """
        )

        with gr.Tabs():
            # ==================================================================
            # TAB 0: talk yourself. The page and its server side are in live_call.py
            # ==================================================================
            with gr.Tab("Talk live"):
                gr.HTML('<iframe class="pa-live" src="/live?embed" title="Live call" allow="microphone; autoplay"></iframe>')

            # ==================================================================
            # TAB 1: pick a scenario, read the verdict, listen
            # ==================================================================
            with gr.Tab("Demo call"):
                with gr.Row(elem_classes=["preset-row"]):
                    preset_btns = {
                        sc: gr.Button(
                            SCENARIO_LABELS[sc],
                            variant="secondary",
                            elem_classes=_preset_classes(sc, SCENARIO_BOTH_GENUINE),
                        )
                        for sc in PRESET_SCENARIOS
                    }

                with gr.Row(elem_classes=["controls-row"]):
                    key_a_tb = gr.Textbox(
                        value=DEFAULT_SECRET_KEY,
                        max_lines=1,
                        label="Caller A key",
                        scale=3,
                        elem_classes=["key-input"],
                    )
                    key_b_tb = gr.Textbox(
                        value=DEFAULT_SECRET_KEY,
                        max_lines=1,
                        label="Caller B key",
                        scale=3,
                        elem_classes=["key-input"],
                    )
                    channel_dd = gr.Dropdown(
                        choices=channel_labels,
                        value=default_channel,
                        label="Channel",
                        scale=3,
                    )
                    run_mutual_btn = gr.Button(
                        "Play the call",
                        variant="primary",
                        scale=1,
                        min_width=120,
                        elem_classes=["row-btn"],
                    )

                player_html = gr.HTML(label="Call")
                gr.HTML('<h3 class="pa-h3">Result of the whole call, both directions</h3>')
                verdict_html = gr.HTML(label="Verdict")

                with gr.Column(elem_classes=["card", "pa-chart"]):
                    timeline_plot = gr.Plot(label="Score per second", show_label=False)

                with gr.Row(equal_height=True):
                    with gr.Column(elem_classes=["card"]):
                        gr.Markdown("### Original speech")
                        out_a_clean = gr.Audio(
                            label="Original speech",
                            show_label=False,
                            type="numpy",
                            interactive=False,
                        )
                    with gr.Column(elem_classes=["card"]):
                        gr.Markdown("### Phase-marked speech")
                        out_a_marked = gr.Audio(
                            label="Phase-marked speech",
                            show_label=False,
                            type="numpy",
                            interactive=False,
                        )

                with gr.Accordion("More settings", open=False):
                    with gr.Row():
                        scenario_dd = gr.Dropdown(
                            choices=_scenario_menu(SCENARIO_CHOICES),
                            value=SCENARIO_BOTH_GENUINE,
                            label="Scenario",
                        )
                        caller_a_dd = gr.Dropdown(choices=speakers, value=default_a, label="Caller A voice")
                        caller_b_dd = gr.Dropdown(choices=speakers, value=default_b, label="Caller B voice")
                    with gr.Row():
                        duration_sl = gr.Slider(
                            minimum=8, maximum=20, step=1, value=12, label="Call length (s)"
                        )
                        hijack_sl = gr.Slider(
                            minimum=5,
                            maximum=15,
                            step=1,
                            value=7,
                            label="Hijack starts at (s)",
                            interactive=False,
                        )
                        strength_sl = gr.Slider(
                            minimum=0.5, maximum=2.0, step=0.5, value=1.0, label="Mark strength"
                        )
                    qgate_cb = gr.Checkbox(
                        value=False,
                        label="Score only the sharpest 65% of speech frames",
                    )
                    with gr.Row():
                        custom_a_audio = gr.Audio(
                            sources=["upload", "microphone"],
                            type="numpy",
                            label="Your own audio for Caller A",
                        )
                        custom_b_audio = gr.Audio(
                            sources=["upload", "microphone"],
                            type="numpy",
                            label="Your own audio for Caller B",
                        )

                with gr.Accordion("Technical details", open=False):
                    gr.Markdown("### What Caller A received from Caller B")
                    out_b_rx = gr.Audio(
                        label="Received audio",
                        show_label=False,
                        type="numpy",
                        interactive=False,
                    )
                    gr.Markdown("### Every second of the call")
                    audit_table = gr.Dataframe(
                        headers=AUDIT_HEADERS,
                        datatype=["str"] * len(AUDIT_HEADERS),
                        interactive=False,
                        wrap=True,
                        show_label=False,
                    )
                    telemetry_md = gr.Markdown(elem_classes=["telemetry"])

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
                    player_html,
                    verdict_html,
                    timeline_plot,
                    out_a_clean,
                    out_a_marked,
                    out_b_rx,
                    audit_table,
                    telemetry_md,
                ]

                scenario_dd.change(
                    fn=_on_scenario_change,
                    inputs=[scenario_dd],
                    outputs=[hijack_sl, *preset_btns.values()],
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

                # The wrong-key preset changes one character of Caller B's key (2026 -> 2027).
                preset_key_b = {SCENARIO_WRONG_KEY: "phase-auth-shared-secret-2027"}
                for sc, btn in preset_btns.items():
                    btn.click(
                        fn=partial(
                            _apply_preset,
                            sc,
                            default_channel,
                            preset_key_b.get(sc, DEFAULT_SECRET_KEY),
                            12,
                            7,
                        ),
                        outputs=preset_targets,
                    ).then(fn=_on_run_mutual, inputs=mutual_inputs, outputs=mutual_outputs)

                # Auto-run the default Genuine Opus 16k call on initial page load
                demo.load(
                    fn=partial(_on_run_mutual, autoplay=False),
                    inputs=mutual_inputs,
                    outputs=mutual_outputs,
                )

            # ==================================================================
            # TAB 2: the same call, played and checked in real time
            # ==================================================================
            with gr.Tab("Real-time call"):
                live_session_state = gr.State(value=None)

                with gr.Row(elem_classes=["controls-row"]):
                    live_scenario_dd = gr.Dropdown(
                        choices=_scenario_menu(LIVE_SCENARIO_CHOICES),
                        value=SCENARIO_BOTH_GENUINE,
                        label="Scenario",
                        scale=3,
                    )
                    live_channel_dd = gr.Dropdown(
                        choices=channel_labels, value=default_channel, label="Channel", scale=3
                    )
                    live_start_btn = gr.Button(
                        "Start call", variant="primary", scale=1, min_width=120, elem_classes=["row-btn"]
                    )
                    live_end_btn = gr.Button(
                        "Stop", variant="secondary", scale=1, min_width=88, elem_classes=["row-btn"]
                    )

                live_verdict_html = gr.HTML(value=_LIVE_IDLE_HTML)

                with gr.Column(elem_classes=["card"]):
                    gr.Markdown("### Call audio, A on the left and B on the right")
                    live_call_audio = gr.Audio(
                        label="Call audio",
                        show_label=False,
                        type="numpy",
                        interactive=False,
                        autoplay=True,
                    )

                with gr.Column(elem_classes=["card", "pa-chart"]):
                    live_plot = gr.Plot(label="Score per second", show_label=False)

                with gr.Accordion("More settings", open=False):
                    with gr.Row():
                        live_a_dd = gr.Dropdown(choices=speakers, value=default_a, label="Caller A voice")
                        live_b_dd = gr.Dropdown(choices=speakers, value=default_b, label="Caller B voice")
                    with gr.Row():
                        live_key_a_tb = gr.Textbox(
                            value=DEFAULT_SECRET_KEY, max_lines=1, label="Caller A key", elem_classes=["key-input"]
                        )
                        live_key_b_tb = gr.Textbox(
                            value=DEFAULT_SECRET_KEY, max_lines=1, label="Caller B key", elem_classes=["key-input"]
                        )
                    with gr.Row():
                        live_dur_sl = gr.Slider(
                            minimum=8, maximum=20, step=1, value=12, label="Call length (s)"
                        )
                        live_hijack_sl = gr.Slider(
                            minimum=5,
                            maximum=15,
                            step=1,
                            value=7,
                            label="Hijack starts at (s)",
                            interactive=False,
                        )
                        live_strength_sl = gr.Slider(
                            minimum=0.5, maximum=2.0, step=0.5, value=1.0, label="Mark strength"
                        )
                    live_qgate_cb = gr.Checkbox(
                        value=False,
                        label="Score only the sharpest 65% of speech frames",
                    )

                with gr.Accordion("After the call: listen and inspect", open=False):
                    with gr.Row(equal_height=True):
                        with gr.Column():
                            gr.Markdown("### Original speech")
                            live_out_clean = gr.Audio(show_label=False, type="numpy", interactive=False)
                        with gr.Column():
                            gr.Markdown("### Phase-marked speech")
                            live_out_marked = gr.Audio(show_label=False, type="numpy", interactive=False)
                    gr.Markdown("### What Caller A received from Caller B")
                    live_out_b_rx = gr.Audio(show_label=False, type="numpy", interactive=False)
                    gr.Markdown("### Every second of the call")
                    live_audit_table = gr.Dataframe(
                        headers=AUDIT_HEADERS,
                        datatype=["str"] * len(AUDIT_HEADERS),
                        interactive=False,
                        wrap=True,
                        show_label=False,
                    )
                    live_telemetry_md = gr.Markdown(elem_classes=["telemetry"])

                live_scenario_dd.change(
                    fn=_toggle_hijack_slider,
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
    server, local_url, _ = demo.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        inbrowser=False,
        prevent_thread_lock=True,
        theme=APP_THEME,
        css=APP_CSS,
        head=APP_HEAD,
    )
    add_live_routes(server)
    if not args.no_browser:
        webbrowser.open(local_url)
    demo.block_thread()


if __name__ == "__main__":
    main()
