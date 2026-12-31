//! Phase-Auth Desktop: pure-Rust Tauri 2 workbench for continuous mutual voice-call
//! authentication via keyed all-pass phase watermarking and blind LPC-STFT verification.

pub mod commands;
pub mod dsp;
pub mod verifier;

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![
            commands::get_defaults,
            commands::run_call_simulation,
            commands::inspect_filter_response,
            commands::verify_wav_file,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Phase-Auth Desktop");
}
