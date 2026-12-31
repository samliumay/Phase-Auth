//! Phase-Auth Desktop: pure-Rust Tauri 2 workbench backed by `phase-auth-core` for
//! continuous mutual voice-call authentication, interactive Dual-GMM EM training,
//! and blind LPC-STFT verification.

pub mod commands;
pub mod verifier;

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .manage(verifier::AppState::default())
        .invoke_handler(tauri::generate_handler![
            commands::get_defaults,
            commands::run_call_simulation,
            commands::inspect_filter_response,
            commands::verify_wav_file,
            commands::train_dual_gmm,
            commands::get_model_status,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Phase-Auth Desktop");
}
