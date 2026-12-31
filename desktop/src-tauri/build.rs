// Generates `allow-<command>` permissions for every app command listed here.
// The main window capability (`capabilities/main.json`) grants only these six commands.
const COMMANDS: &[&str] = &[
    "get_defaults",
    "run_call_simulation",
    "inspect_filter_response",
    "verify_wav_file",
    "train_dual_gmm",
    "get_model_status",
];

fn main() {
    tauri_build::try_build(
        tauri_build::Attributes::new()
            .app_manifest(tauri_build::AppManifest::new().commands(COMMANDS)),
    )
    .expect("failed to run tauri-build");
}
