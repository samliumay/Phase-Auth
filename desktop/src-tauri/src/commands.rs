//! Thin Tauri IPC command handlers delegating to the pure-Rust `phase-auth-core` engine.

use tauri::State;

use crate::verifier::{
    self, AppState, DefaultsResponse, FilterInspectRequest, FilterInspectResult,
    ModelStatusResponse, SimulationRequest, SimulationResult, TrainingSummary, VerifyWavRequest,
};

#[tauri::command]
pub fn get_defaults() -> DefaultsResponse {
    verifier::get_defaults()
}

#[tauri::command]
pub fn get_model_status(state: State<'_, AppState>) -> Result<ModelStatusResponse, String> {
    state.model_status()
}

#[tauri::command(rename_all = "snake_case")]
pub async fn train_dual_gmm(
    state: State<'_, AppState>,
    train_speakers: usize,
    dev_speakers: usize,
    k_components: usize,
) -> Result<TrainingSummary, String> {
    verifier::validate_train_params(train_speakers, dev_speakers, k_components)?;
    let app_state = state.inner().clone();
    tauri::async_runtime::spawn_blocking(move || {
        verifier::train_dual_gmm_blocking(&app_state, train_speakers, dev_speakers, k_components)
    })
    .await
    .map_err(|e| format!("Dual-GMM training worker failed: {e}"))?
}

#[tauri::command]
pub fn run_call_simulation(
    state: State<'_, AppState>,
    request: SimulationRequest,
) -> Result<SimulationResult, String> {
    verifier::run_call_simulation(&request, &state)
}

#[tauri::command]
pub fn inspect_filter_response(
    request: FilterInspectRequest,
) -> Result<FilterInspectResult, String> {
    verifier::inspect_filter_response(&request)
}

#[tauri::command]
pub fn verify_wav_file(
    state: State<'_, AppState>,
    request: VerifyWavRequest,
) -> Result<SimulationResult, String> {
    verifier::verify_wav_file(&request, &state)
}
