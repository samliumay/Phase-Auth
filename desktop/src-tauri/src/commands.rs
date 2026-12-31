//! Thin Tauri IPC command handlers delegating to the pure-Rust verifier engine.

use crate::verifier::{
    self, DefaultsResponse, FilterInspectRequest, FilterInspectResult, SimulationRequest,
    SimulationResult, VerifyWavRequest,
};

#[tauri::command]
pub fn get_defaults() -> DefaultsResponse {
    verifier::get_defaults()
}

#[tauri::command]
pub fn run_call_simulation(request: SimulationRequest) -> Result<SimulationResult, String> {
    verifier::run_call_simulation(&request)
}

#[tauri::command]
pub fn inspect_filter_response(
    request: FilterInspectRequest,
) -> Result<FilterInspectResult, String> {
    verifier::inspect_filter_response(&request)
}

#[tauri::command]
pub fn verify_wav_file(request: VerifyWavRequest) -> Result<SimulationResult, String> {
    verifier::verify_wav_file(&request)
}
