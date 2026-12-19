pub mod bible;
pub mod commands;
pub mod state;
pub mod voice;

use tauri::{Manager, WindowEvent};

use bible::db::{BibleDb, DEFAULT_TRANSLATION};
use commands::{
    broadcast_state, enumerate_monitors, position_output_on_monitor, resolve_default_monitor_id,
    resolve_kjv_resource_path,
};
use state::{
    hydrate_cached_translations, load_persisted_live_slide, normalize_display_language, AppState,
    OutputState, PresentationState, SETTING_DISPLAY_LANGUAGE, SETTING_SELECTED_MONITOR,
};
use voice::pipeline::{load_voice_settings, VoiceController};

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .setup(|app| {
            let app_handle = app.handle().clone();

            if let Ok(resource_dir) = app_handle.path().resource_dir() {
                crate::voice::asr::set_bundled_resource_dir(resource_dir.clone());
                for alias_candidate in [
                    resource_dir.join("resources").join("aliases.json"),
                    resource_dir.join("aliases.json"),
                ] {
                    if alias_candidate.exists() {
                        let _ = crate::voice::normalize::load_aliases_from_path(&alias_candidate);
                        break;
                    }
                }
            }

            // Resolve local SQLite path inside app data directory.
            let db_path = app_handle
                .path()
                .app_data_dir()
                .map_err(|e| format!("Failed to resolve app data dir: {e}"))?
                .join("audire.sqlite3");

            let mut db = BibleDb::open(&db_path)
                .map_err(|e| format!("Failed to open SQLite database: {e}"))?;

            // Idempotently seed KJV on first launch if bundled resource is present.
            if let Some(kjv_path) = resolve_kjv_resource_path(&app_handle) {
                let _ = db.seed_from_kjv_file(DEFAULT_TRANSLATION, &kjv_path);
            }

            let total_verses = db.verse_count(DEFAULT_TRANSLATION).unwrap_or(0);
            let persisted_monitor = db
                .get_setting(SETTING_SELECTED_MONITOR)
                .ok()
                .flatten();
            let display_language = db
                .get_setting(SETTING_DISPLAY_LANGUAGE)
                .ok()
                .flatten()
                .map(|raw| normalize_display_language(&raw).to_string())
                .unwrap_or_else(|| "en".to_string());
            let restored_live = load_persisted_live_slide(&db);

            let monitors = enumerate_monitors(&app_handle);
            let selected_monitor_id =
                resolve_default_monitor_id(&monitors, persisted_monitor.as_deref());

            // Auto-show the projector window on launch only when a secondary monitor is attached.
            let has_secondary = monitors.iter().any(|m| !m.is_primary);
            let output_visible = if has_secondary {
                position_output_on_monitor(&app_handle, selected_monitor_id.as_deref(), true)
                    .is_ok()
            } else {
                false
            };

            let mut presentation = PresentationState {
                output_state: if restored_live.is_some() {
                    OutputState::Live
                } else {
                    OutputState::HoldLogo
                },
                preview: restored_live.clone(),
                live: restored_live,
                previous_live: None,
                live_history: Vec::new(),
                live_range_queue: Vec::new(),
                live_range_index: 0,
                live_range_status: None,
                translation: DEFAULT_TRANSLATION.to_string(),
                display_language,
                translated_texts: std::collections::HashMap::new(),
                selected_monitor_id,
                output_visible,
                total_verses,
                revision: 1,
            };
            hydrate_cached_translations(&db, &mut presentation);

            // Keep Output window alive when user closes it; close app cleanly when Operator closes.
            if let Some(output_win) = app_handle.get_webview_window("output") {
                let handle_for_output = app_handle.clone();
                output_win.on_window_event(move |event| {
                    if let WindowEvent::CloseRequested { api, .. } = event {
                        api.prevent_close();
                        if let Some(win) = handle_for_output.get_webview_window("output") {
                            let _ = win.set_fullscreen(false);
                            let _ = win.hide();
                        }
                        if let Some(state) = handle_for_output.try_state::<AppState>() {
                            if let Ok(mut pres) = state.presentation.lock() {
                                pres.output_visible = false;
                                pres.revision += 1;
                                let snap = pres.clone();
                                drop(pres);
                                broadcast_state(&handle_for_output, &snap);
                            }
                        }
                    }
                });
            }

            if let Some(operator_win) = app_handle.get_webview_window("operator") {
                let handle_for_op = app_handle.clone();
                operator_win.on_window_event(move |event| {
                    if let WindowEvent::CloseRequested { .. } = event {
                        if let Some(out) = handle_for_op.get_webview_window("output") {
                            let _ = out.destroy();
                        }
                    }
                });
            }

            let voice_settings = load_voice_settings(&db);
            let voice_controller = VoiceController::new(voice_settings);

            presentation.revision = 1;
            let initial_snapshot = presentation.clone();
            app.manage(AppState::new(db, presentation, voice_controller));
            broadcast_state(&app_handle, &initial_snapshot);

            Ok(())
        })
        .invoke_handler(tauri::generate_handler![
            commands::get_presentation_state,
            commands::seed_database,
            commands::list_books,
            commands::search_scripture,
            commands::dispatch_slide,
            commands::stage_preview,
            commands::go_live,
            commands::step_verse,
            commands::set_output_mode,
            commands::undo_live,
            commands::set_display_language,
            commands::save_verse_translations,
            commands::list_monitors,
            commands::select_monitor,
            commands::set_output_visible,
            commands::list_microphones,
            commands::get_voice_status,
            commands::get_groq_api_key,
            commands::start_voice_listening,
            commands::stop_voice_listening,
            commands::update_voice_settings,
            commands::ingest_voice_transcript,
            commands::accept_voice_suggestion,
        ])
        .run(tauri::generate_context!())
        .expect("error while running Audire Tauri application");
}
