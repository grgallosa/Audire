use std::path::PathBuf;

use tauri::{
    AppHandle, Emitter, Manager, Monitor, PhysicalPosition, PhysicalSize, State, WebviewUrl,
    WebviewWindow, WebviewWindowBuilder,
};

use crate::bible::canon::{all_books_info, BookInfo};
use crate::bible::db::{SearchResponse, SeedReport, VerseRecord, DEFAULT_TRANSLATION};
use crate::state::{
    hydrate_cached_translations, normalize_display_language, persist_live_ref, AppState,
    DispatchSource, DispatchTarget, DisplaySlide, MonitorInfo, OutputState, PresentationState,
    VoiceMatchEvent, VoiceSettings, VoiceStatusPayload, PRESENTATION_STATE_EVENT,
    SETTING_DISPLAY_LANGUAGE, SETTING_SELECTED_MONITOR, VOICE_STATUS_EVENT,
};
use crate::voice::audio::{list_microphones as enumerate_microphones, MicrophoneInfo};
use crate::voice::pipeline::save_voice_settings;

pub fn monitor_identifier(monitor: &Monitor, fallback_idx: usize) -> String {
    let name = monitor
        .name()
        .cloned()
        .unwrap_or_else(|| format!("Monitor {}", fallback_idx + 1));
    let pos = monitor.position();
    let size = monitor.size();
    format!("{}|{},{}|{}x{}", name, pos.x, pos.y, size.width, size.height)
}

pub fn enumerate_monitors(app: &AppHandle) -> Vec<MonitorInfo> {
    let Some(ref_window) = app
        .get_webview_window("operator")
        .or_else(|| app.webview_windows().values().next().cloned())
    else {
        return Vec::new();
    };

    let primary_id = ref_window
        .primary_monitor()
        .ok()
        .flatten()
        .map(|m| monitor_identifier(&m, 0));

    let monitors = ref_window.available_monitors().unwrap_or_default();
    monitors
        .iter()
        .enumerate()
        .map(|(idx, m)| {
            let id = monitor_identifier(m, idx);
            let name = m
                .name()
                .cloned()
                .unwrap_or_else(|| format!("Display {}", idx + 1));
            let pos = m.position();
            let size = m.size();
            let is_primary = primary_id.as_deref() == Some(id.as_str());
            MonitorInfo {
                id,
                name,
                x: pos.x,
                y: pos.y,
                width: size.width,
                height: size.height,
                scale_factor: m.scale_factor(),
                is_primary,
            }
        })
        .collect()
}

pub fn resolve_default_monitor_id(
    monitors: &[MonitorInfo],
    persisted: Option<&str>,
) -> Option<String> {
    if let Some(saved) = persisted {
        if monitors.iter().any(|m| m.id == saved) {
            return Some(saved.to_string());
        }
    }
    // Prefer a secondary (non-primary) monitor for projection if available.
    monitors
        .iter()
        .find(|m| !m.is_primary)
        .or_else(|| monitors.first())
        .map(|m| m.id.clone())
}

fn ensure_output_window(app: &AppHandle) -> Result<WebviewWindow, String> {
    if let Some(existing) = app.get_webview_window("output") {
        return Ok(existing);
    }

    WebviewWindowBuilder::new(app, "output", WebviewUrl::App("index.html?window=output".into()))
        .title("Audire — Output")
        .decorations(false)
        .resizable(true)
        .visible(false)
        .focused(false)
        .build()
        .map_err(|e| format!("Failed to create output window: {e}"))
}

pub fn position_output_on_monitor(
    app: &AppHandle,
    target_monitor_id: Option<&str>,
    show: bool,
) -> Result<Option<String>, String> {
    let output = ensure_output_window(app)?;
    let monitors = enumerate_monitors(app);
    let chosen_id = resolve_default_monitor_id(&monitors, target_monitor_id);

    if let Some(ref id) = chosen_id {
        if let Some(info) = monitors.iter().find(|m| &m.id == id) {
            // Un-fullscreen before moving across monitors on Windows so positioning takes effect.
            let _ = output.set_fullscreen(false);
            let _ = output.set_decorations(false);
            let _ = output.set_position(PhysicalPosition::new(info.x, info.y));
            let _ = output.set_size(PhysicalSize::new(info.width, info.height));
        }
    }

    if show {
        output
            .show()
            .map_err(|e| format!("Failed to show output window: {e}"))?;
        let _ = output.set_fullscreen(true);
        // Keep keyboard focus on Operator Window so hotkeys keep working uninterrupted.
        if let Some(operator) = app.get_webview_window("operator") {
            let _ = operator.set_focus();
        }
    } else {
        let _ = output.set_fullscreen(false);
        let _ = output.hide();
    }

    Ok(chosen_id)
}

pub fn broadcast_state(app: &AppHandle, snapshot: &PresentationState) {
    let _ = app.emit(PRESENTATION_STATE_EVENT, snapshot);
}

pub fn resolve_kjv_resource_path(app: &AppHandle) -> Option<PathBuf> {
    if let Ok(resource_dir) = app.path().resource_dir() {
        let bundled = resource_dir.join("resources").join("kjv.json");
        if bundled.exists() {
            return Some(bundled);
        }
        let direct = resource_dir.join("kjv.json");
        if direct.exists() {
            return Some(direct);
        }
    }

    let dev_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("resources")
        .join("kjv.json");
    if dev_path.exists() {
        return Some(dev_path);
    }

    None
}

#[tauri::command]
pub fn get_presentation_state(state: State<'_, AppState>) -> Result<PresentationState, String> {
    let guard = state
        .presentation
        .lock()
        .map_err(|_| "Presentation state lock poisoned".to_string())?;
    Ok(guard.clone())
}

#[tauri::command]
pub fn seed_database(
    app: AppHandle,
    state: State<'_, AppState>,
    custom_path: Option<String>,
) -> Result<SeedReport, String> {
    let path = match custom_path {
        Some(p) => PathBuf::from(p),
        None => resolve_kjv_resource_path(&app)
            .ok_or_else(|| "Bundled KJV resource file not found".to_string())?,
    };

    let report = {
        let mut db = state
            .db
            .lock()
            .map_err(|_| "Database lock poisoned".to_string())?;
        db.seed_from_kjv_file(DEFAULT_TRANSLATION, &path)
            .map_err(|e| e.to_string())?
    };

    let snapshot = {
        let mut pres = state
            .presentation
            .lock()
            .map_err(|_| "Presentation state lock poisoned".to_string())?;
        pres.total_verses = report.total_verses;
        pres.revision += 1;
        pres.clone()
    };

    broadcast_state(&app, &snapshot);
    Ok(report)
}

#[tauri::command]
pub fn list_books() -> Vec<BookInfo> {
    all_books_info()
}

#[tauri::command]
pub fn search_scripture(
    state: State<'_, AppState>,
    query: String,
    limit: Option<usize>,
) -> Result<SearchResponse, String> {
    let translation = {
        let pres = state
            .presentation
            .lock()
            .map_err(|_| "Presentation state lock poisoned".to_string())?;
        pres.translation.clone()
    };

    let db = state
        .db
        .lock()
        .map_err(|_| "Database lock poisoned".to_string())?;
    db.search(&translation, &query, limit.unwrap_or(40))
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub fn dispatch_slide(
    app: AppHandle,
    state: State<'_, AppState>,
    target: DispatchTarget,
    verses: Vec<VerseRecord>,
    source: Option<DispatchSource>,
) -> Result<PresentationState, String> {
    let slide = DisplaySlide::from_verses(verses, source.unwrap_or(DispatchSource::Manual))
        .ok_or_else(|| "Cannot dispatch an empty verse selection".to_string())?;

    let mut snapshot = {
        let mut pres = state
            .presentation
            .lock()
            .map_err(|_| "Presentation state lock poisoned".to_string())?;
        pres.apply_dispatch(target, slide);
        pres.clone()
    };

    if let Ok(db) = state.db.lock() {
        if target == DispatchTarget::Live {
            persist_live_ref(&db, snapshot.live.as_ref());
        }
        if snapshot.display_language != "en" {
            if let Ok(mut pres) = state.presentation.lock() {
                hydrate_cached_translations(&db, &mut pres);
                snapshot = pres.clone();
            }
        }
    }

    broadcast_state(&app, &snapshot);
    Ok(snapshot)
}

#[tauri::command]
pub fn stage_preview(
    app: AppHandle,
    state: State<'_, AppState>,
    verses: Vec<VerseRecord>,
) -> Result<PresentationState, String> {
    dispatch_slide(
        app,
        state,
        DispatchTarget::Preview,
        verses,
        Some(DispatchSource::Manual),
    )
}

#[tauri::command]
pub fn go_live(
    app: AppHandle,
    state: State<'_, AppState>,
    verses: Option<Vec<VerseRecord>>,
) -> Result<PresentationState, String> {
    let slide_to_push = match verses {
        Some(v) if !v.is_empty() => DisplaySlide::from_verses(v, DispatchSource::Manual),
        _ => {
            let pres = state
                .presentation
                .lock()
                .map_err(|_| "Presentation state lock poisoned".to_string())?;
            pres.preview.clone()
        }
    }
    .ok_or_else(|| "No preview slide staged to send live".to_string())?;

    let mut snapshot = {
        let mut pres = state
            .presentation
            .lock()
            .map_err(|_| "Presentation state lock poisoned".to_string())?;
        pres.preview = Some(slide_to_push.clone());
        pres.apply_dispatch(DispatchTarget::Live, slide_to_push);
        pres.clone()
    };

    if let Ok(db) = state.db.lock() {
        persist_live_ref(&db, snapshot.live.as_ref());
        if snapshot.display_language != "en" {
            if let Ok(mut pres) = state.presentation.lock() {
                hydrate_cached_translations(&db, &mut pres);
                snapshot = pres.clone();
            }
        }
    }

    broadcast_state(&app, &snapshot);
    Ok(snapshot)
}

#[tauri::command]
pub fn step_verse(
    app: AppHandle,
    state: State<'_, AppState>,
    target: DispatchTarget,
    delta: i32,
) -> Result<PresentationState, String> {
    // When stepping Live inside an active multi-verse range queue, step chunk-by-chunk first.
    if target == DispatchTarget::Live {
        let handled = {
            let mut pres = state
                .presentation
                .lock()
                .map_err(|_| "Presentation state lock poisoned".to_string())?;
            if pres.step_range_queue(delta) {
                Some(pres.clone())
            } else {
                None
            }
        };

        if let Some(mut snapshot) = handled {
            if let Ok(db) = state.db.lock() {
                persist_live_ref(&db, snapshot.live.as_ref());
                if snapshot.display_language != "en" {
                    if let Ok(mut pres) = state.presentation.lock() {
                        hydrate_cached_translations(&db, &mut pres);
                        snapshot = pres.clone();
                    }
                }
            }
            broadcast_state(&app, &snapshot);
            return Ok(snapshot);
        }
    }

    let (anchor, translation) = {
        let pres = state
            .presentation
            .lock()
            .map_err(|_| "Presentation state lock poisoned".to_string())?;
        let base = match target {
            DispatchTarget::Live => pres.live.as_ref().or(pres.preview.as_ref()),
            DispatchTarget::Preview => pres.preview.as_ref().or(pres.live.as_ref()),
        };
        let Some(slide) = base else {
            return Ok(pres.clone());
        };
        let anchor_verse = if delta >= 0 {
            slide.reference.verse_end
        } else {
            slide.reference.verse_start
        };
        (
            (slide.reference.book_id, slide.reference.chapter, anchor_verse),
            pres.translation.clone(),
        )
    };

    let next_verse = {
        let db = state
            .db
            .lock()
            .map_err(|_| "Database lock poisoned".to_string())?;
        db.step_verse(&translation, anchor.0, anchor.1, anchor.2, delta)
            .map_err(|e| e.to_string())?
    };

    let Some(verse) = next_verse else {
        let pres = state
            .presentation
            .lock()
            .map_err(|_| "Presentation state lock poisoned".to_string())?;
        return Ok(pres.clone());
    };

    let slide = DisplaySlide::from_verses(vec![verse], DispatchSource::Manual)
        .ok_or_else(|| "Failed to build stepped slide".to_string())?;

    let mut snapshot = {
        let mut pres = state
            .presentation
            .lock()
            .map_err(|_| "Presentation state lock poisoned".to_string())?;
        match target {
            DispatchTarget::Live => {
                pres.preview = Some(slide.clone());
                pres.apply_dispatch(DispatchTarget::Live, slide);
            }
            DispatchTarget::Preview => {
                pres.apply_dispatch(DispatchTarget::Preview, slide);
            }
        }
        pres.clone()
    };

    if let Ok(db) = state.db.lock() {
        if target == DispatchTarget::Live {
            persist_live_ref(&db, snapshot.live.as_ref());
        }
        if snapshot.display_language != "en" {
            if let Ok(mut pres) = state.presentation.lock() {
                hydrate_cached_translations(&db, &mut pres);
                snapshot = pres.clone();
            }
        }
    }

    broadcast_state(&app, &snapshot);
    Ok(snapshot)
}

#[tauri::command]
pub fn set_output_mode(
    app: AppHandle,
    state: State<'_, AppState>,
    mode: OutputState,
) -> Result<PresentationState, String> {
    let snapshot = {
        let mut pres = state
            .presentation
            .lock()
            .map_err(|_| "Presentation state lock poisoned".to_string())?;
        pres.set_output_state(mode);
        pres.clone()
    };

    broadcast_state(&app, &snapshot);
    Ok(snapshot)
}

#[tauri::command]
pub fn undo_live(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<PresentationState, String> {
    let mut snapshot = {
        let mut pres = state
            .presentation
            .lock()
            .map_err(|_| "Presentation state lock poisoned".to_string())?;
        pres.undo_live();
        pres.clone()
    };

    if let Ok(db) = state.db.lock() {
        persist_live_ref(&db, snapshot.live.as_ref());
        if snapshot.display_language != "en" {
            if let Ok(mut pres) = state.presentation.lock() {
                hydrate_cached_translations(&db, &mut pres);
                snapshot = pres.clone();
            }
        }
    }

    broadcast_state(&app, &snapshot);
    Ok(snapshot)
}

#[derive(Debug, Clone, serde::Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TranslationEntryInput {
    pub verse_id: i64,
    pub text: String,
}

#[tauri::command]
pub fn set_display_language(
    app: AppHandle,
    state: State<'_, AppState>,
    lang: String,
) -> Result<PresentationState, String> {
    let normalized = normalize_display_language(&lang).to_string();

    if let Ok(db) = state.db.lock() {
        let _ = db.set_setting(SETTING_DISPLAY_LANGUAGE, &normalized);
        let mut pres = state
            .presentation
            .lock()
            .map_err(|_| "Presentation state lock poisoned".to_string())?;
        pres.display_language = normalized;
        hydrate_cached_translations(&db, &mut pres);
        pres.revision += 1;
        let snapshot = pres.clone();
        drop(pres);
        drop(db);
        broadcast_state(&app, &snapshot);
        return Ok(snapshot);
    }

    Err("Database lock poisoned".to_string())
}

#[tauri::command]
pub fn save_verse_translations(
    app: AppHandle,
    state: State<'_, AppState>,
    lang: String,
    entries: Vec<TranslationEntryInput>,
) -> Result<PresentationState, String> {
    let normalized = normalize_display_language(&lang);
    let pairs: Vec<(i64, String)> = entries
        .into_iter()
        .map(|e| (e.verse_id, e.text))
        .collect();

    if let Ok(mut db) = state.db.lock() {
        db.save_cached_translations(normalized, &pairs)
            .map_err(|e| e.to_string())?;
        let mut pres = state
            .presentation
            .lock()
            .map_err(|_| "Presentation state lock poisoned".to_string())?;
        if pres.display_language == normalized {
            for (id, text) in pairs {
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    pres.translated_texts.insert(id, trimmed.to_string());
                }
            }
            pres.revision += 1;
        }
        let snapshot = pres.clone();
        drop(pres);
        drop(db);
        broadcast_state(&app, &snapshot);
        return Ok(snapshot);
    }

    Err("Database lock poisoned".to_string())
}

#[tauri::command]
pub fn list_monitors(app: AppHandle) -> Vec<MonitorInfo> {
    enumerate_monitors(&app)
}

#[tauri::command]
pub fn select_monitor(
    app: AppHandle,
    state: State<'_, AppState>,
    monitor_id: String,
) -> Result<PresentationState, String> {
    let should_reposition = {
        let pres = state
            .presentation
            .lock()
            .map_err(|_| "Presentation state lock poisoned".to_string())?;
        pres.output_visible
    };

    let resolved_id = if should_reposition {
        position_output_on_monitor(&app, Some(&monitor_id), true)?
    } else {
        let monitors = enumerate_monitors(&app);
        resolve_default_monitor_id(&monitors, Some(&monitor_id))
    };

    if let Some(ref id) = resolved_id {
        if let Ok(db) = state.db.lock() {
            let _ = db.set_setting(SETTING_SELECTED_MONITOR, id);
        }
    }

    let snapshot = {
        let mut pres = state
            .presentation
            .lock()
            .map_err(|_| "Presentation state lock poisoned".to_string())?;
        pres.selected_monitor_id = resolved_id;
        pres.revision += 1;
        pres.clone()
    };

    broadcast_state(&app, &snapshot);
    Ok(snapshot)
}

#[tauri::command]
pub fn set_output_visible(
    app: AppHandle,
    state: State<'_, AppState>,
    visible: bool,
) -> Result<PresentationState, String> {
    let selected_monitor = {
        let pres = state
            .presentation
            .lock()
            .map_err(|_| "Presentation state lock poisoned".to_string())?;
        pres.selected_monitor_id.clone()
    };

    let resolved_id = position_output_on_monitor(&app, selected_monitor.as_deref(), visible)?;

    if let Some(ref id) = resolved_id {
        if let Ok(db) = state.db.lock() {
            let _ = db.set_setting(SETTING_SELECTED_MONITOR, id);
        }
    }

    let snapshot = {
        let mut pres = state
            .presentation
            .lock()
            .map_err(|_| "Presentation state lock poisoned".to_string())?;
        pres.selected_monitor_id = resolved_id;
        pres.output_visible = visible;
        pres.revision += 1;
        pres.clone()
    };

    broadcast_state(&app, &snapshot);
    Ok(snapshot)
}

#[tauri::command]
pub fn list_microphones() -> Vec<MicrophoneInfo> {
    enumerate_microphones()
}

#[tauri::command]
pub fn get_voice_status(state: State<'_, AppState>) -> Result<VoiceStatusPayload, String> {
    let voice = state
        .voice
        .lock()
        .map_err(|_| "Voice controller lock poisoned".to_string())?;
    Ok(voice.status())
}

#[tauri::command]
pub fn get_groq_api_key(state: State<'_, AppState>) -> Result<Option<String>, String> {
    let voice = state
        .voice
        .lock()
        .map_err(|_| "Voice controller lock poisoned".to_string())?;
    Ok(voice.settings().groq_api_key)
}

#[tauri::command]
pub fn start_voice_listening(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<VoiceStatusPayload, String> {
    let mut voice = state
        .voice
        .lock()
        .map_err(|_| "Voice controller lock poisoned".to_string())?;
    Ok(voice.start_listening(app))
}

#[tauri::command]
pub fn stop_voice_listening(
    app: AppHandle,
    state: State<'_, AppState>,
) -> Result<VoiceStatusPayload, String> {
    let mut voice = state
        .voice
        .lock()
        .map_err(|_| "Voice controller lock poisoned".to_string())?;
    Ok(voice.stop_listening(&app))
}

#[tauri::command]
pub fn update_voice_settings(
    app: AppHandle,
    state: State<'_, AppState>,
    settings: VoiceSettings,
) -> Result<VoiceStatusPayload, String> {
    let was_listening = {
        let mut voice = state
            .voice
            .lock()
            .map_err(|_| "Voice controller lock poisoned".to_string())?;
        let active = voice.status().listening;
        if active {
            voice.stop_listening(&app);
        }
        voice.update_settings(settings.clone());
        active
    };

    if let Ok(db) = state.db.lock() {
        save_voice_settings(&db, &settings);
    }

    let snap = {
        let mut voice = state
            .voice
            .lock()
            .map_err(|_| "Voice controller lock poisoned".to_string())?;
        if was_listening {
            voice.start_listening(app.clone())
        } else {
            let status = voice.status();
            let _ = app.emit(VOICE_STATUS_EVENT, &status);
            status
        }
    };

    Ok(snap)
}

#[tauri::command]
pub fn ingest_voice_transcript(
    app: AppHandle,
    state: State<'_, AppState>,
    transcript: String,
    is_final: Option<bool>,
    alternatives: Option<Vec<String>>,
) -> Result<Vec<VoiceMatchEvent>, String> {
    let translation = {
        let pres = state
            .presentation
            .lock()
            .map_err(|_| "Presentation state lock poisoned".to_string())?;
        pres.translation.clone()
    };

    let alts = match alternatives {
        Some(list) if !list.is_empty() => list,
        _ => vec![transcript],
    };

    let output = {
        let db = state
            .db
            .lock()
            .map_err(|_| "Database lock poisoned".to_string())?;
        let mut voice = state
            .voice
            .lock()
            .map_err(|_| "Voice controller lock poisoned".to_string())?;

        voice.ingest_transcript_alternatives(
            &app,
            &db,
            &translation,
            &alts,
            is_final.unwrap_or(false),
        )
    };

    // If Auto-Live gate approved promotion, push chunked slides straight to Live + persist.
    if let Some(chunks) = output.auto_live_chunks {
        let snapshot = {
            let mut pres = state
                .presentation
                .lock()
                .map_err(|_| "Presentation state lock poisoned".to_string())?;
            pres.apply_live_chunks(chunks);
            pres.clone()
        };

        if let Ok(db) = state.db.lock() {
            persist_live_ref(&db, snapshot.live.as_ref());
        }
        broadcast_state(&app, &snapshot);
    }

    Ok(output.suggestions)
}

#[tauri::command]
pub fn accept_voice_suggestion(
    app: AppHandle,
    state: State<'_, AppState>,
    target: DispatchTarget,
    verses: Vec<VerseRecord>,
) -> Result<PresentationState, String> {
    if target == DispatchTarget::Live {
        let verses_per_slide = state
            .voice
            .lock()
            .map(|v| v.settings().verses_per_slide)
            .unwrap_or(2);
        let chunks = crate::voice::auto_live::chunk_verses_into_slides(
            &verses,
            verses_per_slide,
            DispatchSource::Voice,
        );
        if !chunks.is_empty() {
            let snapshot = {
                let mut pres = state
                    .presentation
                    .lock()
                    .map_err(|_| "Presentation state lock poisoned".to_string())?;
                pres.apply_live_chunks(chunks);
                pres.clone()
            };
            if let Ok(db) = state.db.lock() {
                persist_live_ref(&db, snapshot.live.as_ref());
            }
            broadcast_state(&app, &snapshot);
            return Ok(snapshot);
        }
    }

    dispatch_slide(app, state, target, verses, Some(DispatchSource::Voice))
}

#[cfg(test)]
mod tests {
    use super::resolve_default_monitor_id;
    use crate::bible::db::VerseRecord;
    use crate::state::{
        DispatchSource, DispatchTarget, DisplaySlide, MonitorInfo, OutputState, PresentationState,
    };

    fn mock_monitors() -> Vec<MonitorInfo> {
        vec![
            MonitorInfo {
                id: "PRIMARY|0,0|1920x1080".to_string(),
                name: "Primary".to_string(),
                x: 0,
                y: 0,
                width: 1920,
                height: 1080,
                scale_factor: 1.0,
                is_primary: true,
            },
            MonitorInfo {
                id: "PROJECTOR|1920,0|1920x1080".to_string(),
                name: "Projector".to_string(),
                x: 1920,
                y: 0,
                width: 1920,
                height: 1080,
                scale_factor: 1.0,
                is_primary: false,
            },
        ]
    }

    #[test]
    fn monitor_selection_prefers_persisted_then_secondary_and_handles_disconnect() {
        let dual = mock_monitors();
        // No persisted monitor -> prefer secondary projector monitor
        assert_eq!(
            resolve_default_monitor_id(&dual, None).as_deref(),
            Some("PROJECTOR|1920,0|1920x1080")
        );

        // Persisted primary monitor -> honors user choice
        assert_eq!(
            resolve_default_monitor_id(&dual, Some("PRIMARY|0,0|1920x1080")).as_deref(),
            Some("PRIMARY|0,0|1920x1080")
        );

        // Projector unplugged -> degrades gracefully to primary monitor without panicking
        let single = vec![dual[0].clone()];
        assert_eq!(
            resolve_default_monitor_id(&single, Some("PROJECTOR|1920,0|1920x1080")).as_deref(),
            Some("PRIMARY|0,0|1920x1080")
        );

        // No monitors reported -> returns None safely
        assert_eq!(
            resolve_default_monitor_id(&[], Some("PROJECTOR|1920,0|1920x1080")),
            None
        );
    }

    #[test]
    fn ipc_state_payload_serializes_all_four_output_states_with_monotonic_revisions() {
        let mut state = PresentationState::default();
        let slide = DisplaySlide::from_verses(
            vec![VerseRecord {
                id: 1,
                translation: "KJV".to_string(),
                book_id: 43,
                book_name: "John".to_string(),
                chapter: 3,
                verse: 16,
                text: "For God so loved the world...".to_string(),
            }],
            DispatchSource::Manual,
        )
        .unwrap();

        state.apply_dispatch(DispatchTarget::Live, slide);
        let mut prev_rev = state.revision;

        for (mode, expected_wire) in [
            (OutputState::Live, "\"live\""),
            (OutputState::ClearText, "\"clearText\""),
            (OutputState::BlackScreen, "\"blackScreen\""),
            (OutputState::HoldLogo, "\"holdLogo\""),
        ] {
            state.set_output_state(mode);
            assert!(state.revision > prev_rev);
            prev_rev = state.revision;

            let json = serde_json::to_string(&state).expect("serialize IPC payload");
            assert!(
                json.contains(&format!("\"outputState\":{expected_wire}")),
                "expected {expected_wire} in payload: {json}"
            );
            assert!(json.contains("\"label\":\"John 3:16\""));
        }
    }
}
