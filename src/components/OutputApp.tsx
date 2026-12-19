import { useEffect, useRef, useState } from "react";

import {
  getPresentationState,
  setOutputVisible,
  subscribePresentationState,
} from "../lib/ipc";
import type { PresentationState } from "../types/presentation";
import { SlideCanvas } from "./SlideCanvas";

export function OutputApp() {
  const [state, setState] = useState<PresentationState | null>(null);
  const lastRevisionRef = useRef<number>(0);

  useEffect(() => {
    let active = true;
    let unlisten: (() => void) | null = null;

    const applySnapshot = (next: PresentationState) => {
      if (!active) return;
      if (next.revision < lastRevisionRef.current) return;
      lastRevisionRef.current = next.revision;
      setState(next);
    };

    getPresentationState()
      .then(applySnapshot)
      .catch(() => {
        // Keep hold state if backend is not yet ready.
      });

    subscribePresentationState(applySnapshot)
      .then((fn) => {
        if (!active) {
          fn();
        } else {
          unlisten = fn;
        }
      })
      .catch(() => {
        // No-op outside Tauri runtime.
      });

    return () => {
      active = false;
      if (unlisten) unlisten();
    };
  }, []);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        event.preventDefault();
        void setOutputVisible(false);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  return (
    <main className="output-root">
      <SlideCanvas
        slide={state?.live ?? null}
        mode={state?.outputState ?? "holdLogo"}
        displayLanguage={state?.displayLanguage ?? "en"}
        translatedTexts={state?.translatedTexts}
      />
    </main>
  );
}
