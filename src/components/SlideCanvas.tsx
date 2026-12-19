import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";

import type {
  DisplayLanguage,
  DisplaySlide,
  OutputState,
} from "../types/presentation";
import { AudireMark } from "./AudireMark";

interface SlideCanvasProps {
  slide: DisplaySlide | null;
  mode: OutputState;
  displayLanguage?: DisplayLanguage;
  translatedTexts?: Record<string, string>;
  isPreview?: boolean;
}

const DISPLAY_LANG_LABELS: Record<DisplayLanguage, string> = {
  en: "",
  tl: "TAGALOG",
  hil: "HILIGAYNON",
};

/**
 * Pure presentation canvas shared by the frameless Output Window and Operator stage monitors.
 * Auto-scales verse typography based on both character count and live viewport dimensions so
 * text never clips or overflows across short or long passages.
 */
export function SlideCanvas({
  slide,
  mode,
  displayLanguage = "en",
  translatedTexts,
  isPreview = false,
}: SlideCanvasProps) {
  const frameRef = useRef<HTMLDivElement | null>(null);
  const bodyBoxRef = useRef<HTMLDivElement | null>(null);
  const textRef = useRef<HTMLDivElement | null>(null);

  const [viewport, setViewport] = useState({ width: 0, height: 0 });
  const [fontSizePx, setFontSizePx] = useState<number>(isPreview ? 18 : 54);

  const resolvedVerses = useMemo(() => {
    if (!slide) return [];
    return slide.verses.map((v) => {
      const translated =
        displayLanguage !== "en" ? translatedTexts?.[String(v.id)] : undefined;
      return {
        ...v,
        displayText: translated && translated.trim() ? translated : v.text,
      };
    });
  }, [slide, displayLanguage, translatedTexts]);

  const verseContentKey = useMemo(() => {
    if (resolvedVerses.length === 0) return "";
    return resolvedVerses.map((v) => `${v.verse}:${v.displayText}`).join("|");
  }, [resolvedVerses]);

  const totalChars = useMemo(() => {
    return resolvedVerses.reduce((sum, v) => sum + v.displayText.length + 4, 0);
  }, [resolvedVerses]);

  useEffect(() => {
    const el = frameRef.current;
    if (!el) return;

    const update = () => {
      const rect = el.getBoundingClientRect();
      setViewport({ width: rect.width, height: rect.height });
    };

    update();
    const observer = new ResizeObserver(update);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  useLayoutEffect(() => {
    const box = bodyBoxRef.current;
    const textEl = textRef.current;
    if (!box || !textEl || !slide || mode !== "live") return;
    if (viewport.width <= 0 || viewport.height <= 0) return;

    const maxFont = Math.max(12, Math.floor(viewport.height * 0.14));
    const minFont = Math.max(8, Math.floor(viewport.height * 0.024));

    // Character-count heuristic seed before exact DOM binary-search fit.
    const area = box.clientWidth * box.clientHeight;
    const densityEstimate =
      totalChars > 0 ? Math.sqrt(area / (totalChars * 1.45)) : maxFont;
    const upperBound = Math.max(
      minFont,
      Math.min(maxFont, Math.ceil(densityEstimate * 1.6)),
    );

    let low = minFont;
    let high = upperBound;
    let best = minFont;

    while (low <= high) {
      const mid = Math.floor((low + high) / 2);
      textEl.style.fontSize = `${mid}px`;
      const fitsHeight = textEl.scrollHeight <= box.clientHeight;
      const fitsWidth = textEl.scrollWidth <= box.clientWidth + 1;
      if (fitsHeight && fitsWidth) {
        best = mid;
        low = mid + 1;
      } else {
        high = mid - 1;
      }
    }

    textEl.style.fontSize = `${best}px`;
    setFontSizePx(best);
  }, [slide, mode, verseContentKey, totalChars, viewport.width, viewport.height]);

  const refFontSize = Math.max(
    isPreview ? 9 : 16,
    Math.min(Math.round(viewport.height * 0.042), Math.round(fontSizePx * 0.56)),
  );

  if (mode === "blackScreen") {
    return <div ref={frameRef} className="slide-canvas slide-canvas--black" />;
  }

  if (mode === "clearText") {
    return <div ref={frameRef} className="slide-canvas slide-canvas--clear" />;
  }

  if (mode === "holdLogo" || !slide) {
    return (
      <div ref={frameRef} className="slide-canvas slide-canvas--hold">
        <div className="hold-mark">
          <AudireMark
            size={isPreview ? 24 : 44}
            className="hold-mark__emblem"
          />
          <div className="hold-mark__title">AUDIRE</div>
          {!isPreview && (
            <div className="hold-mark__sub">STANDBY · READY FOR SCRIPTURE</div>
          )}
        </div>
      </div>
    );
  }

  const showVerseNumbers = slide.verses.length > 1;

  return (
    <div ref={frameRef} className="slide-canvas slide-canvas--live">
      <div className="slide-canvas__inner">
        <div ref={bodyBoxRef} className="slide-canvas__body-box">
          <div
            ref={textRef}
            className="slide-canvas__text"
            style={{ fontSize: `${fontSizePx}px` }}
          >
            {resolvedVerses.map((v, idx) => (
              <span key={v.id} className="slide-canvas__verse">
                {showVerseNumbers && (
                  <sup className="slide-canvas__verse-num">{v.verse}</sup>
                )}
                {v.displayText}
                {idx < resolvedVerses.length - 1 ? " " : ""}
              </span>
            ))}
          </div>
        </div>
        <div
          className="slide-canvas__footer"
          style={{ fontSize: `${refFontSize}px` }}
        >
          <span className="slide-canvas__ref">{slide.label}</span>
          <span className="slide-canvas__translation">
            {displayLanguage !== "en"
              ? `${slide.reference.translation} · ${DISPLAY_LANG_LABELS[displayLanguage]}`
              : slide.reference.translation}
          </span>
        </div>
      </div>
    </div>
  );
}
