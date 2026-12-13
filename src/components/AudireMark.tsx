interface AudireMarkProps {
  size?: number;
  className?: string;
}

/**
 * Minimal geometric Audire emblem: precision hairline frame enclosing
 * three balanced acoustic bars representing live voice-to-scripture listening.
 */
export function AudireMark({ size = 20, className }: AudireMarkProps) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 24 24"
      fill="none"
      className={className}
      aria-hidden="true"
    >
      <rect
        x="2.25"
        y="2.25"
        width="19.5"
        height="19.5"
        rx="4.5"
        stroke="currentColor"
        strokeWidth="1.5"
      />
      <rect x="7.25" y="9" width="2" height="6" rx="1" fill="currentColor" />
      <rect x="11" y="6" width="2" height="12" rx="1" fill="currentColor" />
      <rect x="14.75" y="9" width="2" height="6" rx="1" fill="currentColor" />
    </svg>
  );
}
