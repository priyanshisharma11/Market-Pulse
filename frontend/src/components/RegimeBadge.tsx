import { REGIME_BG, REGIME_COLORS } from "../lib/format";

interface RegimeBadgeProps {
  regime: string;
  confidence?: number;
  size?: "sm" | "md";
}

export function RegimeBadge({ regime, confidence, size = "sm" }: RegimeBadgeProps) {
  const color = REGIME_COLORS[regime] ?? "#94a3b8";
  const bg = REGIME_BG[regime] ?? "rgba(148, 163, 184, 0.14)";

  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full font-medium whitespace-nowrap ${
        size === "md" ? "px-3 py-1 text-xs" : "px-2.5 py-0.5 text-[11px]"
      }`}
      style={{
        color,
        backgroundColor: bg,
        border: `1px solid ${color}33`,
      }}
    >
      <span
        className={`rounded-full shrink-0 ${size === "md" ? "h-2 w-2" : "h-1.5 w-1.5"}`}
        style={{ backgroundColor: color }}
      />
      <span>{regime}</span>
      {confidence !== undefined && (
        <span className="font-mono-num opacity-85">{(confidence * 100).toFixed(1)}%</span>
      )}
    </span>
  );
}
