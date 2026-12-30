import type { ReactNode } from "react";

interface KpiCardProps {
  label: string;
  value: string;
  subtext?: string;
  delta?: string;
  deltaTone?: "positive" | "negative" | "neutral" | "accent";
  icon?: ReactNode;
  accentColor?: string;
}

export function KpiCard({
  label,
  value,
  subtext,
  delta,
  deltaTone = "neutral",
  icon,
  accentColor,
}: KpiCardProps) {
  const toneClass =
    deltaTone === "positive"
      ? "text-emerald-400"
      : deltaTone === "negative"
        ? "text-rose-400"
        : deltaTone === "accent"
          ? "text-sky-400"
          : "text-[var(--text-muted)]";

  return (
    <div className="card-static relative overflow-hidden p-4 transition-colors hover:border-[var(--border-strong)]">
      {accentColor && (
        <div
          className="pointer-events-none absolute inset-x-0 top-0 h-[2px] opacity-80"
          style={{ background: accentColor }}
        />
      )}
      <div className="flex items-start justify-between gap-2">
        <span className="text-[11px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
          {label}
        </span>
        {icon && <span className="text-[var(--text-muted)] opacity-80">{icon}</span>}
      </div>
      <div className="mt-2 flex flex-wrap items-baseline gap-x-2 gap-y-0.5">
        <span className="font-mono-num text-xl font-semibold leading-tight tracking-tight text-[var(--text)] sm:text-[22px]">
          {value}
        </span>
        {delta && (
          <span className={`font-mono-num text-xs font-medium whitespace-nowrap ${toneClass}`}>
            {delta}
          </span>
        )}
      </div>
      {subtext && <p className="mt-1.5 text-xs text-[var(--text-muted)]">{subtext}</p>}
    </div>
  );
}
