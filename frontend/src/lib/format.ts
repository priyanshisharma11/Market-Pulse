import type { ModelKey, TimeframeKey } from "../types";

export const REGIME_COLORS: Record<string, string> = {
  Bullish: "#22c55e",
  Bearish: "#ef4444",
  "Weak / Bearish": "#f97316",
  Sideways: "#38bdf8",
  "High Volatility": "#a855f7",
  "Extreme Bearish": "#e11d48",
};

export const REGIME_BG: Record<string, string> = {
  Bullish: "rgba(34, 197, 94, 0.14)",
  Bearish: "rgba(239, 68, 68, 0.14)",
  "Weak / Bearish": "rgba(249, 115, 22, 0.14)",
  Sideways: "rgba(56, 189, 248, 0.14)",
  "High Volatility": "rgba(168, 85, 247, 0.14)",
  "Extreme Bearish": "rgba(225, 29, 72, 0.16)",
};

export const MODEL_LABELS: Record<ModelKey, string> = {
  hmm: "HMM",
  gmm: "GMM",
  kmeans: "K-Means",
};

export const FEATURE_LABELS: Record<string, string> = {
  daily_return: "Daily Return",
  volatility_20: "Volatility (20D)",
  momentum_20: "Momentum (20D)",
  price_sma20_ratio: "Price / SMA 20",
  rsi_14: "RSI (14)",
};

export function fmtPrice(value: number, digits = 2): string {
  return value.toLocaleString("en-IN", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

export function fmtPct(value: number, digits = 2, showSign = false): string {
  const pct = value * 100;
  const sign = showSign && pct > 0 ? "+" : "";
  return `${sign}${pct.toFixed(digits)}%`;
}

export function fmtDate(isoDate: string): string {
  const d = new Date(`${isoDate}T00:00:00`);
  if (Number.isNaN(d.getTime())) return isoDate;
  return d.toLocaleDateString("en-IN", {
    day: "2-digit",
    month: "short",
    year: "numeric",
  });
}

export function fmtShortDate(isoDate: string): string {
  const d = new Date(`${isoDate}T00:00:00`);
  if (Number.isNaN(d.getTime())) return isoDate;
  return d.toLocaleDateString("en-IN", {
    month: "short",
    year: "2-digit",
  });
}

export function getTimeframeStartIndex(dates: string[], timeframe: TimeframeKey): number {
  const n = dates.length;
  if (timeframe === "ALL" || n === 0) return 0;
  const lastDate = new Date(`${dates[n - 1]}T00:00:00`);
  const cutoff = new Date(lastDate);
  if (timeframe === "6M") cutoff.setMonth(cutoff.getMonth() - 6);
  else if (timeframe === "1Y") cutoff.setFullYear(cutoff.getFullYear() - 1);
  else if (timeframe === "3Y") cutoff.setFullYear(cutoff.getFullYear() - 3);
  else if (timeframe === "5Y") cutoff.setFullYear(cutoff.getFullYear() - 5);

  const cutoffIso = cutoff.toISOString().slice(0, 10);
  let lo = 0;
  let hi = n - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (dates[mid] < cutoffIso) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}
