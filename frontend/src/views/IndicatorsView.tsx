import { useMemo, useState } from "react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  FEATURE_LABELS,
  fmtPct,
  fmtShortDate,
  getTimeframeStartIndex,
} from "../lib/format";
import type { SummaryData, TimeframeKey, TimeseriesData } from "../types";

interface IndicatorsViewProps {
  summary: SummaryData;
  timeseries: TimeseriesData;
}

export function IndicatorsView({ summary, timeseries }: IndicatorsViewProps) {
  const [timeframe, setTimeframe] = useState<TimeframeKey>("3Y");

  const series = useMemo(() => {
    const start = getTimeframeStartIndex(timeseries.dates, timeframe);
    const step = Math.max(1, Math.floor((timeseries.dates.length - start) / 420));
    const rows = [];
    for (let i = start; i < timeseries.dates.length; i += step) {
      rows.push({
        date: timeseries.dates[i],
        dailyReturn: +(timeseries.dailyReturn[i] * 100).toFixed(3),
        volatility20: +(timeseries.volatility20[i] * 100).toFixed(2),
        momentum20: +(timeseries.momentum20[i] * 100).toFixed(2),
        rsi14: timeseries.rsi14[i],
        drawdown: +(timeseries.drawdown[i] * 100).toFixed(2),
      });
    }
    return rows;
  }, [timeseries, timeframe]);

  // Histogram of daily returns across full dataset
  const histogram = useMemo(() => {
    const bins = 28;
    const min = -0.05;
    const max = 0.05;
    const width = (max - min) / bins;
    const counts = new Array<number>(bins).fill(0);
    for (const r of timeseries.dailyReturn) {
      if (r < min) counts[0]++;
      else if (r >= max) counts[bins - 1]++;
      else {
        const idx = Math.min(bins - 1, Math.floor((r - min) / width));
        counts[idx]++;
      }
    }
    return counts.map((count, i) => {
      const center = (min + (i + 0.5) * width) * 100;
      return {
        bin: `${center >= 0 ? "+" : ""}${center.toFixed(1)}%`,
        center,
        count,
      };
    });
  }, [timeseries]);

  const { features, matrix } = summary.evaluation.correlation;

  return (
    <div className="space-y-5">
      {/* Header Controls */}
      <section className="card-static flex flex-wrap items-center justify-between gap-3 p-4 sm:px-5">
        <div>
          <h2 className="text-base font-semibold text-[var(--text)]">
            Engineered Financial Indicators &amp; EDA
          </h2>
          <p className="mt-0.5 text-xs text-[var(--text-muted)]">
            Five standardized features fed chronologically into K-Means, GMM, and Gaussian HMM
          </p>
        </div>
        <div className="inline-flex rounded-lg border border-[var(--border)] bg-[var(--bg-elevated)] p-0.5">
          {(["6M", "1Y", "3Y", "5Y", "ALL"] as TimeframeKey[]).map((tf) => (
            <button
              key={tf}
              type="button"
              onClick={() => setTimeframe(tf)}
              className={`rounded-md px-2.5 py-1 text-xs font-medium ${
                timeframe === tf
                  ? "bg-[var(--surface-hover)] text-[var(--text)]"
                  : "text-[var(--text-muted)]"
              }`}
            >
              {tf}
            </button>
          ))}
        </div>
      </section>

      {/* 2x2 Indicator Grid */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <section className="card-static p-4 sm:p-5">
          <h3 className="text-sm font-semibold text-[var(--text)]">20-Day Annualized Volatility</h3>
          <p className="mt-0.5 text-xs text-[var(--text-muted)]">
            Rolling σ(r) × √252 · historical mean {fmtPct(summary.snapshot.avgAnnualizedVol, 1)}
          </p>
          <div className="mt-3 h-[220px]">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={series} margin={{ top: 8, right: 12, left: -14, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--grid-line)" vertical={false} />
                <XAxis dataKey="date" tickFormatter={fmtShortDate} minTickGap={45} tick={{ fill: "var(--text-muted)", fontSize: 10 }} axisLine={false} tickLine={false} />
                <YAxis tickFormatter={(v) => `${v}%`} tick={{ fill: "var(--text-muted)", fontSize: 10 }} axisLine={false} tickLine={false} />
                <Tooltip formatter={(v: number) => [`${v.toFixed(2)}%`, "Volatility"]} labelFormatter={(d) => fmtShortDate(String(d))} />
                <ReferenceLine y={summary.snapshot.avgAnnualizedVol * 100} stroke="#a855f7" strokeDasharray="4 4" />
                <Area type="monotone" dataKey="volatility20" stroke="#a855f7" fill="#a855f7" fillOpacity={0.2} strokeWidth={1.6} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="card-static p-4 sm:p-5">
          <h3 className="text-sm font-semibold text-[var(--text)]">Relative Strength Index (RSI 14)</h3>
          <p className="mt-0.5 text-xs text-[var(--text-muted)]">
            Wilder&apos;s EWM momentum oscillator with 70 / 30 overbought-oversold bands
          </p>
          <div className="mt-3 h-[220px]">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={series} margin={{ top: 8, right: 12, left: -18, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--grid-line)" vertical={false} />
                <XAxis dataKey="date" tickFormatter={fmtShortDate} minTickGap={45} tick={{ fill: "var(--text-muted)", fontSize: 10 }} axisLine={false} tickLine={false} />
                <YAxis domain={[10, 90]} tick={{ fill: "var(--text-muted)", fontSize: 10 }} axisLine={false} tickLine={false} />
                <Tooltip formatter={(v: number) => [v.toFixed(1), "RSI 14"]} labelFormatter={(d) => fmtShortDate(String(d))} />
                <ReferenceLine y={70} stroke="#ef4444" strokeDasharray="3 3" />
                <ReferenceLine y={30} stroke="#22c55e" strokeDasharray="3 3" />
                <Line type="monotone" dataKey="rsi14" stroke="#f59e0b" dot={false} strokeWidth={1.6} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="card-static p-4 sm:p-5">
          <h3 className="text-sm font-semibold text-[var(--text)]">20-Day Price Momentum</h3>
          <p className="mt-0.5 text-xs text-[var(--text-muted)]">
            Trailing 20-trading-day percentage return (closeₜ / closeₜ₋₂₀ − 1)
          </p>
          <div className="mt-3 h-[220px]">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={series} margin={{ top: 8, right: 12, left: -14, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--grid-line)" vertical={false} />
                <XAxis dataKey="date" tickFormatter={fmtShortDate} minTickGap={45} tick={{ fill: "var(--text-muted)", fontSize: 10 }} axisLine={false} tickLine={false} />
                <YAxis tickFormatter={(v) => `${v}%`} tick={{ fill: "var(--text-muted)", fontSize: 10 }} axisLine={false} tickLine={false} />
                <Tooltip formatter={(v: number) => [`${v >= 0 ? "+" : ""}${v.toFixed(2)}%`, "Momentum"]} labelFormatter={(d) => fmtShortDate(String(d))} />
                <ReferenceLine y={0} stroke="var(--border-strong)" />
                <Area type="monotone" dataKey="momentum20" stroke="#38bdf8" fill="#38bdf8" fillOpacity={0.18} strokeWidth={1.5} />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="card-static p-4 sm:p-5">
          <h3 className="text-sm font-semibold text-[var(--text)]">Daily Return Distribution</h3>
          <p className="mt-0.5 text-xs text-[var(--text-muted)]">
            Empirical frequency histogram across all {summary.meta.totalObservations.toLocaleString()} sessions (±5% clipped tails)
          </p>
          <div className="mt-3 h-[220px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={histogram} margin={{ top: 8, right: 12, left: -16, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--grid-line)" vertical={false} />
                <XAxis dataKey="bin" minTickGap={22} tick={{ fill: "var(--text-muted)", fontSize: 10 }} axisLine={false} tickLine={false} />
                <YAxis tick={{ fill: "var(--text-muted)", fontSize: 10 }} axisLine={false} tickLine={false} />
                <Tooltip formatter={(v: number) => [`${v} days`, "Frequency"]} />
                <Bar dataKey="count" radius={[3, 3, 0, 0]}>
                  {histogram.map((h) => (
                    <Cell key={h.bin} fill={h.center >= 0 ? "#22c55e" : "#ef4444"} fillOpacity={0.82} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {/* Correlation Matrix + Methodology */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        <section className="card p-4 sm:p-5 xl:col-span-6">
          <h2 className="text-base font-semibold text-[var(--text)]">
            Feature Correlation Matrix (Pearson r)
          </h2>
          <p className="mt-0.5 text-xs text-[var(--text-muted)]">
            Notice strong collinearity among trend indicators (momentum, RSI, price/SMA20) vs low correlation with realized volatility
          </p>
          <div className="mt-4 overflow-x-auto">
            <table className="w-full border-separate border-spacing-1 text-xs">
              <thead>
                <tr>
                  <th className="p-1" />
                  {features.map((f) => (
                    <th key={f} className="p-1 text-center text-[10px] font-medium text-[var(--text-muted)]">
                      {FEATURE_LABELS[f]?.split(" ")[0] ?? f}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {features.map((rf, r) => (
                  <tr key={rf}>
                    <th className="whitespace-nowrap pr-2 text-left text-[11px] font-medium text-[var(--text-secondary)]">
                      {FEATURE_LABELS[rf] ?? rf}
                    </th>
                    {features.map((cf, c) => {
                      const val = matrix[r][c];
                      const abs = Math.abs(val);
                      const bg =
                        val >= 0
                          ? `rgba(56, 189, 248, ${0.08 + abs * 0.62})`
                          : `rgba(239, 68, 68, ${0.08 + abs * 0.62})`;
                      return (
                        <td
                          key={cf}
                          className="rounded-md p-2.5 text-center font-mono-num text-[11px] font-semibold"
                          style={{
                            backgroundColor: bg,
                            color: abs > 0.45 ? "#ffffff" : "var(--text-secondary)",
                          }}
                        >
                          {val.toFixed(2)}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>

        <section className="card p-4 sm:p-5 xl:col-span-6">
          <h2 className="text-base font-semibold text-[var(--text)]">
            Quantitative Pipeline Architecture
          </h2>
          <p className="mt-0.5 text-xs text-[var(--text-muted)]">
            Strict chronological validation to prevent look-ahead bias
          </p>
          <ol className="mt-4 space-y-2.5 text-xs">
            {[
              { step: "01", title: "Market Ingestion", desc: "Daily NIFTY 50 OHLCV history (2015–2026) cleaned and sorted chronologically." },
              { step: "02", title: "Feature Engineering", desc: "Computes daily returns, 20D annualized volatility, 20D momentum, Price/SMA20 ratio, and Wilder RSI(14)." },
              { step: "03", title: "80 / 20 Chronological Split", desc: "Scalers and models fit exclusively on the first 2,298 sessions (up to Aug 2024); evaluated on 575 unseen days." },
              { step: "04", title: "3 Unsupervised Regime Models", desc: "Compares hard clustering (K-Means), elliptical probabilistic mixtures (GMM), and sequential Gaussian HMM." },
              { step: "05", title: "Causal Filtering & Forecasting", desc: "Forward-algorithm posterior filtering feeds the live Markov chain transition matrix Aʰ simulator." },
            ].map((item) => (
              <li
                key={item.step}
                className="flex items-start gap-3 rounded-xl border border-[var(--border)] bg-[var(--bg-elevated)] p-3"
              >
                <span className="font-mono-num rounded-md bg-[var(--accent-soft)] px-2 py-0.5 text-[11px] font-semibold text-[var(--accent)]">
                  {item.step}
                </span>
                <div>
                  <div className="font-semibold text-[var(--text)]">{item.title}</div>
                  <div className="mt-0.5 text-[11px] text-[var(--text-muted)]">{item.desc}</div>
                </div>
              </li>
            ))}
          </ol>
        </section>
      </div>
    </div>
  );
}
