import { useMemo, useState } from "react";
import {
  Activity,
  BarChart3,
  CalendarClock,
  Layers,
  ShieldAlert,
  TrendingUp,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { KpiCard } from "../components/KpiCard";
import { PriceRegimeChart } from "../components/PriceRegimeChart";
import { RegimeBadge } from "../components/RegimeBadge";
import {
  fmtDate,
  fmtPct,
  fmtPrice,
  MODEL_LABELS,
  REGIME_COLORS,
} from "../lib/format";
import type {
  AnnualDataItem,
  ModelKey,
  SummaryData,
  TimeframeKey,
  TimeseriesData,
} from "../types";

interface OverviewViewProps {
  summary: SummaryData;
  timeseries: TimeseriesData;
  annual: AnnualDataItem[];
  theme: "dark" | "light";
  onNavigateForecast: () => void;
}

const TIMEFRAMES: TimeframeKey[] = ["6M", "1Y", "3Y", "5Y", "ALL"];
const MODELS: ModelKey[] = ["hmm", "gmm", "kmeans"];

export function OverviewView({
  summary,
  timeseries,
  annual,
  theme,
  onNavigateForecast,
}: OverviewViewProps) {
  const [model, setModel] = useState<ModelKey>("hmm");
  const [timeframe, setTimeframe] = useState<TimeframeKey>("5Y");
  const [showSma20, setShowSma20] = useState(true);
  const [showSma50, setShowSma50] = useState(false);
  const [showSplit, setShowSplit] = useState(true);
  const [showDrawdown, setShowDrawdown] = useState(true);
  const [highlightDate, setHighlightDate] = useState<string | null>(null);

  const { snapshot, meta, forecast, events } = summary;
  const activeLabels = summary.models[model].labels;

  const nextDay = forecast.horizons[0];
  const nextDaySorted = useMemo(() => {
    return Object.entries(nextDay.probabilities)
      .map(([regime, prob]) => ({ regime, prob }))
      .sort((a, b) => b.prob - a.prob);
  }, [nextDay]);

  const regimeShareData = useMemo(() => {
    return summary.models[model].profiles.map((p) => ({
      name: p.regime,
      share: +(p.share * 100).toFixed(1),
      count: p.count,
      color: REGIME_COLORS[p.regime] ?? "#94a3b8",
    }));
  }, [summary, model]);

  const handleEventClick = (date: string) => {
    setHighlightDate((prev) => (prev === date ? null : date));
    if (timeframe !== "ALL") {
      setTimeframe("ALL");
    }
  };

  return (
    <div className="space-y-5">
      {/* KPI Row */}
      <section aria-label="Key market indicators" className="grid grid-cols-1 gap-3.5 sm:grid-cols-2 xl:grid-cols-5">
        <KpiCard
          label="NIFTY 50 Close"
          value={fmtPrice(snapshot.close)}
          delta={fmtPct(snapshot.dailyReturn, 2, true)}
          deltaTone={snapshot.dailyReturn >= 0 ? "positive" : "negative"}
          subtext={`As of ${fmtDate(snapshot.date)} · ${fmtPct(snapshot.totalReturn, 0, true)} total`}
          icon={<TrendingUp className="h-4 w-4" />}
          accentColor="#38bdf8"
        />
        <KpiCard
          label="Active HMM Regime"
          value={snapshot.hmmRegime}
          delta={`${(snapshot.hmmConfidence * 100).toFixed(1)}%`}
          deltaTone={
            snapshot.hmmRegime === "Bullish"
              ? "positive"
              : snapshot.hmmRegime === "Bearish"
                ? "negative"
                : "accent"
          }
          subtext={`${snapshot.currentStreakDays}-day streak · Exp. ${summary.models.hmm.expectedDurations[snapshot.hmmRegime]}d`}
          icon={<Layers className="h-4 w-4" />}
          accentColor={REGIME_COLORS[snapshot.hmmRegime]}
        />
        <KpiCard
          label="Volatility (20D Ann.)"
          value={fmtPct(snapshot.volatility20, 1)}
          delta={`avg ${fmtPct(snapshot.avgAnnualizedVol, 1)}`}
          deltaTone="neutral"
          subtext={`Max drawdown ${fmtPct(snapshot.maxDrawdown, 1)} (${snapshot.maxDrawdownDate.slice(0, 4)})`}
          icon={<Activity className="h-4 w-4" />}
          accentColor="#a855f7"
        />
        <KpiCard
          label="Momentum & RSI (14)"
          value={snapshot.rsi14.toFixed(1)}
          delta={fmtPct(snapshot.momentum20, 2, true)}
          deltaTone={snapshot.momentum20 >= 0 ? "positive" : "negative"}
          subtext={`SMA20 ${fmtPrice(snapshot.sma20, 0)} · SMA50 ${fmtPrice(snapshot.sma50, 0)}`}
          icon={<BarChart3 className="h-4 w-4" />}
          accentColor="#f59e0b"
        />
        <KpiCard
          label="Next-Day Lead State"
          value={nextDaySorted[0].regime}
          delta={fmtPct(nextDaySorted[0].prob, 1)}
          deltaTone={nextDaySorted[0].regime === "Bullish" ? "positive" : "negative"}
          subtext={`20D Bullish ${fmtPct(forecast.horizons[2]?.probabilities.Bullish ?? 0, 1)} · Bearish ${fmtPct(forecast.horizons[2]?.probabilities.Bearish ?? 0, 1)}`}
          icon={<CalendarClock className="h-4 w-4" />}
          accentColor={REGIME_COLORS[nextDaySorted[0].regime]}
        />
      </section>

      {/* Main Chart + Side Snapshot */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        <section className="card-static p-4 sm:p-5 xl:col-span-8">
          <div className="flex flex-col gap-3 border-b border-[var(--border)] pb-4 lg:flex-row lg:items-center lg:justify-between">
            <div>
              <h2 className="text-base font-semibold text-[var(--text)]">
                NIFTY 50 Price &amp; {MODEL_LABELS[model]} Regime Timeline
              </h2>
              <p className="mt-0.5 text-xs text-[var(--text-muted)]">
                {meta.totalObservations.toLocaleString()} trading days ({fmtDate(meta.startDate)} – {fmtDate(meta.endDate)}) · Hover to inspect daily indicators
              </p>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <div className="inline-flex rounded-lg border border-[var(--border)] bg-[var(--bg-elevated)] p-0.5">
                {MODELS.map((m) => (
                  <button
                    key={m}
                    type="button"
                    onClick={() => setModel(m)}
                    className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                      model === m
                        ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                        : "text-[var(--text-muted)] hover:text-[var(--text)]"
                    }`}
                  >
                    {MODEL_LABELS[m]}
                  </button>
                ))}
              </div>
              <div className="inline-flex rounded-lg border border-[var(--border)] bg-[var(--bg-elevated)] p-0.5">
                {TIMEFRAMES.map((tf) => (
                  <button
                    key={tf}
                    type="button"
                    onClick={() => {
                      setTimeframe(tf);
                      if (tf !== "ALL") setHighlightDate(null);
                    }}
                    className={`rounded-md px-2 py-1 text-xs font-medium transition-colors ${
                      timeframe === tf
                        ? "bg-[var(--surface-hover)] text-[var(--text)]"
                        : "text-[var(--text-muted)] hover:text-[var(--text)]"
                    }`}
                  >
                    {tf}
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* Overlays & Legend */}
          <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-3 text-[11px]">
              {activeLabels.map((lbl) => (
                <span key={lbl} className="inline-flex items-center gap-1.5 text-[var(--text-secondary)]">
                  <span
                    className="h-2 w-2 rounded-full"
                    style={{ backgroundColor: REGIME_COLORS[lbl] ?? "#94a3b8" }}
                  />
                  {lbl}
                </span>
              ))}
            </div>
            <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
              {[
                { label: "SMA 20", active: showSma20, toggle: () => setShowSma20((v) => !v) },
                { label: "SMA 50", active: showSma50, toggle: () => setShowSma50((v) => !v) },
                { label: "Test Split", active: showSplit, toggle: () => setShowSplit((v) => !v) },
                { label: "Drawdown", active: showDrawdown, toggle: () => setShowDrawdown((v) => !v) },
              ].map((opt) => (
                <button
                  key={opt.label}
                  type="button"
                  onClick={opt.toggle}
                  className={`rounded-md border px-2 py-0.5 transition-colors ${
                    opt.active
                      ? "border-[var(--accent)]/50 bg-[var(--accent-soft)] text-[var(--accent)]"
                      : "border-[var(--border)] text-[var(--text-muted)] hover:text-[var(--text)]"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          <div className="mt-3">
            <PriceRegimeChart
              data={timeseries}
              summary={summary}
              model={model}
              timeframe={timeframe}
              showSma20={showSma20}
              showSma50={showSma50}
              showSplit={showSplit}
              showDrawdown={showDrawdown}
              highlightDate={highlightDate}
              events={events}
              theme={theme}
            />
          </div>

          {/* Clickable Stress Event Chips */}
          <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-[var(--border)] pt-3">
            <span className="inline-flex items-center gap-1 text-[11px] font-medium text-[var(--text-muted)]">
              <ShieldAlert className="h-3.5 w-3.5" /> Jump to event:
            </span>
            {events.map((ev) => (
              <button
                key={ev.label}
                type="button"
                onClick={() => handleEventClick(ev.date)}
                className={`rounded-full border px-2.5 py-0.5 text-[11px] transition-colors ${
                  highlightDate === ev.date
                    ? "border-amber-400/70 bg-amber-400/15 text-amber-300"
                    : "border-[var(--border)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:border-[var(--border-strong)]"
                }`}
              >
                {ev.label}
              </button>
            ))}
          </div>
        </section>

        {/* Right Side Column */}
        <aside className="flex flex-col gap-5 xl:col-span-4">
          {/* Next-Day HMM Probability Forecast */}
          <section className="card-static p-4 sm:p-5">
            <div className="flex items-start justify-between">
              <div>
                <h2 className="text-sm font-semibold text-[var(--text)]">
                  Next-Day Regime Forecast
                </h2>
                <p className="mt-0.5 text-xs text-[var(--text-muted)]">
                  Markov projection π(t+1) = π(t) · A
                </p>
              </div>
              <button
                type="button"
                onClick={onNavigateForecast}
                className="rounded-lg border border-[var(--border)] px-2.5 py-1 text-[11px] font-medium text-[var(--accent)] hover:bg-[var(--accent-soft)]"
              >
                Simulator →
              </button>
            </div>

            <div className="mt-4 space-y-3">
              {nextDaySorted.map((item) => (
                <div key={item.regime}>
                  <div className="mb-1 flex items-center justify-between text-xs">
                    <span className="flex items-center gap-2 text-[var(--text-secondary)]">
                      <span
                        className="h-2 w-2 rounded-full"
                        style={{ backgroundColor: REGIME_COLORS[item.regime] }}
                      />
                      {item.regime}
                    </span>
                    <span className="font-mono-num font-semibold text-[var(--text)]">
                      {fmtPct(item.prob, 2)}
                    </span>
                  </div>
                  <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--bg-elevated)]">
                    <div
                      className="h-full rounded-full transition-all duration-500"
                      style={{
                        width: `${Math.max(item.prob * 100, 0.8)}%`,
                        backgroundColor: REGIME_COLORS[item.regime],
                      }}
                    />
                  </div>
                </div>
              ))}
            </div>
          </section>

          {/* Latest Cross-Model Consensus */}
          <section className="card-static p-4 sm:p-5">
            <h2 className="text-sm font-semibold text-[var(--text)]">
              Cross-Model Consensus
            </h2>
            <p className="mt-0.5 text-xs text-[var(--text-muted)]">
              Latest reading across all 3 unsupervised models ({fmtDate(snapshot.date)})
            </p>
            <div className="mt-4 divide-y divide-[var(--border)]">
              <div className="flex items-center justify-between py-2.5">
                <div>
                  <div className="text-xs font-medium text-[var(--text)]">Gaussian HMM</div>
                  <div className="text-[11px] text-[var(--text-muted)]">Temporal sequence model</div>
                </div>
                <RegimeBadge regime={snapshot.hmmRegime} confidence={snapshot.hmmConfidence} />
              </div>
              <div className="flex items-center justify-between py-2.5">
                <div>
                  <div className="text-xs font-medium text-[var(--text)]">Gaussian Mixture</div>
                  <div className="text-[11px] text-[var(--text-muted)]">Soft probabilistic clustering</div>
                </div>
                <RegimeBadge regime={snapshot.gmmRegime} confidence={snapshot.gmmConfidence} />
              </div>
              <div className="flex items-center justify-between py-2.5">
                <div>
                  <div className="text-xs font-medium text-[var(--text)]">K-Means</div>
                  <div className="text-[11px] text-[var(--text-muted)]">Hard centroid partitioning</div>
                </div>
                <RegimeBadge regime={snapshot.kmeansRegime} />
              </div>
            </div>
          </section>

          {/* Regime Share Mini Bar */}
          <section className="card-static p-4 sm:p-5">
            <h2 className="text-sm font-semibold text-[var(--text)]">
              Historical Time in Regime ({MODEL_LABELS[model]})
            </h2>
            <div className="mt-3 h-[145px]">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={regimeShareData} layout="vertical" margin={{ left: 10, right: 16 }}>
                  <XAxis
                    type="number"
                    domain={[0, 100]}
                    tickFormatter={(v) => `${v}%`}
                    tick={{ fill: "var(--text-muted)", fontSize: 10 }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <YAxis
                    type="category"
                    dataKey="name"
                    width={96}
                    tick={{ fill: "var(--text-secondary)", fontSize: 11 }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip
                    formatter={(val: number, _k, entry) => [
                      `${val}% (${entry.payload.count} days)`,
                      "Share",
                    ]}
                    cursor={{ fill: "var(--surface-subtle)" }}
                  />
                  <Bar dataKey="share" radius={[0, 6, 6, 0]} barSize={16}>
                    {regimeShareData.map((entry) => (
                      <Cell key={entry.name} fill={entry.color} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </section>
        </aside>
      </div>

      {/* Bottom Row: Annual Regime Composition + Event Cards */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        <section className="card p-4 sm:p-5 xl:col-span-7">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-[var(--text)]">
                Annual Regime Composition (HMM)
              </h2>
              <p className="mt-0.5 text-xs text-[var(--text-muted)]">
                Trading days classified per regime each calendar year
              </p>
            </div>
            <div className="flex items-center gap-3 text-[11px] text-[var(--text-muted)]">
              <span>CAGR <strong className="font-mono-num text-emerald-400">{fmtPct(snapshot.cagr, 2)}</strong></span>
              <span>ATH <strong className="font-mono-num text-[var(--text)]">{fmtPrice(snapshot.allTimeHigh, 0)}</strong></span>
            </div>
          </div>

          <div className="mt-4 h-[260px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={annual.map((a) => ({
                  year: a.year,
                  returnPct: a.return,
                  ...a.regimeCounts,
                }))}
                margin={{ top: 8, right: 12, left: -12, bottom: 0 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="var(--grid-line)" vertical={false} />
                <XAxis
                  dataKey="year"
                  tick={{ fill: "var(--text-muted)", fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                />
                <YAxis
                  tick={{ fill: "var(--text-muted)", fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  cursor={{ fill: "var(--surface-subtle)" }}
                  labelFormatter={(label) => {
                    const row = annual.find((a) => a.year === String(label));
                    return row
                      ? `${label} · Return ${fmtPct(row.return, 1, true)} · Avg Vol ${fmtPct(row.avgVolatility, 1)}`
                      : String(label);
                  }}
                />
                {summary.models.hmm.labels.map((lbl) => (
                  <Bar key={lbl} dataKey={lbl} stackId="r" fill={REGIME_COLORS[lbl]} />
                ))}
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="card p-4 sm:p-5 xl:col-span-5">
          <h2 className="text-base font-semibold text-[var(--text)]">
            Notable Market Episodes
          </h2>
          <p className="mt-0.5 text-xs text-[var(--text-muted)]">
            High-volatility shocks and cycle peaks captured in the dataset
          </p>
          <div className="mt-3 space-y-2.5">
            {events.map((ev) => (
              <button
                key={ev.label}
                type="button"
                onClick={() => handleEventClick(ev.date)}
                className={`w-full rounded-xl border p-3 text-left transition-colors ${
                  highlightDate === ev.date
                    ? "border-amber-400/60 bg-amber-400/10"
                    : "border-[var(--border)] bg-[var(--bg-elevated)] hover:border-[var(--border-strong)]"
                }`}
              >
                <div className="flex items-start justify-between gap-2">
                  <div>
                    <div className="text-xs font-semibold text-[var(--text)]">{ev.label}</div>
                    <div className="mt-0.5 text-[11px] text-[var(--text-muted)]">
                      {fmtDate(ev.date)} · Close {fmtPrice(ev.close, 0)} · Vol {fmtPct(ev.volatility20, 1)}
                    </div>
                  </div>
                  <RegimeBadge regime={ev.regime} />
                </div>
                <p className="mt-1.5 text-[11px] leading-relaxed text-[var(--text-secondary)]">
                  {ev.description}
                </p>
              </button>
            ))}
          </div>
        </section>
      </div>
    </div>
  );
}
