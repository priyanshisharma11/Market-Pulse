import { useMemo, useState } from "react";
import { RotateCcw, Sliders } from "lucide-react";
import {
  Area,
  AreaChart,
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { fmtPct, fmtShortDate, getTimeframeStartIndex, REGIME_COLORS } from "../lib/format";
import { getDistributionAtHorizon, normalizeVector, propagateDistribution } from "../lib/markov";
import type { SummaryData, TimeframeKey, TimeseriesData } from "../types";

interface ForecastViewProps {
  summary: SummaryData;
  timeseries: TimeseriesData;
}

type MatrixMode = "probability" | "counts";
type PresetKey = "latest" | "0" | "1" | "2" | "3" | "custom";

export function ForecastView({ summary, timeseries }: ForecastViewProps) {
  const { labels, transitionMatrix, observedTransitionCounts, stationaryDistribution, expectedDurations, runLengths } =
    summary.models.hmm;

  const latestVector = useMemo(
    () => labels.map((l) => summary.snapshot.currentProbabilities[l] ?? 0),
    [labels, summary]
  );

  const [matrixMode, setMatrixMode] = useState<MatrixMode>("probability");
  const [preset, setPreset] = useState<PresetKey>("latest");
  const [customVec, setCustomVec] = useState<number[]>(latestVector);
  const [horizon, setHorizon] = useState<number>(20);
  const [probTimeframe, setProbTimeframe] = useState<TimeframeKey>("3Y");

  const activeInitial = useMemo(() => {
    if (preset === "latest") return latestVector;
    if (preset === "custom") return normalizeVector(customVec);
    const idx = Number(preset);
    return labels.map((_, i) => (i === idx ? 1 : 0));
  }, [preset, latestVector, customVec, labels]);

  const curveData = useMemo(
    () => propagateDistribution(activeInitial, transitionMatrix, 60, labels),
    [activeInitial, transitionMatrix, labels]
  );

  const targetDist = useMemo(
    () => getDistributionAtHorizon(activeInitial, transitionMatrix, horizon),
    [activeInitial, transitionMatrix, horizon]
  );

  const probHistoryData = useMemo(() => {
    const start = getTimeframeStartIndex(timeseries.dates, probTimeframe);
    const step = Math.max(1, Math.floor((timeseries.dates.length - start) / 480));
    const rows = [];
    for (let i = start; i < timeseries.dates.length; i += step) {
      const entry: Record<string, string | number> = {
        date: timeseries.dates[i],
      };
      labels.forEach((lbl, s) => {
        entry[lbl] = +(timeseries.hmmProb[s][i] * 100).toFixed(2);
      });
      rows.push(entry);
    }
    return rows;
  }, [timeseries, probTimeframe, labels]);

  const handleSliderChange = (index: number, value: number) => {
    const next = [...(preset === "custom" ? customVec : activeInitial)];
    next[index] = value;
    setPreset("custom");
    setCustomVec(next);
  };

  return (
    <div className="space-y-5">
      {/* Top Grid: Interactive Simulator + Matrix */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        {/* Simulator Controls & Convergence Chart */}
        <section className="card-static p-4 sm:p-5 xl:col-span-7">
          <div className="flex flex-wrap items-start justify-between gap-3 border-b border-[var(--border)] pb-4">
            <div>
              <h2 className="flex items-center gap-2 text-base font-semibold text-[var(--text)]">
                <Sliders className="h-4 w-4 text-[var(--accent)]" />
                Markov Chain Horizon Simulator
              </h2>
              <p className="mt-0.5 text-xs text-[var(--text-muted)]">
                Live computation of π(t + h) = π(t) · Aʰ across up to 60 trading days
              </p>
            </div>
            <button
              type="button"
              onClick={() => {
                setPreset("latest");
                setCustomVec(latestVector);
                setHorizon(20);
              }}
              className="inline-flex items-center gap-1.5 rounded-lg border border-[var(--border)] px-2.5 py-1 text-xs text-[var(--text-secondary)] hover:bg-[var(--surface-hover)]"
            >
              <RotateCcw className="h-3.5 w-3.5" /> Reset
            </button>
          </div>

          {/* Starting State Presets */}
          <div className="mt-4">
            <div className="mb-2 text-[11px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
              Initial State Distribution π(t)
            </div>
            <div className="flex flex-wrap gap-1.5">
              {[
                { key: "latest" as PresetKey, label: `Latest (${summary.snapshot.date})` },
                ...labels.map((l, i) => ({ key: String(i) as PresetKey, label: `100% ${l}` })),
              ].map((opt) => (
                <button
                  key={opt.key}
                  type="button"
                  onClick={() => setPreset(opt.key)}
                  className={`rounded-lg border px-2.5 py-1 text-xs font-medium transition-colors ${
                    preset === opt.key
                      ? "border-[var(--accent)]/60 bg-[var(--accent-soft)] text-[var(--accent)]"
                      : "border-[var(--border)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:border-[var(--border-strong)]"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>

          {/* Custom state probability sliders */}
          <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
            {labels.map((lbl, idx) => (
              <div
                key={lbl}
                className="rounded-xl border border-[var(--border)] bg-[var(--bg-elevated)] p-3"
              >
                <div className="mb-1.5 flex items-center justify-between text-xs">
                  <span className="flex items-center gap-1.5 font-medium text-[var(--text-secondary)]">
                    <span
                      className="h-2 w-2 rounded-full"
                      style={{ backgroundColor: REGIME_COLORS[lbl] }}
                    />
                    {lbl}
                  </span>
                  <span className="font-mono-num text-[var(--text)]">
                    {fmtPct(activeInitial[idx], 1)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={100}
                  step={1}
                  value={Math.round(activeInitial[idx] * 100)}
                  onChange={(e) => handleSliderChange(idx, Number(e.target.value) / 100)}
                  className="mp-slider"
                  aria-label={`Initial probability for ${lbl}`}
                />
              </div>
            ))}
          </div>

          {/* Horizon slider */}
          <div className="mt-4 rounded-xl border border-[var(--border)] bg-[var(--bg-elevated)] p-3.5">
            <div className="mb-2 flex items-center justify-between text-xs">
              <span className="font-medium text-[var(--text-secondary)]">
                Forecast Horizon (trading days ahead)
              </span>
              <span className="font-mono-num rounded-md bg-[var(--accent-soft)] px-2 py-0.5 font-semibold text-[var(--accent)]">
                h = {horizon} {horizon === 1 ? "day" : "days"}
              </span>
            </div>
            <input
              type="range"
              min={1}
              max={60}
              step={1}
              value={horizon}
              onChange={(e) => setHorizon(Number(e.target.value))}
              className="mp-slider"
              aria-label="Forecast horizon in trading days"
            />
            <div className="mt-1.5 flex justify-between text-[10px] font-mono-num text-[var(--text-muted)]">
              <span>1D</span>
              <span>15D</span>
              <span>30D</span>
              <span>45D</span>
              <span>60D</span>
            </div>
          </div>

          {/* Convergence Line Chart */}
          <div className="mt-4 h-[250px]">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={curveData} margin={{ top: 10, right: 16, left: -12, bottom: 4 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--grid-line)" vertical={false} />
                <XAxis
                  dataKey="day"
                  tickFormatter={(d) => `${d}d`}
                  tick={{ fill: "var(--text-muted)", fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                />
                <YAxis
                  domain={[0, 1]}
                  tickFormatter={(v) => `${Math.round(v * 100)}%`}
                  tick={{ fill: "var(--text-muted)", fontSize: 11 }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  labelFormatter={(d) => `Day +${d} trading days`}
                  formatter={(val: number, name: string) => [fmtPct(val, 2), name]}
                />
                <ReferenceLine
                  x={horizon}
                  stroke="var(--accent)"
                  strokeDasharray="4 4"
                  label={{
                    value: `h=${horizon}d`,
                    position: "top",
                    fill: "var(--accent)",
                    fontSize: 10,
                  }}
                />
                {labels.map((lbl) => (
                  <Line
                    key={lbl}
                    type="monotone"
                    dataKey={lbl}
                    stroke={REGIME_COLORS[lbl]}
                    strokeWidth={2.2}
                    dot={false}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>

        {/* Transition Probability Matrix */}
        <section className="card-static flex flex-col p-4 sm:p-5 xl:col-span-5">
          <div className="flex flex-wrap items-start justify-between gap-2 border-b border-[var(--border)] pb-4">
            <div>
              <h2 className="text-base font-semibold text-[var(--text)]">
                HMM Transition Matrix
              </h2>
              <p className="mt-0.5 text-xs text-[var(--text-muted)]">
                Row = current state, Column = next trading day state
              </p>
            </div>
            <div className="inline-flex rounded-lg border border-[var(--border)] bg-[var(--bg-elevated)] p-0.5">
              <button
                type="button"
                onClick={() => setMatrixMode("probability")}
                className={`rounded-md px-2.5 py-1 text-[11px] font-medium ${
                  matrixMode === "probability"
                    ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                    : "text-[var(--text-muted)]"
                }`}
              >
                Probabilities
              </button>
              <button
                type="button"
                onClick={() => setMatrixMode("counts")}
                className={`rounded-md px-2.5 py-1 text-[11px] font-medium ${
                  matrixMode === "counts"
                    ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                    : "text-[var(--text-muted)]"
                }`}
              >
                Counts
              </button>
            </div>
          </div>

          <div className="mt-4 overflow-x-auto">
            <table className="w-full border-separate border-spacing-1.5 text-xs">
              <thead>
                <tr>
                  <th className="p-1 text-left text-[10px] font-medium uppercase tracking-wider text-[var(--text-muted)]">
                    From \ To
                  </th>
                  {labels.map((lbl) => (
                    <th
                      key={lbl}
                      className="p-1 text-center text-[10px] font-semibold text-[var(--text-secondary)]"
                    >
                      {lbl === "High Volatility" ? "High Vol" : lbl}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {labels.map((rowLbl, r) => (
                  <tr key={rowLbl}>
                    <th className="whitespace-nowrap pr-2 text-left text-[11px] font-semibold text-[var(--text-secondary)]">
                      {rowLbl === "High Volatility" ? "High Vol" : rowLbl}
                    </th>
                    {labels.map((colLbl, c) => {
                      const p = transitionMatrix[r][c];
                      const count = observedTransitionCounts[r][c];
                      const intensity = Math.min(1, Math.pow(p, 0.55));
                      const isDiag = r === c;
                      return (
                        <td
                          key={colLbl}
                          title={`${rowLbl} → ${colLbl}: ${fmtPct(p, 2)} (${count} observed transitions)`}
                          className={`rounded-lg p-3 text-center font-mono-num text-xs font-semibold transition-transform hover:scale-[1.03] ${
                            isDiag ? "ring-1 ring-white/25" : ""
                          }`}
                          style={{
                            backgroundColor: isDiag
                              ? `rgba(34, 197, 94, ${0.14 + intensity * 0.45})`
                              : `rgba(56, 189, 248, ${0.06 + intensity * 0.5})`,
                            color: p > 0.35 ? "#ffffff" : "var(--text-secondary)",
                          }}
                        >
                          {matrixMode === "probability" ? fmtPct(p, 2) : count}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {/* Expected Duration & Stationary Equilibrium */}
          <div className="mt-5 border-t border-[var(--border)] pt-4">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-muted)]">
              Regime Persistence &amp; Long-Run Equilibrium
            </h3>
            <div className="mt-3 space-y-2.5">
              {labels.map((lbl) => (
                <div
                  key={lbl}
                  className="flex items-center justify-between rounded-xl border border-[var(--border)] bg-[var(--bg-elevated)] px-3 py-2 text-xs"
                >
                  <div>
                    <div className="flex items-center gap-1.5 font-medium text-[var(--text)]">
                      <span
                        className="h-2 w-2 rounded-full"
                        style={{ backgroundColor: REGIME_COLORS[lbl] }}
                      />
                      {lbl}
                    </div>
                    <div className="mt-0.5 text-[11px] text-[var(--text-muted)]">
                      {runLengths[lbl]?.episodes ?? 0} episodes · max {runLengths[lbl]?.maxDays ?? 0}d · avg {runLengths[lbl]?.avgDays ?? 0}d
                    </div>
                  </div>
                  <div className="text-right font-mono-num">
                    <div className="font-semibold text-[var(--text)]">
                      E[T] = {expectedDurations[lbl]}d
                    </div>
                    <div className="text-[11px] text-[var(--text-muted)]">
                      π∞ = {fmtPct(stationaryDistribution[lbl], 1)}
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </section>
      </div>

      {/* Horizon Projection Comparison Cards */}
      <section className="card p-4 sm:p-5">
        <h2 className="text-base font-semibold text-[var(--text)]">
          Multi-Horizon Projection Summary
        </h2>
        <p className="mt-0.5 text-xs text-[var(--text-muted)]">
          Comparing projected state distributions from your chosen initial vector π(t)
        </p>
        <div className="mt-4 grid grid-cols-1 gap-3.5 sm:grid-cols-2 lg:grid-cols-5">
          {[
            { title: "1 Trading Day", probs: getDistributionAtHorizon(activeInitial, transitionMatrix, 1) },
            { title: "5 Trading Days", probs: getDistributionAtHorizon(activeInitial, transitionMatrix, 5) },
            { title: "20 Trading Days", probs: getDistributionAtHorizon(activeInitial, transitionMatrix, 20) },
            { title: `Selected (${horizon}D)`, probs: targetDist, highlight: true },
            { title: "Stationary (∞)", probs: labels.map((l) => stationaryDistribution[l]) },
          ].map((col) => (
            <div
              key={col.title}
              className={`rounded-xl border p-3.5 ${
                col.highlight
                  ? "border-[var(--accent)]/60 bg-[var(--accent-soft)]"
                  : "border-[var(--border)] bg-[var(--bg-elevated)]"
              }`}
            >
              <div className="mb-3 text-xs font-semibold text-[var(--text)]">{col.title}</div>
              <div className="space-y-2">
                {labels.map((lbl, i) => (
                  <div key={lbl} className="flex items-center justify-between text-xs">
                    <span className="flex items-center gap-1.5 text-[var(--text-secondary)]">
                      <span
                        className="h-1.5 w-1.5 rounded-full"
                        style={{ backgroundColor: REGIME_COLORS[lbl] }}
                      />
                      {lbl === "High Volatility" ? "High Vol" : lbl}
                    </span>
                    <span className="font-mono-num font-medium text-[var(--text)]">
                      {fmtPct(col.probs[i], 1)}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* Historical Filtered Probability Timeline */}
      <section className="card p-4 sm:p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-[var(--text)]">
              Filtered HMM State Probabilities Over Time
            </h2>
            <p className="mt-0.5 text-xs text-[var(--text-muted)]">
              Causal forward-algorithm posterior probabilities P(Sₜ = k | x₁…xₜ) with zero look-ahead bias
            </p>
          </div>
          <div className="inline-flex rounded-lg border border-[var(--border)] bg-[var(--bg-elevated)] p-0.5">
            {(["1Y", "3Y", "5Y", "ALL"] as TimeframeKey[]).map((tf) => (
              <button
                key={tf}
                type="button"
                onClick={() => setProbTimeframe(tf)}
                className={`rounded-md px-2.5 py-1 text-xs font-medium ${
                  probTimeframe === tf
                    ? "bg-[var(--surface-hover)] text-[var(--text)]"
                    : "text-[var(--text-muted)]"
                }`}
              >
                {tf}
              </button>
            ))}
          </div>
        </div>
        <div className="mt-4 h-[280px]">
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={probHistoryData} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="var(--grid-line)" vertical={false} />
              <XAxis
                dataKey="date"
                tickFormatter={fmtShortDate}
                minTickGap={45}
                tick={{ fill: "var(--text-muted)", fontSize: 11 }}
                axisLine={false}
                tickLine={false}
              />
              <YAxis
                domain={[0, 100]}
                tickFormatter={(v) => `${v}%`}
                tick={{ fill: "var(--text-muted)", fontSize: 11 }}
                axisLine={false}
                tickLine={false}
              />
              <Tooltip
                formatter={(val: number, name: string) => [`${val.toFixed(1)}%`, name]}
                labelFormatter={(d) => fmtShortDate(String(d))}
              />
              {labels.map((lbl) => (
                <Area
                  key={lbl}
                  type="monotone"
                  dataKey={lbl}
                  stackId="1"
                  stroke={REGIME_COLORS[lbl]}
                  fill={REGIME_COLORS[lbl]}
                  fillOpacity={0.62}
                  strokeWidth={1}
                />
              ))}
            </AreaChart>
          </ResponsiveContainer>
        </div>
      </section>
    </div>
  );
}
