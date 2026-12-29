import { useMemo, useState } from "react";
import { Award } from "lucide-react";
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
import { RegimeBadge } from "../components/RegimeBadge";
import { ScatterExplorer, type AxisFeatureKey } from "../components/ScatterExplorer";
import { fmtPct, MODEL_LABELS, REGIME_COLORS } from "../lib/format";
import type { ModelKey, SummaryData, TimeseriesData } from "../types";

interface ModelsViewProps {
  summary: SummaryData;
  timeseries: TimeseriesData;
  theme: "dark" | "light";
}

const AXIS_OPTIONS: Array<{ key: AxisFeatureKey; label: string }> = [
  { key: "dailyReturn", label: "Daily Return" },
  { key: "volatility20", label: "Volatility (20D)" },
  { key: "momentum20", label: "Momentum (20D)" },
  { key: "priceSma20Ratio", label: "Price / SMA 20" },
  { key: "rsi14", label: "RSI (14)" },
];

export function ModelsView({ summary, timeseries, theme }: ModelsViewProps) {
  const [activeModel, setActiveModel] = useState<ModelKey>("hmm");
  const [xAxis, setXAxis] = useState<AxisFeatureKey>("dailyReturn");
  const [yAxis, setYAxis] = useState<AxisFeatureKey>("volatility20");

  const { comparison, agreement, testDistribution } = summary.evaluation;
  const profiles = summary.models[activeModel].profiles;

  const silhouetteData = comparison
    .filter((m) => m.testSilhouette !== null)
    .map((m) => ({
      model: m.model,
      value: m.testSilhouette as number,
      fill: m.model === "K-Means" ? "#38bdf8" : "#f59e0b",
    }));

  const logScoreData = comparison
    .filter((m) => m.testLogScore !== null)
    .map((m) => ({
      model: m.model,
      value: m.testLogScore as number,
      fill: m.model === "HMM" ? "#22c55e" : "#a855f7",
    }));

  const testDistChartData = useMemo(() => {
    const models: ModelKey[] = ["kmeans", "gmm", "hmm"];
    return models.map((m) => ({
      model: MODEL_LABELS[m],
      Bullish: testDistribution[m].Bullish ?? 0,
      Bearish: (testDistribution[m].Bearish ?? 0) + (testDistribution[m]["Weak / Bearish"] ?? 0),
      Sideways: testDistribution[m].Sideways ?? 0,
      "High Vol / Extreme":
        (testDistribution[m]["High Volatility"] ?? 0) +
        (testDistribution[m]["Extreme Bearish"] ?? 0),
    }));
  }, [testDistribution]);

  return (
    <div className="space-y-5">
      {/* Verdict Banner */}
      <section className="card-static flex flex-col gap-3 border-emerald-500/25 bg-emerald-500/[0.06] p-4 sm:flex-row sm:items-center sm:justify-between sm:p-5">
        <div className="flex items-start gap-3">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-emerald-500/15 text-emerald-400">
            <Award className="h-5 w-5" />
          </div>
          <div>
            <h2 className="text-sm font-semibold text-[var(--text)]">
              Out-of-Sample Evaluation Verdict ({summary.meta.testObservations} unseen trading days)
            </h2>
            <p className="mt-0.5 text-xs leading-relaxed text-[var(--text-secondary)]">
              <strong>Gaussian HMM</strong> delivers the strongest probabilistic fit with a{" "}
              <span className="font-mono-num font-semibold text-emerald-400">-3.1835</span>{" "}
              one-step predictive log score — outperforming GMM (
              <span className="font-mono-num">-3.9534</span>) by{" "}
              <span className="font-mono-num font-semibold text-emerald-400">+0.77 nats/day</span>{" "}
              by capturing temporal persistence. <strong>K-Means</strong> leads static geometric separation (
              <span className="font-mono-num">0.2841</span> silhouette).
            </p>
          </div>
        </div>
        <div className="shrink-0 text-right">
          <span className="rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-[11px] font-semibold text-emerald-400">
            Split: {summary.meta.splitDate}
          </span>
        </div>
      </section>

      {/* Evaluation Charts */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-3">
        <section className="card-static p-4 sm:p-5">
          <h3 className="text-sm font-semibold text-[var(--text)]">Test Silhouette Score</h3>
          <p className="mt-0.5 text-xs text-[var(--text-muted)]">
            Higher is better · static cluster cohesion (n/a for HMM)
          </p>
          <div className="mt-3 h-[210px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={silhouetteData} margin={{ top: 10, right: 16, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--grid-line)" vertical={false} />
                <XAxis dataKey="model" tick={{ fill: "var(--text-secondary)", fontSize: 12 }} axisLine={false} tickLine={false} />
                <YAxis domain={[0, 0.4]} tick={{ fill: "var(--text-muted)", fontSize: 11 }} axisLine={false} tickLine={false} />
                <Tooltip formatter={(val: number) => [val.toFixed(4), "Silhouette"]} />
                <Bar dataKey="value" radius={[6, 6, 0, 0]} barSize={46}>
                  {silhouetteData.map((d) => (
                    <Cell key={d.model} fill={d.fill} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="card-static p-4 sm:p-5">
          <h3 className="text-sm font-semibold text-[var(--text)]">Out-of-Sample Log Score</h3>
          <p className="mt-0.5 text-xs text-[var(--text-muted)]">
            Less negative is better · probabilistic density fit
          </p>
          <div className="mt-3 h-[210px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={logScoreData} margin={{ top: 10, right: 16, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--grid-line)" vertical={false} />
                <XAxis dataKey="model" tick={{ fill: "var(--text-secondary)", fontSize: 12 }} axisLine={false} tickLine={false} />
                <YAxis domain={[-5, 0]} tick={{ fill: "var(--text-muted)", fontSize: 11 }} axisLine={false} tickLine={false} />
                <Tooltip formatter={(val: number) => [val.toFixed(4), "Log Score"]} />
                <Bar dataKey="value" radius={[0, 0, 6, 6]} barSize={46}>
                  {logScoreData.map((d) => (
                    <Cell key={d.model} fill={d.fill} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>

        <section className="card-static p-4 sm:p-5">
          <h3 className="text-sm font-semibold text-[var(--text)]">Test-Set Regime Counts</h3>
          <p className="mt-0.5 text-xs text-[var(--text-muted)]">
            Distribution of 575 unseen trading days
          </p>
          <div className="mt-3 h-[210px]">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={testDistChartData} margin={{ top: 10, right: 12, left: -16, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="var(--grid-line)" vertical={false} />
                <XAxis dataKey="model" tick={{ fill: "var(--text-secondary)", fontSize: 12 }} axisLine={false} tickLine={false} />
                <YAxis tick={{ fill: "var(--text-muted)", fontSize: 11 }} axisLine={false} tickLine={false} />
                <Tooltip />
                <Bar dataKey="Bullish" stackId="a" fill="#22c55e" />
                <Bar dataKey="Bearish" stackId="a" fill="#ef4444" />
                <Bar dataKey="Sideways" stackId="a" fill="#38bdf8" />
                <Bar dataKey="High Vol / Extreme" stackId="a" fill="#a855f7" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {/* Cross-Model Agreement Cards */}
      <section className="grid grid-cols-1 gap-3.5 sm:grid-cols-3">
        {[
          { pair: "HMM vs GMM", full: agreement.hmmVsGmmFull, test: agreement.hmmVsGmmTest, note: "Highest alignment — both model soft Gaussian densities" },
          { pair: "HMM vs K-Means", full: agreement.hmmVsKmeansFull, test: agreement.hmmVsKmeansTest, note: "HMM smooths rapid day-to-day centroid switches" },
          { pair: "GMM vs K-Means", full: agreement.gmmVsKmeansFull, test: agreement.gmmVsKmeansTest, note: "Elliptical vs spherical cluster boundaries" },
        ].map((item) => (
          <div key={item.pair} className="card-static p-4">
            <div className="text-xs font-semibold text-[var(--text)]">{item.pair} Agreement</div>
            <div className="mt-2 flex items-baseline gap-4">
              <div>
                <div className="font-mono-num text-xl font-semibold text-[var(--accent)]">
                  {fmtPct(item.full, 1)}
                </div>
                <div className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                  Full Sample
                </div>
              </div>
              <div>
                <div className="font-mono-num text-xl font-semibold text-[var(--text)]">
                  {fmtPct(item.test, 1)}
                </div>
                <div className="text-[10px] uppercase tracking-wider text-[var(--text-muted)]">
                  Test Period
                </div>
              </div>
            </div>
            <p className="mt-2 text-[11px] text-[var(--text-muted)]">{item.note}</p>
          </div>
        ))}
      </section>

      {/* Interactive Cluster Scatter Explorer */}
      <section className="card p-4 sm:p-5">
        <div className="flex flex-col gap-3 border-b border-[var(--border)] pb-4 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <h2 className="text-base font-semibold text-[var(--text)]">
              Interactive Cluster Feature Explorer ({summary.meta.totalObservations.toLocaleString()} points)
            </h2>
            <p className="mt-0.5 text-xs text-[var(--text-muted)]">
              Compare how each model partitions NIFTY 50 across engineered feature dimensions
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2 text-xs">
            <div className="inline-flex rounded-lg border border-[var(--border)] bg-[var(--bg-elevated)] p-0.5">
              {(["hmm", "gmm", "kmeans"] as ModelKey[]).map((m) => (
                <button
                  key={m}
                  type="button"
                  onClick={() => setActiveModel(m)}
                  className={`rounded-md px-2.5 py-1 text-xs font-medium ${
                    activeModel === m
                      ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                      : "text-[var(--text-muted)]"
                  }`}
                >
                  {MODEL_LABELS[m]}
                </button>
              ))}
            </div>
            <label className="flex items-center gap-1.5 text-[var(--text-muted)]">
              X:
              <select
                value={xAxis}
                onChange={(e) => setXAxis(e.target.value as AxisFeatureKey)}
                className="rounded-lg border border-[var(--border)] bg-[var(--bg-elevated)] px-2 py-1 text-xs text-[var(--text)] outline-none"
              >
                {AXIS_OPTIONS.map((o) => (
                  <option key={o.key} value={o.key}>
                    {o.label}
                  </option>
                ))}
              </select>
            </label>
            <label className="flex items-center gap-1.5 text-[var(--text-muted)]">
              Y:
              <select
                value={yAxis}
                onChange={(e) => setYAxis(e.target.value as AxisFeatureKey)}
                className="rounded-lg border border-[var(--border)] bg-[var(--bg-elevated)] px-2 py-1 text-xs text-[var(--text)] outline-none"
              >
                {AXIS_OPTIONS.map((o) => (
                  <option key={o.key} value={o.key}>
                    {o.label}
                  </option>
                ))}
              </select>
            </label>
          </div>
        </div>

        <div className="mt-3 flex flex-wrap gap-3 text-[11px]">
          {summary.models[activeModel].labels.map((lbl) => (
            <span key={lbl} className="inline-flex items-center gap-1.5 text-[var(--text-secondary)]">
              <span
                className="h-2 w-2 rounded-full"
                style={{ backgroundColor: REGIME_COLORS[lbl] }}
              />
              {lbl}
            </span>
          ))}
        </div>

        <div className="mt-3">
          <ScatterExplorer
            data={timeseries}
            summary={summary}
            model={activeModel}
            xAxis={xAxis}
            yAxis={yAxis}
            theme={theme}
          />
        </div>
      </section>

      {/* Responsive Regime Profile Table */}
      <section className="card p-4 sm:p-5">
        <div className="flex flex-wrap items-center justify-between gap-2 pb-3">
          <div>
            <h2 id="regime-profile-caption" className="text-base font-semibold text-[var(--text)]">
              {MODEL_LABELS[activeModel]} Regime Statistical Profiles
            </h2>
            <p className="mt-0.5 text-xs text-[var(--text-muted)]">
              Mean engineered features and return characteristics per detected regime
            </p>
          </div>
        </div>
        <div
          tabIndex={0}
          role="region"
          aria-labelledby="regime-profile-caption"
          className="table-wrapper"
        >
          <table className="responsive-profile-table w-full border-collapse text-xs">
            <thead>
              <tr className="border-b border-[var(--border)] text-left text-[11px] uppercase tracking-wider text-[var(--text-muted)]">
                <th className="py-2.5 pr-3">Regime</th>
                <th className="px-3 py-2.5 text-right">Days (Share)</th>
                <th className="px-3 py-2.5 text-right">Avg Daily Ret</th>
                <th className="px-3 py-2.5 text-right">Ann. Vol</th>
                <th className="px-3 py-2.5 text-right">Momentum 20D</th>
                <th className="px-3 py-2.5 text-right">RSI (14)</th>
                <th className="px-3 py-2.5 text-right">Win Rate</th>
                <th className="py-2.5 pl-3 text-right">Range (Min / Max)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[var(--border)]">
              {profiles.map((p) => (
                <tr key={p.regime} className="hover:bg-[var(--surface-subtle)]">
                  <th className="py-3 pr-3 text-left font-medium">
                    <RegimeBadge regime={p.regime} />
                  </th>
                  <td data-label="Days (Share)" className="px-3 py-3 text-right font-mono-num text-[var(--text)]">
                    {p.count} <span className="text-[var(--text-muted)]">({fmtPct(p.share, 1)})</span>
                  </td>
                  <td
                    data-label="Avg Daily Ret"
                    className={`px-3 py-3 text-right font-mono-num font-medium ${
                      p.avgDailyReturn >= 0 ? "text-emerald-400" : "text-rose-400"
                    }`}
                  >
                    {fmtPct(p.avgDailyReturn, 3, true)}
                  </td>
                  <td data-label="Ann. Vol" className="px-3 py-3 text-right font-mono-num text-[var(--text)]">
                    {fmtPct(p.avgVolatility, 1)}
                  </td>
                  <td
                    data-label="Momentum 20D"
                    className={`px-3 py-3 text-right font-mono-num ${
                      p.avgMomentum20 >= 0 ? "text-emerald-400" : "text-rose-400"
                    }`}
                  >
                    {fmtPct(p.avgMomentum20, 2, true)}
                  </td>
                  <td data-label="RSI (14)" className="px-3 py-3 text-right font-mono-num text-[var(--text)]">
                    {p.avgRsi14.toFixed(1)}
                  </td>
                  <td data-label="Win Rate" className="px-3 py-3 text-right font-mono-num text-[var(--text)]">
                    {fmtPct(p.winRate, 1)}
                  </td>
                  <td data-label="Range" className="py-3 pl-3 text-right font-mono-num text-[11px] text-[var(--text-muted)]">
                    {fmtPct(p.minDailyReturn, 1)} / {fmtPct(p.maxDailyReturn, 1, true)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
