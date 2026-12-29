import { useMemo, useState } from "react";
import { ChevronLeft, ChevronRight, Download, Search } from "lucide-react";
import { RegimeBadge } from "../components/RegimeBadge";
import { fmtPct, fmtPrice } from "../lib/format";
import type { SummaryData, TimeseriesData } from "../types";

interface DataExplorerViewProps {
  summary: SummaryData;
  timeseries: TimeseriesData;
}

const PAGE_SIZE = 25;

export function DataExplorerView({ summary, timeseries }: DataExplorerViewProps) {
  const [search, setSearch] = useState("");
  const [yearFilter, setYearFilter] = useState("ALL");
  const [regimeFilter, setRegimeFilter] = useState("ALL");
  const [splitFilter, setSplitFilter] = useState<"ALL" | "TRAIN" | "TEST">("ALL");
  const [page, setPage] = useState(0);

  const hmmLabels = summary.models.hmm.labels;
  const gmmLabels = summary.models.gmm.labels;
  const kmLabels = summary.models.kmeans.labels;
  const splitIdx = summary.meta.trainObservations;

  const years = useMemo(() => {
    const s = new Set<string>();
    for (const d of timeseries.dates) s.add(d.slice(0, 4));
    return Array.from(s).sort().reverse();
  }, [timeseries.dates]);

  const rows = useMemo(() => {
    const q = search.trim();
    const out = [];
    for (let i = timeseries.dates.length - 1; i >= 0; i--) {
      const date = timeseries.dates[i];
      const regime = hmmLabels[timeseries.hmmState[i]];
      const split = i >= splitIdx ? "TEST" : "TRAIN";
      if (q && !date.includes(q)) continue;
      if (yearFilter !== "ALL" && !date.startsWith(yearFilter)) continue;
      if (regimeFilter !== "ALL" && regime !== regimeFilter) continue;
      if (splitFilter !== "ALL" && split !== splitFilter) continue;
      out.push({
        idx: i,
        date,
        close: timeseries.close[i],
        dailyReturn: timeseries.dailyReturn[i],
        volatility20: timeseries.volatility20[i],
        momentum20: timeseries.momentum20[i],
        rsi14: timeseries.rsi14[i],
        hmmRegime: regime,
        hmmConf: timeseries.hmmProb[timeseries.hmmState[i]][i],
        gmmRegime: gmmLabels[timeseries.gmmState[i]],
        kmRegime: kmLabels[timeseries.kmeansState[i]],
        split,
      });
    }
    return out;
  }, [timeseries, hmmLabels, gmmLabels, kmLabels, splitIdx, search, yearFilter, regimeFilter, splitFilter]);

  const totalPages = Math.max(1, Math.ceil(rows.length / PAGE_SIZE));
  const safePage = Math.min(page, totalPages - 1);
  const pageRows = rows.slice(safePage * PAGE_SIZE, (safePage + 1) * PAGE_SIZE);

  const exportCsv = () => {
    const headers = [
      "date",
      "close",
      "daily_return",
      "volatility_20",
      "momentum_20",
      "rsi_14",
      "hmm_regime",
      "hmm_confidence",
      "gmm_regime",
      "kmeans_regime",
      "split",
    ];
    const lines = [
      headers.join(","),
      ...rows.map((r) =>
        [
          r.date,
          r.close,
          r.dailyReturn,
          r.volatility20,
          r.momentum20,
          r.rsi14,
          `"${r.hmmRegime}"`,
          r.hmmConf.toFixed(4),
          `"${r.gmmRegime}"`,
          `"${r.kmRegime}"`,
          r.split,
        ].join(",")
      ),
    ];
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `marketpulse_nifty50_${yearFilter.toLowerCase()}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <section className="card-static p-4 sm:p-5">
      <div className="flex flex-col gap-3 border-b border-[var(--border)] pb-4 lg:flex-row lg:items-center lg:justify-between">
        <div>
          <h2 id="data-explorer-caption" className="text-base font-semibold text-[var(--text)]">
            Daily Regime Data Explorer
          </h2>
          <p className="mt-0.5 text-xs text-[var(--text-muted)]">
            Showing <strong className="font-mono-num text-[var(--text)]">{rows.length.toLocaleString()}</strong> matching trading sessions (newest first)
          </p>
        </div>
        <button
          type="button"
          onClick={exportCsv}
          className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-[var(--accent)]/40 bg-[var(--accent-soft)] px-3 py-1.5 text-xs font-medium text-[var(--accent)] hover:brightness-110"
        >
          <Download className="h-3.5 w-3.5" /> Export CSV ({rows.length})
        </button>
      </div>

      {/* Filters */}
      <div className="mt-4 flex flex-wrap items-center gap-2.5 text-xs">
        <div className="relative flex-1 min-w-[180px] max-w-xs">
          <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[var(--text-muted)]" />
          <input
            type="text"
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPage(0);
            }}
            placeholder="Filter date (e.g. 2020-03)"
            aria-label="Filter by date"
            className="w-full rounded-lg border border-[var(--border)] bg-[var(--bg-elevated)] py-1.5 pl-8 pr-3 text-xs text-[var(--text)] outline-none placeholder:text-[var(--text-muted)] focus:border-[var(--accent)]"
          />
        </div>

        <select
          value={yearFilter}
          onChange={(e) => {
            setYearFilter(e.target.value);
            setPage(0);
          }}
          aria-label="Filter by year"
          className="rounded-lg border border-[var(--border)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-xs text-[var(--text)] outline-none"
        >
          <option value="ALL">All years</option>
          {years.map((y) => (
            <option key={y} value={y}>
              {y}
            </option>
          ))}
        </select>

        <select
          value={regimeFilter}
          onChange={(e) => {
            setRegimeFilter(e.target.value);
            setPage(0);
          }}
          aria-label="Filter by HMM regime"
          className="rounded-lg border border-[var(--border)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-xs text-[var(--text)] outline-none"
        >
          <option value="ALL">All HMM regimes</option>
          {hmmLabels.map((l) => (
            <option key={l} value={l}>
              {l}
            </option>
          ))}
        </select>

        <select
          value={splitFilter}
          onChange={(e) => {
            setSplitFilter(e.target.value as "ALL" | "TRAIN" | "TEST");
            setPage(0);
          }}
          aria-label="Filter by train/test split"
          className="rounded-lg border border-[var(--border)] bg-[var(--bg-elevated)] px-2.5 py-1.5 text-xs text-[var(--text)] outline-none"
        >
          <option value="ALL">All splits</option>
          <option value="TRAIN">Train (80%)</option>
          <option value="TEST">Test (20%)</option>
        </select>
      </div>

      {/* Table */}
      <div
        tabIndex={0}
        role="region"
        aria-labelledby="data-explorer-caption"
        className="table-wrapper mt-4 max-h-[540px]"
      >
        <table className="w-full min-w-[780px] border-collapse text-xs">
          <thead>
            <tr className="border-b border-[var(--border)] text-left text-[10.5px] uppercase tracking-wider text-[var(--text-muted)]">
              <th className="py-2.5 pr-3">Date</th>
              <th className="px-2.5 py-2.5 text-right">Close</th>
              <th className="px-2.5 py-2.5 text-right">Daily Ret</th>
              <th className="px-2.5 py-2.5 text-right">Vol (20D)</th>
              <th className="px-2.5 py-2.5 text-right">RSI (14)</th>
              <th className="px-2.5 py-2.5">HMM</th>
              <th className="px-2.5 py-2.5">GMM</th>
              <th className="px-2.5 py-2.5">K-Means</th>
              <th className="py-2.5 pl-2.5 text-right">Split</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[var(--border)]">
            {pageRows.map((r) => (
              <tr key={r.date} className="hover:bg-[var(--surface-subtle)]">
                <th className="py-2.5 pr-3 text-left font-mono-num font-medium text-[var(--text)]">
                  {r.date}
                </th>
                <td className="px-2.5 py-2.5 text-right font-mono-num text-[var(--text)]">
                  {fmtPrice(r.close)}
                </td>
                <td
                  className={`px-2.5 py-2.5 text-right font-mono-num ${
                    r.dailyReturn >= 0 ? "text-emerald-400" : "text-rose-400"
                  }`}
                >
                  {fmtPct(r.dailyReturn, 2, true)}
                </td>
                <td className="px-2.5 py-2.5 text-right font-mono-num text-[var(--text-secondary)]">
                  {fmtPct(r.volatility20, 1)}
                </td>
                <td className="px-2.5 py-2.5 text-right font-mono-num text-[var(--text-secondary)]">
                  {r.rsi14.toFixed(1)}
                </td>
                <td className="px-2.5 py-2.5">
                  <RegimeBadge regime={r.hmmRegime} confidence={r.hmmConf} />
                </td>
                <td className="px-2.5 py-2.5">
                  <RegimeBadge regime={r.gmmRegime} />
                </td>
                <td className="px-2.5 py-2.5">
                  <RegimeBadge regime={r.kmRegime} />
                </td>
                <td className="py-2.5 pl-2.5 text-right">
                  <span
                    className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                      r.split === "TEST"
                        ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                        : "bg-[var(--bg-elevated)] text-[var(--text-muted)]"
                    }`}
                  >
                    {r.split}
                  </span>
                </td>
              </tr>
            ))}
            {pageRows.length === 0 && (
              <tr>
                <td colSpan={9} className="py-8 text-center text-[var(--text-muted)]">
                  No observations match your current filters.
                </td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      {/* Pagination */}
      <div className="mt-4 flex items-center justify-between border-t border-[var(--border)] pt-3 text-xs text-[var(--text-muted)]">
        <span className="font-mono-num">
          Page {safePage + 1} of {totalPages}
        </span>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            disabled={safePage === 0}
            onClick={() => setPage((p) => Math.max(0, p - 1))}
            className="inline-flex items-center gap-1 rounded-lg border border-[var(--border)] px-2.5 py-1 hover:bg-[var(--surface-hover)] disabled:opacity-40"
          >
            <ChevronLeft className="h-3.5 w-3.5" /> Prev
          </button>
          <button
            type="button"
            disabled={safePage >= totalPages - 1}
            onClick={() => setPage((p) => Math.min(totalPages - 1, p + 1))}
            className="inline-flex items-center gap-1 rounded-lg border border-[var(--border)] px-2.5 py-1 hover:bg-[var(--surface-hover)] disabled:opacity-40"
          >
            Next <ChevronRight className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
    </section>
  );
}
