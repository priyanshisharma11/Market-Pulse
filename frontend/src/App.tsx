import { useEffect, useState } from "react";
import {
  Activity,
  BarChart2,
  Database,
  GitBranch,
  LayoutDashboard,
  Moon,
  Sun,
  TrendingUp,
} from "lucide-react";
import { RegimeBadge } from "./components/RegimeBadge";
import { fmtDate, fmtPct, fmtPrice } from "./lib/format";
import type { AnnualDataItem, SummaryData, TabKey, TimeseriesData } from "./types";
import { DataExplorerView } from "./views/DataExplorerView";
import { ForecastView } from "./views/ForecastView";
import { IndicatorsView } from "./views/IndicatorsView";
import { ModelsView } from "./views/ModelsView";
import { OverviewView } from "./views/OverviewView";

const TABS: Array<{ key: TabKey; label: string; icon: React.ReactNode }> = [
  { key: "overview", label: "Overview", icon: <LayoutDashboard className="h-3.5 w-3.5" /> },
  { key: "forecast", label: "HMM Forecast", icon: <TrendingUp className="h-3.5 w-3.5" /> },
  { key: "models", label: "Models", icon: <BarChart2 className="h-3.5 w-3.5" /> },
  { key: "indicators", label: "Indicators", icon: <Activity className="h-3.5 w-3.5" /> },
  { key: "data", label: "Data", icon: <Database className="h-3.5 w-3.5" /> },
];

export function App() {
  const [tab, setTab] = useState<TabKey>("overview");
  const [theme, setTheme] = useState<"dark" | "light">(() => {
    if (typeof window !== "undefined") {
      const saved = window.localStorage.getItem("mp-theme");
      if (saved === "light" || saved === "dark") return saved;
    }
    return "dark";
  });

  const [summary, setSummary] = useState<SummaryData | null>(null);
  const [timeseries, setTimeseries] = useState<TimeseriesData | null>(null);
  const [annual, setAnnual] = useState<AnnualDataItem[] | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    document.documentElement.setAttribute("data-theme", theme);
    window.localStorage.setItem("mp-theme", theme);
  }, [theme]);

  useEffect(() => {
    let cancelled = false;
    async function load() {
      try {
        const [sumRes, tsRes, annRes] = await Promise.all([
          fetch("./data/summary.json"),
          fetch("./data/timeseries.json"),
          fetch("./data/annual.json"),
        ]);
        if (!sumRes.ok || !tsRes.ok || !annRes.ok) {
          throw new Error("Failed to load precomputed MarketPulse datasets.");
        }
        const [sumJson, tsJson, annJson] = await Promise.all([
          sumRes.json(),
          tsRes.json(),
          annRes.json(),
        ]);
        if (!cancelled) {
          setSummary(sumJson);
          setTimeseries(tsJson);
          setAnnual(annJson);
        }
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Unknown loading error");
        }
      }
    }
    load();
    return () => {
      cancelled = true;
    };
  }, []);

  if (error) {
    return (
      <div className="flex min-h-screen items-center justify-center p-6">
        <div className="card-static max-w-md p-6 text-center">
          <h1 className="text-lg font-semibold text-rose-400">Unable to load data</h1>
          <p className="mt-2 text-xs text-[var(--text-muted)]">{error}</p>
        </div>
      </div>
    );
  }

  if (!summary || !timeseries || !annual) {
    return (
      <div className="flex min-h-screen flex-col items-center justify-center gap-3 p-6">
        <div className="h-9 w-9 animate-spin rounded-full border-2 border-[var(--border-strong)] border-t-[var(--accent)]" />
        <p className="text-xs text-[var(--text-muted)]">Loading MarketPulse NIFTY 50 intelligence…</p>
      </div>
    );
  }

  const { snapshot, meta } = summary;

  return (
    <div className="min-h-screen bg-[var(--bg)] text-[var(--text)]">
      {/* Sticky Top Header */}
      <header className="sticky top-0 z-30 border-b border-[var(--border)] bg-[var(--bg)]/85 backdrop-blur-xl">
        <div className="mx-auto flex max-w-[1440px] flex-col gap-3 px-4 py-3 sm:px-6 lg:flex-row lg:items-center lg:justify-between">
          {/* Brand + Live Ticker Strip */}
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-2.5">
              <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-emerald-500/25 to-sky-500/25 ring-1 ring-white/10">
                <Activity className="h-4 w-4 text-emerald-400" />
              </div>
              <div>
                <div className="flex items-center gap-2">
                  <span className="text-sm font-bold tracking-tight text-[var(--text)]">
                    MarketPulse
                  </span>
                  <span className="rounded bg-[var(--accent-soft)] px-1.5 py-0.5 text-[10px] font-semibold text-[var(--accent)]">
                    {meta.ticker}
                  </span>
                </div>
                <p className="text-[10.5px] text-[var(--text-muted)]">
                  Regime Detection &amp; Markov Forecasting
                </p>
              </div>
            </div>

            <div className="hidden h-7 w-px bg-[var(--border)] sm:block" />

            <div className="hidden items-center gap-3 text-xs sm:flex">
              <span className="font-mono-num font-semibold text-[var(--text)]">
                {fmtPrice(snapshot.close)}
              </span>
              <span
                className={`font-mono-num font-medium ${
                  snapshot.dailyReturn >= 0 ? "text-emerald-400" : "text-rose-400"
                }`}
              >
                {fmtPct(snapshot.dailyReturn, 2, true)}
              </span>
              <RegimeBadge regime={snapshot.hmmRegime} confidence={snapshot.hmmConfidence} />
            </div>
          </div>

          {/* Navigation + Theme Toggle */}
          <div className="flex items-center justify-between gap-2 overflow-x-auto lg:justify-end">
            <nav aria-label="Primary dashboard views" className="inline-flex items-center gap-1 rounded-xl border border-[var(--border)] bg-[var(--bg-elevated)] p-1">
              {TABS.map((t) => (
                <button
                  key={t.key}
                  type="button"
                  onClick={() => setTab(t.key)}
                  className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-lg px-3 py-1.5 text-xs font-medium transition-colors ${
                    tab === t.key
                      ? "bg-[var(--accent-soft)] text-[var(--accent)]"
                      : "text-[var(--text-muted)] hover:text-[var(--text)]"
                  }`}
                >
                  {t.icon}
                  {t.label}
                </button>
              ))}
            </nav>

            <button
              type="button"
              onClick={() => setTheme((prev) => (prev === "dark" ? "light" : "dark"))}
              aria-label={`Switch to ${theme === "dark" ? "light" : "dark"} mode`}
              className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-[var(--border)] bg-[var(--bg-elevated)] text-[var(--text-secondary)] hover:border-[var(--border-strong)] hover:text-[var(--text)]"
            >
              {theme === "dark" ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            </button>
          </div>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto max-w-[1440px] px-4 py-5 sm:px-6">
        {tab === "overview" && (
          <OverviewView
            summary={summary}
            timeseries={timeseries}
            annual={annual}
            theme={theme}
            onNavigateForecast={() => setTab("forecast")}
          />
        )}
        {tab === "forecast" && <ForecastView summary={summary} timeseries={timeseries} />}
        {tab === "models" && (
          <ModelsView summary={summary} timeseries={timeseries} theme={theme} />
        )}
        {tab === "indicators" && <IndicatorsView summary={summary} timeseries={timeseries} />}
        {tab === "data" && <DataExplorerView summary={summary} timeseries={timeseries} />}
      </main>

      {/* Footer */}
      <footer className="mt-8 border-t border-[var(--border)] bg-[var(--bg-elevated)]/40">
        <div className="mx-auto flex max-w-[1440px] flex-col items-start justify-between gap-2 px-4 py-4 text-[11px] text-[var(--text-muted)] sm:flex-row sm:items-center sm:px-6">
          <div>
            <strong>MarketPulse</strong> · NIFTY 50 ({fmtDate(meta.startDate)} – {fmtDate(meta.endDate)}) ·{" "}
            {meta.totalObservations.toLocaleString()} observations · K-Means, GMM &amp; Gaussian HMM
          </div>
          <a
            href="https://github.com/priyanshisharma11/Market-Pulse"
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1.5 text-[var(--text-secondary)] hover:text-[var(--accent)]"
          >
            <GitBranch className="h-3.5 w-3.5" />
            priyanshisharma11/Market-Pulse
          </a>
        </div>
      </footer>
    </div>
  );
}

export default App;
