import { useEffect, useMemo, useRef, useState } from "react";
import { fmtDate, fmtPct, fmtPrice, fmtShortDate, getTimeframeStartIndex, REGIME_COLORS } from "../lib/format";
import type { MarketEvent, ModelKey, SummaryData, TimeframeKey, TimeseriesData } from "../types";

interface PriceRegimeChartProps {
  data: TimeseriesData;
  summary: SummaryData;
  model: ModelKey;
  timeframe: TimeframeKey;
  showSma20: boolean;
  showSma50: boolean;
  showSplit: boolean;
  showDrawdown: boolean;
  highlightDate?: string | null;
  events: MarketEvent[];
  theme: "dark" | "light";
}

interface HoverState {
  idx: number;
  x: number;
  y: number;
}

export function PriceRegimeChart({
  data,
  summary,
  model,
  timeframe,
  showSma20,
  showSma50,
  showSplit,
  showDrawdown,
  highlightDate,
  events,
  theme,
}: PriceRegimeChartProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ width: 800, height: 420 });
  const [hover, setHover] = useState<HoverState | null>(null);

  const labels = useMemo(() => summary.models[model].labels, [summary, model]);

  const states = useMemo(() => {
    if (model === "hmm") return data.hmmState;
    if (model === "gmm") return data.gmmState;
    return data.kmeansState;
  }, [data, model]);

  const startIdx = useMemo(
    () => getTimeframeStartIndex(data.dates, timeframe),
    [data.dates, timeframe]
  );

  const endIdx = data.dates.length - 1;
  const visibleCount = Math.max(2, endIdx - startIdx + 1);

  const chartHeight = showDrawdown ? 440 : 350;

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (rect && rect.width > 100) {
        setSize({ width: Math.floor(rect.width), height: chartHeight });
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [chartHeight]);

  // Precompute pad/bounds so mousemove maps identically
  const layout = useMemo(() => {
    const padLeft = 66;
    const padRight = 18;
    const padTop = 20;
    const padBottom = 30;
    const ddGap = showDrawdown ? 22 : 0;
    const ddHeight = showDrawdown ? 82 : 0;
    const mainHeight = size.height - padTop - padBottom - ddGap - ddHeight;
    const plotWidth = size.width - padLeft - padRight;

    let minP = Infinity;
    let maxP = -Infinity;
    let minDD = 0;

    for (let i = startIdx; i <= endIdx; i++) {
      const c = data.close[i];
      if (c < minP) minP = c;
      if (c > maxP) maxP = c;
      if (showSma20) {
        const s = data.sma20[i];
        if (s < minP) minP = s;
        if (s > maxP) maxP = s;
      }
      if (showSma50) {
        const s = data.sma50[i];
        if (s < minP) minP = s;
        if (s > maxP) maxP = s;
      }
      if (showDrawdown && data.drawdown[i] < minDD) minDD = data.drawdown[i];
    }

    const pPad = (maxP - minP) * 0.06 || 100;
    minP -= pPad;
    maxP += pPad;
    minDD = Math.min(minDD * 1.12, -0.05);

    const xOf = (i: number) =>
      padLeft + ((i - startIdx) / Math.max(1, endIdx - startIdx)) * plotWidth;
    const yPrice = (v: number) => padTop + (1 - (v - minP) / (maxP - minP)) * mainHeight;
    const ddTop = padTop + mainHeight + ddGap;
    const yDD = (v: number) => ddTop + (v / minDD) * ddHeight;

    return {
      padLeft,
      padRight,
      padTop,
      padBottom,
      mainHeight,
      plotWidth,
      ddTop,
      ddHeight,
      minP,
      maxP,
      minDD,
      xOf,
      yPrice,
      yDD,
    };
  }, [data, startIdx, endIdx, size, showSma20, showSma50, showDrawdown]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = size.width * dpr;
    canvas.height = size.height * dpr;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, size.width, size.height);

    const isDark = theme === "dark";
    const gridColor = isDark ? "rgba(148,163,184,0.09)" : "rgba(15,23,42,0.08)";
    const textColor = isDark ? "#8b9bb4" : "#64748b";
    const lineNeutral = isDark ? "rgba(226,232,240,0.52)" : "rgba(15,23,42,0.38)";
    const splitLineColor = isDark ? "rgba(248,250,252,0.35)" : "rgba(15,23,42,0.35)";

    ctx.font = '11px "JetBrains Mono", ui-monospace, monospace';
    ctx.textBaseline = "middle";

    // Horizontal gridlines (price)
    const ticks = 5;
    for (let t = 0; t <= ticks; t++) {
      const val = layout.minP + (t / ticks) * (layout.maxP - layout.minP);
      const y = layout.yPrice(val);
      ctx.strokeStyle = gridColor;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(layout.padLeft, y);
      ctx.lineTo(size.width - layout.padRight, y);
      ctx.stroke();

      ctx.fillStyle = textColor;
      ctx.textAlign = "right";
      ctx.fillText(Math.round(val).toLocaleString("en-IN"), layout.padLeft - 8, y);
    }

    // X-axis date ticks
    const xTicks = Math.min(7, Math.max(3, Math.floor(layout.plotWidth / 115)));
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    for (let t = 0; t <= xTicks; t++) {
      const idx = Math.round(startIdx + (t / xTicks) * (endIdx - startIdx));
      const x = layout.xOf(idx);
      ctx.fillStyle = textColor;
      ctx.fillText(fmtShortDate(data.dates[idx]), x, size.height - 20);
    }

    // Train / Test split marker
    const splitIdx = summary.meta.trainObservations;
    if (showSplit && splitIdx >= startIdx && splitIdx <= endIdx) {
      const sx = layout.xOf(splitIdx);
      ctx.save();
      ctx.fillStyle = isDark ? "rgba(56,189,248,0.045)" : "rgba(2,132,199,0.045)";
      ctx.fillRect(
        sx,
        layout.padTop,
        size.width - layout.padRight - sx,
        layout.mainHeight
      );
      ctx.strokeStyle = splitLineColor;
      ctx.setLineDash([4, 4]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(sx, layout.padTop);
      ctx.lineTo(sx, layout.padTop + layout.mainHeight);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = isDark ? "#38bdf8" : "#0284c7";
      ctx.textAlign = "left";
      ctx.textBaseline = "top";
      ctx.font = '600 10px "Inter", sans-serif';
      ctx.fillText("OUT-OF-SAMPLE TEST (20%)", Math.min(sx + 6, size.width - 155), layout.padTop + 4);
      ctx.restore();
    }

    // Highlight subtle regime background bands along bottom strip
    const stripH = 5;
    const stripY = layout.padTop + layout.mainHeight - stripH;
    const barW = Math.max(1, layout.plotWidth / visibleCount + 0.5);
    for (let i = startIdx; i <= endIdx; i++) {
      const name = labels[states[i]];
      ctx.fillStyle = REGIME_COLORS[name] ?? "#94a3b8";
      ctx.globalAlpha = 0.72;
      ctx.fillRect(layout.xOf(i) - barW / 2, stripY, barW, stripH);
    }
    ctx.globalAlpha = 1;

    // Price connecting line
    ctx.strokeStyle = lineNeutral;
    ctx.lineWidth = visibleCount > 900 ? 1.15 : 1.5;
    ctx.beginPath();
    for (let i = startIdx; i <= endIdx; i++) {
      const x = layout.xOf(i);
      const y = layout.yPrice(data.close[i]);
      if (i === startIdx) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    ctx.stroke();

    // SMA overlays
    if (showSma50) {
      ctx.strokeStyle = isDark ? "rgba(251,191,36,0.78)" : "rgba(217,119,6,0.85)";
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      for (let i = startIdx; i <= endIdx; i++) {
        const x = layout.xOf(i);
        const y = layout.yPrice(data.sma50[i]);
        if (i === startIdx) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }

    if (showSma20) {
      ctx.strokeStyle = isDark ? "rgba(56,189,248,0.85)" : "rgba(2,132,199,0.85)";
      ctx.lineWidth = 1.25;
      ctx.beginPath();
      for (let i = startIdx; i <= endIdx; i++) {
        const x = layout.xOf(i);
        const y = layout.yPrice(data.sma20[i]);
        if (i === startIdx) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();
    }

    // Regime-colored observation dots
    const dotRadius = visibleCount > 1500 ? 1.75 : visibleCount > 600 ? 2.25 : 2.9;
    for (let i = startIdx; i <= endIdx; i++) {
      const name = labels[states[i]];
      ctx.fillStyle = REGIME_COLORS[name] ?? "#94a3b8";
      ctx.beginPath();
      ctx.arc(layout.xOf(i), layout.yPrice(data.close[i]), dotRadius, 0, Math.PI * 2);
      ctx.fill();
    }

    // Highlighted event markers
    if (highlightDate) {
      const eIdx = data.dates.indexOf(highlightDate);
      if (eIdx >= startIdx && eIdx <= endIdx) {
        const ex = layout.xOf(eIdx);
        const ey = layout.yPrice(data.close[eIdx]);
        const ev = events.find((e) => e.date === highlightDate);
        ctx.save();
        ctx.strokeStyle = isDark ? "#facc15" : "#ca8a04";
        ctx.lineWidth = 1.5;
        ctx.setLineDash([3, 3]);
        ctx.beginPath();
        ctx.moveTo(ex, layout.padTop);
        ctx.lineTo(ex, layout.padTop + layout.mainHeight);
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = isDark ? "#facc15" : "#ca8a04";
        ctx.beginPath();
        ctx.arc(ex, ey, 6, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = isDark ? "#080c14" : "#ffffff";
        ctx.lineWidth = 2;
        ctx.stroke();
        if (ev) {
          ctx.font = '600 10.5px "Inter", sans-serif';
          ctx.textBaseline = "bottom";
          const label = `${ev.label} (${fmtDate(ev.date)})`;
          const tw = ctx.measureText(label).width;
          const bx = Math.min(Math.max(ex - tw / 2, layout.padLeft + 4), size.width - layout.padRight - tw - 12);
          const by = showSplit && eIdx >= splitIdx - 60 ? layout.padTop + 24 : layout.padTop + 4;
          ctx.fillStyle = isDark ? "rgba(13,19,32,0.92)" : "rgba(255,255,255,0.95)";
          ctx.fillRect(bx - 4, by, tw + 12, 20);
          ctx.fillStyle = isDark ? "#fde047" : "#a16207";
          ctx.textAlign = "left";
          ctx.fillText(label, bx + 2, by + 15);
        }
        ctx.restore();
      }
    }

    // Drawdown sub-pane
    if (showDrawdown) {
      ctx.strokeStyle = gridColor;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(layout.padLeft, layout.ddTop);
      ctx.lineTo(size.width - layout.padRight, layout.ddTop);
      ctx.stroke();

      ctx.beginPath();
      ctx.moveTo(layout.xOf(startIdx), layout.ddTop);
      for (let i = startIdx; i <= endIdx; i++) {
        ctx.lineTo(layout.xOf(i), layout.yDD(data.drawdown[i]));
      }
      ctx.lineTo(layout.xOf(endIdx), layout.ddTop);
      ctx.closePath();
      const grad = ctx.createLinearGradient(0, layout.ddTop, 0, layout.ddTop + layout.ddHeight);
      grad.addColorStop(0, "rgba(239, 68, 68, 0.14)");
      grad.addColorStop(1, "rgba(239, 68, 68, 0.42)");
      ctx.fillStyle = grad;
      ctx.fill();

      ctx.strokeStyle = "rgba(239, 68, 68, 0.85)";
      ctx.lineWidth = 1.1;
      ctx.beginPath();
      for (let i = startIdx; i <= endIdx; i++) {
        const x = layout.xOf(i);
        const y = layout.yDD(data.drawdown[i]);
        if (i === startIdx) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      }
      ctx.stroke();

      ctx.fillStyle = textColor;
      ctx.font = '10px "JetBrains Mono", ui-monospace, monospace';
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText("0%", layout.padLeft - 8, layout.ddTop + 2);
      ctx.fillText(fmtPct(layout.minDD / 2, 0), layout.padLeft - 8, layout.ddTop + layout.ddHeight / 2);
      ctx.fillText(fmtPct(layout.minDD, 0), layout.padLeft - 8, layout.ddTop + layout.ddHeight);

      ctx.textAlign = "left";
      ctx.textBaseline = "bottom";
      ctx.fillStyle = textColor;
      ctx.font = '500 10px "Inter", sans-serif';
      ctx.fillText("DRAWDOWN FROM PEAK", layout.padLeft + 4, layout.ddTop - 4);
    }

    // Crosshair hover
    if (hover && hover.idx >= startIdx && hover.idx <= endIdx) {
      const hx = layout.xOf(hover.idx);
      const hy = layout.yPrice(data.close[hover.idx]);
      ctx.save();
      ctx.strokeStyle = isDark ? "rgba(226,232,240,0.28)" : "rgba(15,23,42,0.25)";
      ctx.lineWidth = 1;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(hx, layout.padTop);
      ctx.lineTo(hx, showDrawdown ? layout.ddTop + layout.ddHeight : layout.padTop + layout.mainHeight);
      ctx.stroke();
      ctx.setLineDash([]);

      const regimeName = labels[states[hover.idx]];
      ctx.fillStyle = REGIME_COLORS[regimeName] ?? "#38bdf8";
      ctx.beginPath();
      ctx.arc(hx, hy, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = isDark ? "#080c14" : "#ffffff";
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.restore();
    }
  }, [
    data,
    summary,
    labels,
    states,
    startIdx,
    endIdx,
    visibleCount,
    size,
    layout,
    showSma20,
    showSma50,
    showSplit,
    showDrawdown,
    highlightDate,
    events,
    hover,
    theme,
  ]);

  const handleMouseMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    if (mx < layout.padLeft || mx > size.width - layout.padRight) {
      setHover(null);
      return;
    }
    const frac = (mx - layout.padLeft) / layout.plotWidth;
    const idx = Math.min(
      endIdx,
      Math.max(startIdx, Math.round(startIdx + frac * (endIdx - startIdx)))
    );
    setHover({ idx, x: mx, y: my });
  };

  const hovered = hover ? hover.idx : null;
  const tooltipLeft =
    hover && hover.x > size.width - 250 ? hover.x - 224 : (hover?.x ?? 0) + 16;

  return (
    <div ref={containerRef} className="relative w-full select-none">
      <canvas
        ref={canvasRef}
        style={{ width: size.width, height: size.height, display: "block" }}
        onMouseMove={handleMouseMove}
        onMouseLeave={() => setHover(null)}
        className="cursor-crosshair"
        aria-label={`NIFTY 50 price chart colored by ${model.toUpperCase()} detected regimes`}
        role="img"
      />
      {hovered !== null && hover && (
        <div
          className="pointer-events-none absolute top-4 z-10 w-[212px] rounded-xl border border-[var(--border-strong)] p-3 text-xs shadow-2xl backdrop-blur-md"
          style={{
            left: Math.max(8, Math.min(tooltipLeft, size.width - 220)),
            backgroundColor: "var(--tooltip-bg)",
          }}
        >
          <div className="flex items-center justify-between border-b border-[var(--border)] pb-1.5">
            <span className="font-mono-num font-semibold text-[var(--text)]">
              {fmtDate(data.dates[hovered])}
            </span>
            <span
              className="rounded px-1.5 py-0.5 text-[10px] font-medium"
              style={{
                color: REGIME_COLORS[labels[states[hovered]]],
                backgroundColor: `${REGIME_COLORS[labels[states[hovered]]]}22`,
              }}
            >
              {hovered >= summary.meta.trainObservations ? "TEST" : "TRAIN"}
            </span>
          </div>
          <div className="mt-2 space-y-1">
            <div className="flex justify-between">
              <span className="text-[var(--text-muted)]">Close</span>
              <span className="font-mono-num font-semibold text-[var(--text)]">
                {fmtPrice(data.close[hovered])}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-[var(--text-muted)]">Regime</span>
              <span
                className="font-medium"
                style={{ color: REGIME_COLORS[labels[states[hovered]]] }}
              >
                {labels[states[hovered]]}
              </span>
            </div>
            {model !== "kmeans" && (
              <div className="flex justify-between">
                <span className="text-[var(--text-muted)]">Confidence</span>
                <span className="font-mono-num text-[var(--text)]">
                  {fmtPct(
                    model === "hmm"
                      ? data.hmmProb[states[hovered]][hovered]
                      : data.gmmProb[states[hovered]][hovered],
                    1
                  )}
                </span>
              </div>
            )}
            <div className="flex justify-between">
              <span className="text-[var(--text-muted)]">Daily Ret</span>
              <span
                className={`font-mono-num ${
                  data.dailyReturn[hovered] >= 0 ? "text-emerald-400" : "text-rose-400"
                }`}
              >
                {fmtPct(data.dailyReturn[hovered], 2, true)}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-[var(--text-muted)]">Vol (20D)</span>
              <span className="font-mono-num text-[var(--text)]">
                {fmtPct(data.volatility20[hovered], 1)}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-[var(--text-muted)]">RSI (14)</span>
              <span className="font-mono-num text-[var(--text)]">
                {data.rsi14[hovered].toFixed(1)}
              </span>
            </div>
            {showDrawdown && (
              <div className="flex justify-between">
                <span className="text-[var(--text-muted)]">Drawdown</span>
                <span className="font-mono-num text-rose-400">
                  {fmtPct(data.drawdown[hovered], 2)}
                </span>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
