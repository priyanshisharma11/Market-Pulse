import { useEffect, useMemo, useRef, useState } from "react";
import { fmtDate, fmtPct, REGIME_COLORS } from "../lib/format";
import type { ModelKey, SummaryData, TimeseriesData } from "../types";

export type AxisFeatureKey =
  | "dailyReturn"
  | "volatility20"
  | "momentum20"
  | "priceSma20Ratio"
  | "rsi14";

const AXIS_META: Record<AxisFeatureKey, { label: string; isPct: boolean }> = {
  dailyReturn: { label: "Daily Return", isPct: true },
  volatility20: { label: "20D Annualized Volatility", isPct: true },
  momentum20: { label: "20D Momentum", isPct: true },
  priceSma20Ratio: { label: "Price / SMA20 Ratio", isPct: true },
  rsi14: { label: "RSI (14)", isPct: false },
};

interface ScatterExplorerProps {
  data: TimeseriesData;
  summary: SummaryData;
  model: ModelKey;
  xAxis: AxisFeatureKey;
  yAxis: AxisFeatureKey;
  theme: "dark" | "light";
}

export function ScatterExplorer({
  data,
  summary,
  model,
  xAxis,
  yAxis,
  theme,
}: ScatterExplorerProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [width, setWidth] = useState(720);
  const height = 360;
  const [hoverIdx, setHoverIdx] = useState<number | null>(null);
  const [hoverPos, setHoverPos] = useState({ x: 0, y: 0 });

  const labels = summary.models[model].labels;
  const states =
    model === "hmm" ? data.hmmState : model === "gmm" ? data.gmmState : data.kmeansState;

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      const r = entries[0]?.contentRect;
      if (r && r.width > 120) setWidth(Math.floor(r.width));
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const geometry = useMemo(() => {
    const padL = 62;
    const padR = 18;
    const padT = 16;
    const padB = 38;
    const xs = data[xAxis];
    const ys = data[yAxis];

    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (let i = 0; i < xs.length; i++) {
      if (xs[i] < minX) minX = xs[i];
      if (xs[i] > maxX) maxX = xs[i];
      if (ys[i] < minY) minY = ys[i];
      if (ys[i] > maxY) maxY = ys[i];
    }
    const px = (maxX - minX) * 0.05 || 0.01;
    const py = (maxY - minY) * 0.06 || 0.01;
    minX -= px;
    maxX += px;
    minY -= py;
    maxY += py;

    const pw = width - padL - padR;
    const ph = height - padT - padB;
    const xOf = (v: number) => padL + ((v - minX) / (maxX - minX)) * pw;
    const yOf = (v: number) => padT + (1 - (v - minY) / (maxY - minY)) * ph;

    return { padL, padR, padT, padB, pw, ph, minX, maxX, minY, maxY, xOf, yOf, xs, ys };
  }, [data, xAxis, yAxis, width]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    canvas.width = width * dpr;
    canvas.height = height * dpr;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const isDark = theme === "dark";
    const gridColor = isDark ? "rgba(148,163,184,0.09)" : "rgba(15,23,42,0.08)";
    const textColor = isDark ? "#8b9bb4" : "#64748b";
    ctx.font = '10.5px "JetBrains Mono", ui-monospace, monospace';

    // Grid & ticks
    for (let t = 0; t <= 4; t++) {
      const yv = geometry.minY + (t / 4) * (geometry.maxY - geometry.minY);
      const y = geometry.yOf(yv);
      ctx.strokeStyle = gridColor;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(geometry.padL, y);
      ctx.lineTo(width - geometry.padR, y);
      ctx.stroke();
      ctx.fillStyle = textColor;
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      ctx.fillText(
        AXIS_META[yAxis].isPct ? fmtPct(yv, 1) : yv.toFixed(0),
        geometry.padL - 8,
        y
      );

      const xv = geometry.minX + (t / 4) * (geometry.maxX - geometry.minX);
      const x = geometry.xOf(xv);
      ctx.strokeStyle = gridColor;
      ctx.beginPath();
      ctx.moveTo(x, geometry.padT);
      ctx.lineTo(x, height - geometry.padB);
      ctx.stroke();
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      ctx.fillText(
        AXIS_META[xAxis].isPct ? fmtPct(xv, 1) : xv.toFixed(0),
        x,
        height - geometry.padB + 6
      );
    }

    // Zero axes if in view
    ctx.strokeStyle = isDark ? "rgba(226,232,240,0.22)" : "rgba(15,23,42,0.2)";
    if (geometry.minX < 0 && geometry.maxX > 0) {
      const zx = geometry.xOf(0);
      ctx.beginPath();
      ctx.moveTo(zx, geometry.padT);
      ctx.lineTo(zx, height - geometry.padB);
      ctx.stroke();
    }
    if (geometry.minY < 0 && geometry.maxY > 0) {
      const zy = geometry.yOf(0);
      ctx.beginPath();
      ctx.moveTo(geometry.padL, zy);
      ctx.lineTo(width - geometry.padR, zy);
      ctx.stroke();
    }

    // Points
    ctx.globalAlpha = 0.68;
    for (let i = 0; i < geometry.xs.length; i++) {
      const color = REGIME_COLORS[labels[states[i]]] ?? "#94a3b8";
      ctx.fillStyle = color;
      ctx.beginPath();
      ctx.arc(geometry.xOf(geometry.xs[i]), geometry.yOf(geometry.ys[i]), 2.6, 0, Math.PI * 2);
      ctx.fill();
    }
    ctx.globalAlpha = 1;

    // Axis title X
    ctx.fillStyle = textColor;
    ctx.font = '500 11px "Inter", sans-serif';
    ctx.textAlign = "center";
    ctx.textBaseline = "bottom";
    ctx.fillText(AXIS_META[xAxis].label, geometry.padL + geometry.pw / 2, height - 2);

    // Highlight hovered point
    if (hoverIdx !== null) {
      const hx = geometry.xOf(geometry.xs[hoverIdx]);
      const hy = geometry.yOf(geometry.ys[hoverIdx]);
      ctx.fillStyle = REGIME_COLORS[labels[states[hoverIdx]]] ?? "#38bdf8";
      ctx.beginPath();
      ctx.arc(hx, hy, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = isDark ? "#ffffff" : "#0f172a";
      ctx.lineWidth = 2;
      ctx.stroke();
    }
  }, [geometry, labels, states, xAxis, yAxis, width, hoverIdx, theme]);

  const handleMove = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    let best = -1;
    let bestDist = 144; // 12px radius squared
    for (let i = 0; i < geometry.xs.length; i++) {
      const dx = geometry.xOf(geometry.xs[i]) - mx;
      const dy = geometry.yOf(geometry.ys[i]) - my;
      const d = dx * dx + dy * dy;
      if (d < bestDist) {
        bestDist = d;
        best = i;
      }
    }
    if (best >= 0) {
      setHoverIdx(best);
      setHoverPos({ x: mx, y: my });
    } else {
      setHoverIdx(null);
    }
  };

  return (
    <div ref={containerRef} className="relative w-full select-none">
      <canvas
        ref={canvasRef}
        style={{ width, height, display: "block" }}
        onMouseMove={handleMove}
        onMouseLeave={() => setHoverIdx(null)}
        className="cursor-crosshair"
        aria-label={`Scatter plot of ${AXIS_META[xAxis].label} versus ${AXIS_META[yAxis].label}`}
        role="img"
      />
      {hoverIdx !== null && (
        <div
          className="pointer-events-none absolute z-10 w-48 rounded-xl border border-[var(--border-strong)] p-2.5 text-xs shadow-xl backdrop-blur-md"
          style={{
            left: Math.min(Math.max(8, hoverPos.x + 14), width - 204),
            top: Math.max(8, hoverPos.y - 44),
            backgroundColor: "var(--tooltip-bg)",
          }}
        >
          <div className="flex items-center justify-between border-b border-[var(--border)] pb-1">
            <span className="font-mono-num font-semibold text-[var(--text)]">
              {fmtDate(data.dates[hoverIdx])}
            </span>
            <span
              className="text-[10px] font-medium"
              style={{ color: REGIME_COLORS[labels[states[hoverIdx]]] }}
            >
              {labels[states[hoverIdx]]}
            </span>
          </div>
          <div className="mt-1.5 space-y-0.5 font-mono-num text-[11px]">
            <div className="flex justify-between">
              <span className="text-[var(--text-muted)]">{AXIS_META[xAxis].label.split(" ")[0]}</span>
              <span className="text-[var(--text)]">
                {AXIS_META[xAxis].isPct
                  ? fmtPct(geometry.xs[hoverIdx], 2, true)
                  : geometry.xs[hoverIdx].toFixed(1)}
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-[var(--text-muted)]">{AXIS_META[yAxis].label.split(" ")[0]}</span>
              <span className="text-[var(--text)]">
                {AXIS_META[yAxis].isPct
                  ? fmtPct(geometry.ys[hoverIdx], 2)
                  : geometry.ys[hoverIdx].toFixed(1)}
              </span>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
