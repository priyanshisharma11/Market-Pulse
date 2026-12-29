/**
 * Exact discrete-time Markov chain utilities for the HMM Horizon Simulator.
 * Computes pi(t + h) = pi(t) * A^h in real time inside the browser.
 */

export function normalizeVector(v: number[]): number[] {
  const clamped = v.map((x) => Math.max(0, Number.isFinite(x) ? x : 0));
  const total = clamped.reduce((a, b) => a + b, 0);
  if (total <= 0) return v.map(() => 1 / v.length);
  return clamped.map((x) => x / total);
}

export function multiplyVecMatrix(v: number[], m: number[][]): number[] {
  const n = m.length;
  const out = new Array<number>(n).fill(0);
  for (let j = 0; j < n; j++) {
    let sum = 0;
    for (let i = 0; i < n; i++) {
      sum += v[i] * m[i][j];
    }
    out[j] = sum;
  }
  return normalizeVector(out);
}

export function propagateDistribution(
  initial: number[],
  transitionMatrix: number[][],
  maxHorizon: number,
  labels: string[]
): Array<{ day: number } & Record<string, number>> {
  let current = normalizeVector(initial);
  const series: Array<{ day: number } & Record<string, number>> = [];

  for (let h = 0; h <= maxHorizon; h++) {
    const row: { day: number } & Record<string, number> = { day: h } as {
      day: number;
    } & Record<string, number>;
    labels.forEach((lbl, i) => {
      row[lbl] = current[i];
    });
    series.push(row);
    current = multiplyVecMatrix(current, transitionMatrix);
  }

  return series;
}

export function getDistributionAtHorizon(
  initial: number[],
  transitionMatrix: number[][],
  horizon: number
): number[] {
  let current = normalizeVector(initial);
  for (let h = 0; h < horizon; h++) {
    current = multiplyVecMatrix(current, transitionMatrix);
  }
  return current;
}
