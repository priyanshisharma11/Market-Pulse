export type ModelKey = "hmm" | "gmm" | "kmeans";
export type TabKey = "overview" | "forecast" | "models" | "indicators" | "data";
export type TimeframeKey = "6M" | "1Y" | "3Y" | "5Y" | "ALL";

export interface RegimeProfile {
  id: number;
  regime: string;
  count: number;
  share: number;
  avgDailyReturn: number;
  annualizedReturn: number;
  avgVolatility: number;
  avgMomentum20: number;
  avgPriceSma20Ratio: number;
  avgRsi14: number;
  sharpeProxy: number;
  minDailyReturn: number;
  maxDailyReturn: number;
  winRate: number;
}

export interface RunLengthStat {
  episodes: number;
  avgDays: number;
  medianDays: number;
  maxDays: number;
}

export interface MarketEvent {
  label: string;
  date: string;
  close: number;
  dailyReturn: number;
  volatility20: number;
  rsi14: number;
  regime: string;
  description: string;
}

export interface SummaryData {
  meta: {
    asset: string;
    ticker: string;
    totalObservations: number;
    trainObservations: number;
    testObservations: number;
    startDate: string;
    endDate: string;
    splitDate: string;
    yearsCovered: number;
    features: string[];
    transitionMatrixSource: string;
  };
  snapshot: {
    date: string;
    close: number;
    prevClose: number;
    dailyChange: number;
    dailyReturn: number;
    volatility20: number;
    momentum20: number;
    priceSma20Ratio: number;
    sma20: number;
    sma50: number;
    rsi14: number;
    drawdown: number;
    hmmRegime: string;
    hmmState: number;
    hmmConfidence: number;
    currentStreakDays: number;
    gmmRegime: string;
    gmmConfidence: number;
    kmeansRegime: string;
    cagr: number;
    totalReturn: number;
    maxDrawdown: number;
    maxDrawdownDate: string;
    allTimeHigh: number;
    allTimeHighDate: string;
    avgAnnualizedVol: number;
    currentProbabilities: Record<string, number>;
  };
  models: {
    hmm: {
      labels: string[];
      profiles: RegimeProfile[];
      runLengths: Record<string, RunLengthStat>;
      expectedDurations: Record<string, number>;
      stationaryDistribution: Record<string, number>;
      transitionMatrix: number[][];
      observedTransitionCounts: number[][];
    };
    gmm: {
      labels: string[];
      profiles: RegimeProfile[];
      runLengths: Record<string, RunLengthStat>;
    };
    kmeans: {
      labels: string[];
      profiles: RegimeProfile[];
      runLengths: Record<string, RunLengthStat>;
    };
  };
  forecast: {
    horizons: Array<{
      label: string;
      days: number;
      probabilities: Record<string, number>;
    }>;
    curve: Array<{ day: number } & Record<string, number>>;
  };
  evaluation: {
    comparison: Array<{
      model: string;
      testSilhouette: number | null;
      testLogScore: number | null;
    }>;
    agreement: {
      hmmVsGmmFull: number;
      hmmVsKmeansFull: number;
      gmmVsKmeansFull: number;
      hmmVsGmmTest: number;
      hmmVsKmeansTest: number;
      gmmVsKmeansTest: number;
    };
    testDistribution: Record<ModelKey, Record<string, number>>;
    correlation: {
      features: string[];
      matrix: number[][];
    };
  };
  events: MarketEvent[];
}

export interface TimeseriesData {
  dates: string[];
  close: number[];
  open: number[];
  high: number[];
  low: number[];
  sma20: number[];
  sma50: number[];
  dailyReturn: number[];
  volatility20: number[];
  momentum20: number[];
  priceSma20Ratio: number[];
  rsi14: number[];
  drawdown: number[];
  hmmState: number[];
  hmmProb: number[][];
  gmmState: number[];
  gmmProb: number[][];
  kmeansState: number[];
}

export interface AnnualDataItem {
  year: string;
  return: number;
  avgVolatility: number;
  dominantRegime: string;
  days: number;
  regimeCounts: Record<string, number>;
}
