import { isNum, plural } from "../format.js";

export class Student {
  static TABLE = [[1, 12.706], [2, 4.303], [3, 3.182], [4, 2.776], [5, 2.571], [6, 2.447], [7, 2.365], [8, 2.306], [9, 2.262], [10, 2.228], [12, 2.179], [15, 2.131], [20, 2.086], [25, 2.06], [30, 2.042], [40, 2.021], [60, 2.0], [120, 1.98]];

  static quantile(df) {
    if (df < 1) return null;
    const table = Student.TABLE;
    if (df >= table[table.length - 1][0]) return 1.96 + (table[table.length - 1][1] - 1.96) * (table[table.length - 1][0] / df);
    const upper = table.findIndex(([at]) => at >= df);
    const [d1, t1] = table[upper];
    if (d1 === df || upper === 0) return t1;
    const [d0, t0] = table[upper - 1];
    return t0 + (t1 - t0) * ((1 / df - 1 / d0) / (1 / d1 - 1 / d0));
  }

  static interval(values) {
    const n    = values.length;
    const mean = n ? values.reduce((sum, value) => sum + value, 0) / n : null;
    if (n < 2) return { mean, low: null, high: null, n };
    const sd   = Math.sqrt(values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / (n - 1));
    const half = Student.quantile(n - 1) * (sd / Math.sqrt(n));
    return { mean, low: mean - half, high: mean + half, n };
  }

  static around(mean, sem, n) {
    if (!isNum(sem) || n < 2) return { low: null, high: null };
    const half = Student.quantile(n - 1) * sem;
    return { low: mean - half, high: mean + half };
  }
}

export class ScenarioGroups {
  static bands(meta) {
    const lo    = meta.env.jobs_min;
    const hi    = meta.env.jobs_max;
    const width = Math.max(1, Math.ceil((hi - lo + 1) / 3));
    const bands = [];
    for (let start = lo; start <= hi; start += width) bands.push([start, Math.min(hi, start + width - 1)]);
    return bands;
  }

  static rows(report) {
    const difference = (scenario) => scenario.return.model - scenario.return.greedy_insertion;
    const row        = (label, scenarios) => {
      const interval = Student.interval(scenarios.map(difference));
      return { label, mean: interval.mean, lo: interval.low, hi: interval.high, n: interval.n, style: "model" };
    };
    const fleets  = [...new Set(report.scenarios.map((scenario) => scenario.vehicles))].sort((a, b) => a - b);
    const byFleet = fleets.map((size) => row(plural(size, "vehicle"), report.scenarios.filter((scenario) => scenario.vehicles === size)));
    const byJobs  = ScenarioGroups.bands(report.meta).map(([lo, hi]) => [lo, hi, report.scenarios.filter((scenario) => scenario.jobs >= lo && scenario.jobs <= hi)]).filter(([, , scenarios]) => scenarios.length).map(([lo, hi, scenarios]) => row(lo === hi ? plural(lo, "job") : `${lo} to ${hi} jobs`, scenarios));
    return [row("all scenarios", report.scenarios), ...byFleet, ...byJobs];
  }
}
