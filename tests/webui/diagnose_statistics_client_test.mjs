import assert from "node:assert";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.join(here, "..", "..", "webui", "static", "js");
const { Student, ScenarioGroups } = await import(pathToFileURL(path.join(root, "diagnose", "statistics.js")));

const SCIPY_T975 = [[1, 12.7062], [3, 3.1824], [5, 2.5706], [11, 2.201], [17, 2.1098], [30, 2.0423], [45, 2.0141], [100, 1.984], [199, 1.972], [500, 1.9647], [5000, 1.9604]];

function scenario(index, vehicles, jobs, model, greedy) {
  return { index, seed: 1000000 + index, jobs, vehicles, return: { model, greedy_insertion: greedy } };
}

function report() {
  return {
    meta: { env: { jobs_min: 6, jobs_max: 20 } },
    scenarios: [scenario(0, 2, 6, -3.0, -3.2), scenario(1, 2, 12, -4.0, -4.5), scenario(2, 3, 18, -5.0, -4.6), scenario(3, 4, 9, -2.0, -2.1), scenario(4, 3, 14, -4.2, -4.4)],
  };
}

const cases = [
  ["the t quantile matches scipy within 0.002", () => {
    for (const [df, expected] of SCIPY_T975) assert.ok(Math.abs(Student.quantile(df) - expected) < 0.002, `df ${df}: ${Student.quantile(df)} against ${expected}`);
  }],
  ["the quantile is undefined below one degree of freedom", () => {
    assert.strictEqual(Student.quantile(0), null);
  }],
  ["the interval of a sample matches scipy", () => {
    const interval = Student.interval([0.3, -0.1, 0.5, 0.2, -0.4, 0.25, 0.1]);
    assert.ok(Math.abs(interval.mean - 0.121429) < 1e-5);
    assert.ok(Math.abs(interval.low + 0.150652) < 1e-4);
    assert.ok(Math.abs(interval.high - 0.393509) < 1e-4);
    assert.strictEqual(interval.n, 7);
  }],
  ["one value has a mean and no interval", () => {
    assert.deepStrictEqual(Student.interval([0.4]), { mean: 0.4, low: null, high: null, n: 1 });
  }],
  ["an interval around a mean uses n minus one degrees of freedom", () => {
    const { low, high } = Student.around(-4.2, 0.1, 200);
    assert.ok(Math.abs(high - low - 2 * 0.1 * 1.972) < 1e-3);
    assert.deepStrictEqual(Student.around(-4.2, 0.1, 1), { low: null, high: null });
  }],
  ["job bands split the configured range in three", () => {
    assert.deepStrictEqual(ScenarioGroups.bands(report().meta), [[6, 10], [11, 15], [16, 20]]);
    assert.deepStrictEqual(ScenarioGroups.bands({ env: { jobs_min: 4, jobs_max: 4 } }), [[4, 4]]);
  }],
  ["group rows hold the paired difference per fleet size and job band", () => {
    const rows = ScenarioGroups.rows(report());
    assert.deepStrictEqual(rows.map((row) => row.label), ["all scenarios", "2 vehicles", "3 vehicles", "4 vehicles", "6 to 10 jobs", "11 to 15 jobs", "16 to 20 jobs"]);
    assert.deepStrictEqual(rows.map((row) => row.n), [5, 2, 2, 1, 2, 2, 1]);
    assert.ok(Math.abs(rows[0].mean - (0.2 + 0.5 - 0.4 + 0.1 + 0.2) / 5) < 1e-9);
    assert.ok(Math.abs(rows[1].mean - 0.35) < 1e-9);
    assert.strictEqual(rows[3].lo, null);
    assert.ok(rows[0].lo < rows[0].mean && rows[0].mean < rows[0].hi);
  }],
];

let failed = 0;
for (const [name, run] of cases) {
  try {
    run();
    process.stdout.write(`ok   ${name}\n`);
  } catch (error) {
    failed += 1;
    process.stdout.write(`FAIL ${name}\n     ${error.message}\n`);
  }
}
if (failed) {
  process.stdout.write(`${failed} of ${cases.length} failing\n`);
  process.exit(1);
}
process.stdout.write(`all ${cases.length} passing\n`);
