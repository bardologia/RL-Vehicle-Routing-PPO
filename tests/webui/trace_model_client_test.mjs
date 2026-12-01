import assert from "node:assert";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = path.join(here, "..", "..", "webui", "static", "js");
const { TraceModel, PlanStats, Polyline } = await import(pathToFileURL(path.join(root, "episode", "trace_model.js")));
const { Agents, Sources } = await import(pathToFileURL(path.join(root, "episode", "encoding.js")));

const DEPOT = [-46.64, -23.545];

function scenario() {
  return {
    schema: "assignment-scenario-v1",
    depot: DEPOT,
    vehicles: [{ id: 0, start: [-46.66, -23.55], capacity: 3 }, { id: 1, start: [-46.62, -23.54], capacity: 4 }],
    jobs: [{ id: 0, location: [-46.7, -23.56], service: 600 }, { id: 1, location: [-46.58, -23.54], service: 300 }, { id: 2, location: [-46.9, -23.1], service: 600 }],
    shift_seconds: 18000,
    depot_service: 120,
  };
}

function route(vehicle, jobs, cost) {
  const stops = [];
  for (const job of jobs) stops.push({ job_id: job, kind: "pickup", location: [0, 0], arrival: 100, service: 600, load: 1 });
  for (const job of jobs) stops.push({ job_id: job, kind: "delivery", location: DEPOT, arrival: 900, service: 120, load: 0 });
  return { vehicle_id: vehicle, stops, start: [0, 0], end: DEPOT, cost, duration: cost, service: 720, finish: cost + 720, geometry: "_p~iF~ps|U_ulLnnqC_mqNvxq`@", distance: 1000 };
}

function sequentialTrace() {
  const plan = { schema: "assignment-state-v1", routes: [route(0, [0], 1800), route(1, [1], 900)], unassigned: [2] };
  return {
    schema: "assignment-trace-v1",
    agent: "model",
    seed: 3,
    reward: { cost_scale_seconds: 3600, unassigned_penalty: 2 },
    scenario: scenario(),
    steps: [
      { index: 0, job_id: 0, vehicle: 0, fitted: true, probabilities: [0.8, 0.2], value: -3, probes: [1800, 2400], best: 0, cost_increase: 1800, reward: -0.5, regret: 0, route_hours: 0.5, unassigned: 0, route: route(0, [0], 1800) },
      { index: 1, job_id: 1, vehicle: 1, fitted: true, probabilities: [0.4, 0.6], value: -2.4, probes: [1200, 900], best: 1, cost_increase: 900, reward: -0.25, regret: 0, route_hours: 0.75, unassigned: 0, route: route(1, [1], 900) },
      { index: 2, job_id: 2, vehicle: 0, fitted: false, probabilities: [0.9, 0.1], value: -2, probes: [null, null], best: null, cost_increase: 0, reward: -2, regret: 0, route_hours: 0.75, unassigned: 1, route: null },
    ],
    plan,
    joint: plan,
    summary: { return: -2.75, route_hours: 0.75, unassigned: 1, joint_return: -2.75, joint_route_hours: 0.75, joint_unassigned: 1, gap_pct: 0, agreement: 1, regret: 0 },
  };
}

function jointTrace() {
  const trace = sequentialTrace();
  return { ...trace, agent: "vroom_joint", steps: [], summary: { ...trace.summary, agreement: null, regret: null } };
}

const tests = {
  "a sequential trace yields one frame per job with the plan rebuilt from the chosen routes"() {
    const trace = new TraceModel("model~run~greedy", sequentialTrace());
    assert.equal(trace.length, 3);
    assert.deepEqual(trace.frame(0).routes.map((entry) => entry.vehicle_id), [0]);
    assert.deepEqual(trace.frame(1).routes.map((entry) => entry.vehicle_id), [0, 1]);
    assert.deepEqual(trace.frame(2).routes.map((entry) => entry.vehicle_id), [0, 1]);
    assert.deepEqual(trace.frame(2).unassigned, [2]);
  },

  "returns so far and to go add up to the episode return at every step"() {
    const trace = new TraceModel("model~run~greedy", sequentialTrace());
    for (const frame of trace.frames) {
      const before = frame.returnSoFar - frame.step.reward;
      assert.ok(Math.abs(before + frame.returnToGo - trace.summary.return) < 1e-9);
    }
    assert.ok(Math.abs(trace.frame(2).returnSoFar - -2.75) < 1e-9);
  },

  "job statuses follow the presentation order"() {
    const trace = new TraceModel("random", sequentialTrace());
    const first = trace.frame(0);
    assert.deepEqual([0, 1, 2].map((id) => trace.status(first, id)), ["assigned", "pending", "pending"]);
    const last = trace.frame(2);
    assert.deepEqual([0, 1, 2].map((id) => trace.status(last, id)), ["assigned", "assigned", "unassigned"]);
  },

  "the assignment reads the vehicle of every job from the final plan"() {
    const trace = new TraceModel("random", sequentialTrace());
    assert.deepEqual(trace.assignment(), [0, 1, null]);
  },

  "a VROOM joint trace has a single plan frame"() {
    const trace = new TraceModel("vroom_joint", jointTrace());
    assert.equal(trace.sequential, false);
    assert.equal(trace.length, 1);
    assert.equal(trace.frame(0).step, null);
    assert.equal(trace.status(trace.frame(0), 2), "unassigned");
    assert.equal(trace.clamp(5), 0);
  },

  "another trace schema is refused"() {
    assert.throws(() => new TraceModel("model~run~greedy", { ...sequentialTrace(), schema: "old" }), /assignment-trace-v1/);
  },

  "vehicle rows count pickups, depot visits and the shift slack"() {
    const rows = PlanStats.vehicleRows(scenario().vehicles, [route(1, [0, 1], 3600)], 18000);
    assert.equal(rows[0].idle, true);
    assert.equal(rows[1].jobs, 2);
    assert.equal(rows[1].depot_visits, 1);
    assert.equal(rows[1].slack_s, 18000 - (3600 + 720));
    assert.equal(rows[1].hours, 1);
  },

  "the polyline decoder reads Google precision 5 into latitude and longitude"() {
    const points = Polyline.decode("_p~iF~ps|U_ulLnnqC_mqNvxq`@");
    assert.deepEqual(points, [[38.5, -120.2], [40.7, -120.95], [43.252, -126.453]]);
  },

  "lane keys parse, label, sort and rebuild"() {
    assert.deepEqual(Agents.parse("model~simp_smoke~sampled"), { agent: "model", run: "simp_smoke", sampled: true });
    assert.equal(Agents.label("model~simp_smoke~greedy"), "model simp_smoke");
    assert.equal(Agents.label("greedy_insertion"), "greedy insertion");
    assert.deepEqual(Agents.sort(["vroom_joint", "nearest", "model~a~greedy", "random", "greedy_insertion"]), ["model~a~greedy", "random", "nearest", "greedy_insertion", "vroom_joint"]);
    assert.equal(Agents.key({ agent: "model", run_name: "a", greedy: false }), "model~a~sampled");
    assert.equal(Agents.sequential("vroom_joint"), false);
  },

  "sources describe every recording kind"() {
    assert.equal(Sources.short({ kind: "seed", seed: 7 }), "seed 7");
    assert.equal(Sources.short({ kind: "evaluation", run: "r", report_seed: 1, index: 3 }, true), "r, scenario 3");
    assert.equal(Sources.short({ kind: "scenario", name: null, seed: 0 }), "Lab scenario");
  },
};

let failed = 0;
for (const [name, run] of Object.entries(tests)) {
  try {
    await run();
    process.stdout.write(`ok   ${name}\n`);
  } catch (error) {
    failed += 1;
    process.stdout.write(`FAIL ${name}\n     ${error.message}\n`);
  }
}
process.stdout.write(failed ? `${failed} failing\n` : `all ${Object.keys(tests).length} passing\n`);
process.exit(failed ? 1 : 0);
