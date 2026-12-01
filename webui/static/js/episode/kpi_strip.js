import { fmtFixed, fmtSigned, fmtSignedInt, signClass } from "../format.js";
import { kpiRow } from "../ui/kpi.js";

export class KpiStrip {
  static stepTiles(trace, frame) {
    const step    = frame.step;
    const summary = trace.summary;
    return [
      { key: "return", label: "Return", unit: "pts", value: fmtSigned(frame.returnSoFar, 2), tone: signClass(frame.returnSoFar), ch: 6, deltaPrev: fmtSigned(step.reward, 3), sub: `final ${fmtSigned(summary.return, 2)}`, title: "Summed step rewards up to this step: minus route hours, minus the penalty for every job that did not fit." },
      { key: "route_hours", label: "Route hours", unit: "h", value: fmtFixed(frame.routeHours, 2), ch: 5, deltaPrev: step.fitted ? `+${fmtFixed(step.cost_increase / 3600, 3)}` : "+0.000", sub: `final ${fmtFixed(summary.route_hours, 2)}`, title: "VROOM travel time of every route after this step." },
      { key: "unassigned", label: "Unassigned", unit: "jobs", value: String(step.unassigned), ch: 2, deltaPrev: fmtSignedInt(step.fitted ? 0 : 1), sub: `final ${summary.unassigned}`, title: "Jobs that did not fit the vehicle the agent chose, up to this step." },
      { key: "regret", label: "Regret", unit: "pts", value: fmtFixed(frame.regretSoFar, 2), ch: 5, deltaPrev: `+${fmtFixed(step.regret, 3)}`, sub: `greedy pick ${frame.agreed} of ${frame.index + 1}`, title: "Summed one-step regret: the best step reward over the vehicles minus the reward taken." },
    ];
  }

  static planTiles(trace) {
    const summary = trace.summary;
    const used    = trace.plan.routes.length;
    return [
      { key: "return", label: "Return", unit: "pts", value: fmtSigned(summary.return, 2), tone: signClass(summary.return), ch: 6, title: "Minus the route hours, minus the penalty for every unassigned job." },
      { key: "route_hours", label: "Route hours", unit: "h", value: fmtFixed(summary.route_hours, 2), ch: 5, title: "VROOM travel time of every route of the joint plan." },
      { key: "unassigned", label: "Unassigned", unit: "jobs", value: String(summary.unassigned), ch: 2, title: "Jobs the joint solve could not place." },
      { key: "vehicles", label: "Vehicles used", unit: `of ${trace.vehicles.length}`, value: String(used), ch: 2, title: "VROOM leaves a vehicle unused when that is cheaper." },
    ];
  }

  static html(trace, frame) {
    const tiles = trace.sequential ? KpiStrip.stepTiles(trace, frame) : KpiStrip.planTiles(trace);
    return kpiRow(tiles, { strip: true, columns: tiles.length });
  }
}
