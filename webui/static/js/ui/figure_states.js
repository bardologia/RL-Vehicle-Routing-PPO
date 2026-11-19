import { Agents } from "../episode/encoding.js";
import { isNum } from "../format.js";

export class FigureStates {
  static write(figure, state) {
    if (!figure) return;
    const key = JSON.stringify(state);
    if (figure.dataset.stateKey === key && figure.state !== undefined) return;
    figure.dataset.stateKey = key;
    figure.state = state;
  }

  static plans(report) {
    if (!report) return { mine: 0, others: 0, alarm: false };
    const agents = report.agents;
    const floor = Math.min(...Object.values(agents).map((agent) => agent.mean_return));
    const paired = agents.model.paired;
    return { mine: agents.model.mean_return - floor, others: agents.greedy_insertion.mean_return - floor, alarm: paired.high < 0 };
  }

  static checkpoints(runs, selected) {
    const ordered = [...runs].sort((a, b) => b.mtime - a.mtime);
    let picked = ordered.slice(0, 8);
    const chosen = ordered.find((run) => run.name === selected);
    if (chosen && !picked.includes(chosen)) picked = [...picked.slice(0, 7), chosen];
    const progress = (run) => (run.progress && run.progress.updates > 0 ? Math.max(0, Math.min(1, run.progress.update / run.progress.updates)) : 0);
    const slots = picked.map((run) => ({ state: !run.has_checkpoint ? "none" : run.loadable ? "loadable" : "incompatible", report: run.reports.length > 0, progress: progress(run) }));
    const index = picked.findIndex((run) => run.name === selected);
    return { names: picked.map((run) => run.name), state: { slots, selected: index < 0 ? null : index } };
  }

  static queue(jobs) {
    const count = (...states) => jobs.filter((job) => states.includes(job.status)).length;
    return { running: count("running"), queued: count("queued", "pending", "scheduled"), finished: count("finished"), failed: count("failed", "stopped", "cancelled", "error") };
  }

  static diverge(report) {
    if (!report) return { gap: 0, wins: null, baseline: false };
    const paired = report.agents.model.paired;
    const scale = Math.max(Math.abs(paired.low), Math.abs(paired.high), 1e-9);
    return { gap: Math.max(-1, Math.min(1, paired.mean / scale)), wins: paired.n ? paired.wins / paired.n : null, baseline: true };
  }

  static share(report) {
    if (!report) return { routes: [], unassigned: 0, idle: 0, solving: false };
    const shares = report.model.vehicle_share.slice(0, 4);
    const jobs = report.scenarios.reduce((sum, scenario) => sum + scenario.jobs, 0) / Math.max(1, report.scenarios.length);
    const unassigned = report.scenarios.reduce((sum, scenario) => sum + scenario.unassigned.model, 0);
    const used = shares.filter((share) => share > 0);
    return { routes: used.map((share) => ({ stops: Math.round(share * jobs), drive: Math.min(1, share) })), unassigned, idle: shares.length - used.length, solving: false };
  }

  static insert(stops, unassigned, unfit) {
    return { operator: 0, stops: Math.min(40, stops), unassigned, wasted: Boolean(unfit), commit: false };
  }

  static recording(episode) {
    if (!episode) return { lanes: [], rounds: null };
    const keys = Agents.sort(Object.keys(episode.lanes)).filter((key) => Agents.sequential(key)).slice(0, 4);
    return { lanes: keys.map((key) => FigureStates.lane(episode.lanes[key].status, episode.lanes[key].status === "finished" ? episode.jobs : 0, episode.jobs)), rounds: null };
  }

  static lane(status, frames, total) {
    const known = ["queued", "running", "finished", "failed", "cancelled"];
    return { frames: Math.round(frames), total: total && total > 0 ? Math.round(total) : null, status: known.includes(status) ? status : "queued" };
  }

  static training(values, live) {
    const finite = (values || []).filter(isNum);
    if (!finite.length) return { values: Array(24).fill(null), best: null, live: Boolean(live) };
    const n = values.length;
    const bins = Array.from({ length: 24 }, (_, b) => {
      const from = Math.floor((b * n) / 24);
      const to = Math.max(from + 1, Math.floor(((b + 1) * n) / 24));
      const slice = values.slice(from, Math.min(n, to)).filter(isNum);
      if (slice.length) return slice.reduce((a, c) => a + c, 0) / slice.length;
      const at = Math.min(n - 1, Math.round(((b + 0.5) * n) / 24 - 0.5));
      return isNum(values[at]) ? values[at] : null;
    });
    const present = bins.filter(isNum);
    const lo = Math.min(...present);
    const hi = Math.max(...present);
    const scaled = bins.map((value) => (value === null ? null : hi > lo ? (value - lo) / (hi - lo) : 0.5));
    let best = null;
    scaled.forEach((value, k) => {
      if (value !== null && (best === null || value > scaled[best])) best = k;
    });
    return { values: scaled, best, live: Boolean(live) };
  }

  static fleet(vehicles, routes, unassigned, solving) {
    if (!routes) return { routes: vehicles.slice(0, 4).map(() => ({ stops: 0, drive: 0 })), unassigned, idle: 0, solving: Boolean(solving) };
    const total = routes.reduce((sum, route) => sum + route.cost, 0);
    const shown = routes.slice(0, 4).map((route) => ({ stops: route.stops.filter((stop) => stop.kind === "pickup").length, drive: total > 0 ? Math.max(0, Math.min(1, route.cost / total)) : 0 }));
    return { routes: shown, unassigned, idle: Math.min(4, Math.max(0, vehicles.length - routes.length)), solving: Boolean(solving) };
  }
}
