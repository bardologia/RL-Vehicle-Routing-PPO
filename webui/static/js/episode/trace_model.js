export class TraceModel {
  constructor(agentKey, trace) {
    if (trace.schema !== "assignment-trace-v1") throw new Error(`The ${agentKey} lane answered schema ${trace.schema}, not assignment-trace-v1.`);
    this.agentKey   = agentKey;
    this.agent      = trace.agent;
    this.seed       = trace.seed;
    this.reward     = trace.reward;
    this.scenario   = trace.scenario;
    this.steps      = trace.steps;
    this.plan       = trace.plan;
    this.joint      = trace.joint;
    this.summary    = trace.summary;
    this.sequential = trace.agent !== "vroom_joint";
    this.frames     = this.sequential ? this.stepFrames() : [this.planFrame()];
  }

  get length() {
    return this.frames.length;
  }

  get depot() {
    return this.scenario.depot;
  }

  get jobs() {
    return this.scenario.jobs;
  }

  get vehicles() {
    return this.scenario.vehicles;
  }

  stepFrames() {
    const routes     = new Map();
    const unassigned = [];
    let total        = 0;
    let regret       = 0;
    let agreed       = 0;
    const frames     = this.steps.map((step) => {
      if (step.route) routes.set(step.route.vehicle_id, step.route);
      if (!step.fitted) unassigned.push(step.job_id);
      total += step.reward;
      regret += step.regret;
      if (step.regret <= 1e-9) agreed += 1;
      return {
        index: step.index,
        step,
        routes: [...routes.values()].sort((a, b) => a.vehicle_id - b.vehicle_id),
        unassigned: [...unassigned],
        routeHours: step.route_hours,
        returnSoFar: total,
        regretSoFar: regret,
        agreed,
        returnToGo: 0,
      };
    });
    let toGo = 0;
    for (let index = frames.length - 1; index >= 0; index -= 1) {
      toGo += frames[index].step.reward;
      frames[index].returnToGo = toGo;
    }
    return frames;
  }

  planFrame() {
    return {
      index: 0,
      step: null,
      routes: [...this.plan.routes].sort((a, b) => a.vehicle_id - b.vehicle_id),
      unassigned: [...this.plan.unassigned],
      routeHours: this.summary.route_hours,
      returnSoFar: this.summary.return,
      regretSoFar: null,
      agreed: null,
      returnToGo: null,
    };
  }

  frame(index) {
    return this.frames[index] || null;
  }

  clamp(index) {
    return Math.max(0, Math.min(this.frames.length - 1, index));
  }

  status(frame, jobId) {
    if (!frame.step) return frame.unassigned.includes(jobId) ? "unassigned" : "assigned";
    if (jobId > frame.index) return "pending";
    return this.steps[jobId].fitted ? "assigned" : "unassigned";
  }

  vehicleOf(frame, jobId) {
    for (const route of frame.routes) {
      if (route.stops.some((stop) => stop.kind === "pickup" && stop.job_id === jobId)) return route.vehicle_id;
    }
    return null;
  }

  assignment() {
    const last = this.frames[this.frames.length - 1];
    return this.jobs.map((job) => this.vehicleOf(last, job.id));
  }
}

export class PlanStats {
  static pickups(route) {
    return route ? route.stops.filter((stop) => stop.kind === "pickup").length : 0;
  }

  static depotVisits(route) {
    let visits   = 0;
    let previous = null;
    for (const stop of route.stops) {
      if (stop.kind === "delivery" && previous !== "delivery") visits += 1;
      previous = stop.kind;
    }
    return visits;
  }

  static peakLoad(route) {
    return Math.max(0, ...route.stops.map((stop) => stop.load));
  }

  static vehicleRows(vehicles, routes, shiftSeconds) {
    return vehicles.map((vehicle) => {
      const route = routes.find((entry) => entry.vehicle_id === vehicle.id) || null;
      return {
        vehicle_id: vehicle.id,
        capacity: vehicle.capacity,
        idle: !route,
        jobs: PlanStats.pickups(route),
        hours: route ? route.cost / 3600 : 0,
        service_s: route ? route.service : 0,
        finish_s: route ? route.finish : null,
        slack_s: route ? shiftSeconds - route.finish : null,
        distance_m: route ? route.distance : null,
        depot_visits: route ? PlanStats.depotVisits(route) : 0,
        peak_load: route ? PlanStats.peakLoad(route) : 0,
      };
    });
  }
}

export class Polyline {
  static cache = new Map();

  static LIMIT = 600;

  static decode(text) {
    if (Polyline.cache.has(text)) return Polyline.cache.get(text);
    const points = [];
    let index    = 0;
    let lat      = 0;
    let lon      = 0;
    while (index < text.length) {
      const deltas = [0, 0].map(() => {
        let result = 0;
        let shift  = 0;
        let byte;
        do {
          byte = text.charCodeAt(index) - 63;
          index += 1;
          result |= (byte & 0x1f) << shift;
          shift += 5;
        } while (byte >= 0x20);
        return result & 1 ? ~(result >> 1) : result >> 1;
      });
      lat += deltas[0];
      lon += deltas[1];
      points.push([lat / 1e5, lon / 1e5]);
    }
    if (Polyline.cache.size > Polyline.LIMIT) Polyline.cache.clear();
    Polyline.cache.set(text, points);
    return points;
  }

  static path(route) {
    return Polyline.decode(route.geometry);
  }
}
