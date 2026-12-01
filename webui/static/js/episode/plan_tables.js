import { fmtDur, fmtFixed, fmtKm, fmtMin, fmtSigned, isNum, NONE } from "../format.js";
import { DataTable } from "../ui/table.js";
import { Vehicles } from "./encoding.js";
import { PlanStats } from "./trace_model.js";

export class RouteTable {
  constructor(container, { onIsolate, onHover, menuHost, storeKey }) {
    this.table = new DataTable(container, {
      rowKey: (row) => row.vehicle_id,
      storeKey,
      menuHost,
      onSelect: (row) => onIsolate(row.vehicle_id),
      onHover: (row) => onHover(row ? row.vehicle_id : null),
      emptyText: "No vehicles in this scenario.",
      columns: [
        { key: "vehicle_id", label: "Vehicle", render: (row) => Vehicles.swatch(row.vehicle_id, row.idle) },
        { key: "jobs", label: "Jobs", numeric: true, title: "Pickups on the route" },
        { key: "capacity", label: "Capacity", unit: "bikes", numeric: true },
        { key: "peak_load", label: "Peak load", numeric: true, render: (row) => (row.idle ? NONE : `${row.peak_load} of ${row.capacity}`), title: "Most bikes on board at once" },
        { key: "depot_visits", label: "Depot visits", numeric: true, title: "Unloading stops at the depot, one per trip" },
        { key: "hours", label: "Travel", unit: "h", numeric: true, format: (value) => fmtFixed(value, 2), bar: { value: (row) => row.hours, max: (rows) => Math.max(1e-9, ...rows.map((row) => row.hours)) }, title: "VROOM travel time of the route" },
        { key: "finish_s", label: "Back", unit: "h:mm", numeric: true, format: fmtDur, title: "Arrival at the depot at the end of the route, from the shift start" },
        { key: "slack_s", label: "Shift slack", unit: "h:mm", numeric: true, format: fmtDur, title: "Shift length minus the return time" },
        { key: "service_s", label: "Service", unit: "h:mm", numeric: true, format: fmtDur, hideable: true, hidden: true, title: "Pickup and depot service time on the route" },
        { key: "distance_m", label: "Distance", unit: "km", numeric: true, format: (value) => fmtKm(value, 1), hideable: true, hidden: true },
      ],
    });
  }

  setIsolated(vehicleId) {
    this.table.setSelected(vehicleId);
  }

  render(vehicles, routes, shiftSeconds, isolated) {
    this.table.setRows(PlanStats.vehicleRows(vehicles, routes, shiftSeconds));
    this.table.setSelected(isolated);
  }
}

export class JobTable {
  constructor(container, { onSelect, onHover }) {
    this.table = new DataTable(container, {
      rowKey: (row) => row.job_id,
      onSelect: (row) => onSelect(row.job_id),
      onHover: (row) => onHover(row ? row.job_id : null),
      emptyText: "No jobs in this scenario.",
      columns: [
        { key: "job_id", label: "Job", numeric: true },
        { key: "service_s", label: "Service", unit: "min", numeric: true, format: (value) => fmtMin(value) },
        { key: "status", label: "State" },
        { key: "vehicle", label: "Vehicle", sortValue: (row) => row.vehicle, render: (row) => (row.vehicle === null ? NONE : Vehicles.swatch(row.vehicle)) },
        { key: "added_s", label: "Added travel", unit: "min", numeric: true, format: (value) => fmtMin(value, 1), title: "Route cost growth when the job joined its vehicle" },
        { key: "reward", label: "Step reward", unit: "pts", numeric: true, format: (value) => fmtSigned(value, 3) },
        { key: "best", label: "Greedy pick", render: (row) => (row.best === undefined ? NONE : row.best === null ? "none fits" : Vehicles.swatch(row.best)), title: "The vehicle greedy insertion would have chosen on the same state" },
      ],
    });
  }

  rows(trace, frame) {
    return trace.jobs.map((job) => {
      const status = trace.status(frame, job.id);
      const step   = trace.sequential && job.id <= frame.index ? trace.steps[job.id] : null;
      return {
        job_id: job.id,
        service_s: job.service,
        status: job.id === frame.index && trace.sequential ? `${status}, current` : status,
        vehicle: trace.vehicleOf(frame, job.id),
        added_s: step && step.fitted ? step.cost_increase : null,
        reward: step ? step.reward : null,
        best: step ? step.best : undefined,
      };
    });
  }

  render(trace, frame) {
    this.table.setRows(this.rows(trace, frame));
    this.table.setSelected(trace.sequential ? frame.index : null);
  }
}

export class AssignmentMatrix {
  static cell(vehicle, joint) {
    if (vehicle === null) return `<td class="amx__cell"><span class="amx__none" title="unassigned">un</span></td>`;
    const differs = isNum(joint) && joint !== vehicle;
    return `<td class="amx__cell${differs ? " is-diff" : ""}">${Vehicles.swatch(vehicle)}</td>`;
  }

  static html(rows, jobs, agentCell) {
    const joint = rows.find((row) => row.joint);
    const head  = jobs.map((job) => `<th class="num">${job.id}</th>`).join("");
    const body  = rows.map((row) => `<tr data-lane="${row.key}"><th>${agentCell(row.key)}</th>${row.assignment.map((vehicle, index) => AssignmentMatrix.cell(vehicle, joint && !row.joint ? joint.assignment[index] : null)).join("")}</tr>`).join("");
    return `<div class="amx dtable dtable--dense dtable--static"><table><thead><tr><th>Vehicle per job</th>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
  }
}
