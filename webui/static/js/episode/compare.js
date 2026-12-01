import { fmtFixed, fmtPct, fmtSigned, isNum, NONE, signClass } from "../format.js";
import { DataTable } from "../ui/table.js";
import { Agents } from "./encoding.js";
import { AssignmentMatrix } from "./plan_tables.js";

export class Compare {
  constructor(container, { menuHost, storeKey, onSelect, matrix }) {
    this.container = container;
    this.onSelect  = onSelect || null;
    this.matrix    = matrix !== false;
    container.innerHTML = `<div class="cmp"><p class="drawer__empty" data-role="empty" hidden>No lane has finished yet.</p><div data-role="table"></div><div class="cmp__matrix" data-role="matrix"></div></div>`;
    this.emptyNode  = container.querySelector("[data-role=empty]");
    this.matrixNode = container.querySelector("[data-role=matrix]");
    this.matrixNode.addEventListener("click", (event) => {
      const row = event.target.closest("tr[data-lane]");
      if (row && this.onSelect) this.onSelect(row.dataset.lane);
    });
    this.table = new DataTable(container.querySelector("[data-role=table]"), {
      rowKey: (row) => row.key,
      storeKey,
      menuHost,
      onSelect: (row) => this.onSelect && this.onSelect(row.key),
      sort: { key: "key", descending: false },
      columns: [
        { key: "key", label: "Agent", sortValue: (row) => Agents.order(row.key), render: (row) => Agents.chip(row.key) },
        { key: "return", label: "Return", unit: "pts", numeric: true, render: (row) => `<span class="strong ${signClass(row.return)}">${fmtSigned(row.return, 2)}</span>` },
        { key: "route_hours", label: "Route hours", unit: "h", numeric: true, format: (value) => fmtFixed(value, 2) },
        { key: "unassigned", label: "Unassigned", unit: "jobs", numeric: true },
        { key: "gap_pct", label: "Gap", unit: "%", numeric: true, format: (value) => fmtSigned(value, 1), title: "Route hours over the VROOM joint plan, in percent; an agent that leaves jobs unassigned drives less" },
        { key: "match", label: "As joint", numeric: true, render: (row) => (isNum(row.match) ? fmtPct(row.match) : NONE), title: "Share of jobs on the same vehicle as in the VROOM joint plan" },
        { key: "agreement", label: "Greedy picks", numeric: true, render: (row) => (isNum(row.agreement) ? fmtPct(row.agreement) : NONE), title: "Share of steps with zero one-step regret", hideable: true },
        { key: "regret", label: "Regret", unit: "pts", numeric: true, format: (value) => fmtFixed(value, 2), title: "Summed one-step regret", hideable: true },
        { key: "elapsed_s", label: "Recorded in", unit: "s", numeric: true, format: (value) => fmtFixed(value, 1), hideable: true, hidden: true },
      ],
    });
  }

  static rows(lanes) {
    const joint     = lanes.find((lane) => !lane.trace.sequential);
    const reference = joint ? joint.trace.assignment() : null;
    return lanes.map((lane) => {
      const summary    = lane.trace.summary;
      const assignment = lane.trace.assignment();
      const match      = reference ? assignment.filter((vehicle, index) => vehicle !== null && vehicle === reference[index]).length / Math.max(1, assignment.length) : null;
      return { key: lane.key, joint: !lane.trace.sequential, assignment, return: summary.return, route_hours: summary.route_hours, unassigned: summary.unassigned, gap_pct: summary.gap_pct, match, agreement: summary.agreement, regret: summary.regret, elapsed_s: lane.info.elapsed_s };
    });
  }

  static note(lanes) {
    const ready = lanes.filter((lane) => lane.trace);
    return ready.length ? `${ready.length} of ${lanes.length} lanes, return in pts` : "";
  }

  static info() {
    return `<p>Every lane plays the same scenario: the same depot, vehicles and jobs, presented in the same order. The return is minus the route hours, minus the penalty for every job that did not fit.</p><p>Vehicle per job: the vehicle each agent put each job on. An outlined cell differs from the VROOM joint plan; un marks a job that did not fit.</p>`;
  }

  render(lanes, selectedKey) {
    const ready                 = lanes.filter((lane) => lane.trace);
    this.emptyNode.hidden       = ready.length > 0;
    this.table.container.hidden = !ready.length;
    if (!ready.length) {
      this.matrixNode.innerHTML = "";
      return;
    }
    const rows = Compare.rows(ready);
    this.table.setRows(rows);
    this.table.setSelected(selectedKey);
    this.matrixNode.innerHTML = this.matrix ? AssignmentMatrix.html(rows, ready[0].trace.jobs, (key) => `<span class="amx__agent">${Agents.chip(key)}</span>`) : "";
    for (const row of this.matrixNode.querySelectorAll("tr[data-lane]")) row.classList.toggle("is-current", row.dataset.lane === selectedKey);
  }
}
