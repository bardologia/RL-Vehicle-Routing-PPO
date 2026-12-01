import { esc, fmtFixed, fmtMin, fmtPct, fmtSigned, isNum, signClass } from "../format.js";
import { statusChip } from "../ui/status.js";
import { tooltip, Tooltip } from "../ui/tooltip.js";
import { Agents, Vehicles } from "./encoding.js";

export class Timeline {
  static LABEL_W      = 208;
  static VALUE_W      = 72;
  static CELL_MAX     = 200;
  static HEAD_H       = 24;
  static LANE_H       = 30;
  static LANE_H_SHORT = 22;
  static COMPACT      = "(max-width: 1500px), (max-height: 860px)";

  constructor(container, { onSelect }) {
    this.container = container;
    this.onSelect  = onSelect;
    this.state     = null;
    container.classList.add("timeline");
    container.addEventListener("click", (event) => {
      const cell = event.target instanceof Element ? event.target.closest("[data-step]") : null;
      if (cell) {
        this.onSelect(cell.dataset.lane, Number(cell.dataset.step));
        return;
      }
      const lane = event.target instanceof Element ? event.target.closest("[data-lanehead]") : null;
      if (lane) this.onSelect(lane.dataset.lanehead, null);
    });
    tooltip.bind(container, "[data-step]", (target) => this.describe(target.dataset.lane, Number(target.dataset.step)));
    this.observer = new ResizeObserver(() => {
      if (this.state) this.render(this.state);
    });
    this.observer.observe(container);
  }

  describe(laneKey, index) {
    const lane = this.state.lanes.find((entry) => entry.key === laneKey);
    if (!lane || !lane.trace) return null;
    const trace = lane.trace;
    if (!trace.sequential) {
      const summary = trace.summary;
      return Tooltip.rows(`${esc(Agents.label(laneKey))}: one joint solve`, [["route hours", `${fmtFixed(summary.route_hours, 2)} h`], ["unassigned", summary.unassigned], ["return", fmtSigned(summary.return, 2)]]);
    }
    const frame  = trace.frame(index);
    const step   = frame.step;
    const chosen = isNum(step.probabilities && step.probabilities[step.vehicle]) ? step.probabilities[step.vehicle] : null;
    return Tooltip.rows(`${esc(Agents.label(laneKey))}: job ${step.job_id} ${step.fitted ? "to" : "does not fit"} vehicle ${step.vehicle}`, [
      ["added travel", step.fitted ? `${fmtMin(step.cost_increase, 1)} min` : "none, unassigned"],
      ["step reward", fmtSigned(step.reward, 3)],
      ["one-step regret", fmtFixed(step.regret, 3)],
      ["greedy pick", step.best === null ? "no vehicle fits" : `vehicle ${step.best}`],
      chosen === null ? null : ["policy probability", fmtPct(chosen, 1)],
      ["route hours so far", `${fmtFixed(frame.routeHours, 2)} h`],
      ["unassigned so far", step.unassigned],
    ]);
  }

  static columns(lanes, jobs) {
    return Math.max(jobs, ...lanes.map((lane) => (lane.trace && lane.trace.sequential ? lane.trace.length : 0)), 1);
  }

  scales(lanes) {
    let cost  = 300;
    let hours = 0.5;
    for (const lane of lanes) {
      if (!lane.trace) continue;
      hours = Math.max(hours, lane.trace.summary.route_hours);
      for (const step of lane.trace.steps) cost = Math.max(cost, step.cost_increase);
    }
    return { cost, hours };
  }

  laneRow(lane, index, geometry) {
    const { laneH, cell, x0, end, scales, selected } = geometry;
    const top   = index * laneH;
    const parts = [];
    if (index > 0) parts.push(`<line class="tl-lane" x1="0" x2="${end + Timeline.VALUE_W}" y1="${top}" y2="${top}"></line>`);
    const trace = lane.trace;
    if (!trace) return parts.join("");
    const glyph   = Math.max(4, Math.min(10, cell - 4, laneH * 0.32));
    const barTop  = top + 4 + glyph + 2;
    const barRoom = laneH - (barTop - top) - 3;
    const hoursY  = (value) => top + laneH - 3 - (value / scales.hours) * (laneH - 7);

    if (!trace.sequential) {
      const y = hoursY(trace.summary.route_hours);
      parts.push(`<line class="tl-joint" x1="${x0}" x2="${end}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}"></line>`);
      const isSelected = selected.lane === lane.key;
      parts.push(`<rect class="tl-hit${isSelected ? " is-selected" : ""}" x="${x0}" y="${top + 1}" width="${end - x0}" height="${laneH - 2}" data-lane="${esc(lane.key)}" data-step="0"></rect>`);
      return parts.join("");
    }

    const points = [];
    for (const frame of trace.frames) {
      const step    = frame.step;
      const x       = x0 + frame.index * cell;
      const cx      = x + cell / 2;
      const slot    = Vehicles.slot(step.vehicle);
      const hollow  = Vehicles.dashed(step.vehicle) || !step.fitted;
      const flagged = step.regret > 1e-9;
      parts.push(`<rect class="tl-veh veh-${slot}${hollow ? " is-hollow" : ""}${step.fitted ? "" : " is-unfit"}${flagged ? " is-regret" : ""}" x="${(cx - glyph / 2).toFixed(1)}" y="${top + 4}" width="${glyph}" height="${glyph}"></rect>`);
      if (step.fitted && step.cost_increase > 0) {
        const height = Math.max(1, (step.cost_increase / scales.cost) * barRoom);
        const width  = Math.max(2, Math.min(14, cell * 0.42));
        parts.push(`<rect class="tl-cost" x="${(cx - width / 2).toFixed(1)}" y="${barTop}" width="${width.toFixed(1)}" height="${height.toFixed(1)}"></rect>`);
      }
      points.push(`${cx.toFixed(1)},${hoursY(frame.routeHours).toFixed(1)}`);
      const isSelected = selected.lane === lane.key && selected.index === frame.index;
      parts.push(`<rect class="tl-hit${isSelected ? " is-selected" : ""}" x="${x}" y="${top + 1}" width="${cell}" height="${laneH - 2}" data-lane="${esc(lane.key)}" data-step="${frame.index}"></rect>`);
    }
    if (points.length > 1) parts.unshift(`<polyline class="tl-cum tl-cum--${Agents.style(lane.key)}" points="${points.join(" ")}"></polyline>`);
    return parts.join("");
  }

  laneHead(lane, index, laneH, width) {
    const info = lane.info;
    let state  = "";
    if (info.status === "failed") state = statusChip("FAIL");
    else if (info.status === "running") state = `<span class="muted">recording ${Math.round(info.elapsed_s)} s</span>`;
    else if (info.status === "queued") state = `<span class="muted">queued</span>`;
    else if (info.status === "cancelled") state = `<span class="muted">cancelled</span>`;
    const total   = lane.trace ? lane.trace.summary.return : null;
    const current = this.state.selected.lane === lane.key;
    const top     = Timeline.HEAD_H + index * laneH;
    return `
      <button type="button" class="timeline__lane lanekey--${Agents.style(lane.key)}${current ? " is-current" : ""}" data-lanehead="${esc(lane.key)}" style="top:${top}px;height:${laneH}px" aria-pressed="${current}" title="${esc(Agents.label(lane.key))}">
        <i class="timeline__stroke"></i><span class="timeline__name">${esc(Agents.label(lane.key))}</span>${state}
      </button>
      <div class="timeline__total ${signClass(total)}" style="top:${top}px;height:${laneH}px;left:${width - Timeline.VALUE_W}px;width:${Timeline.VALUE_W - 12}px" title="Episode return of the lane">${isNum(total) ? fmtSigned(total, 2) : ""}</div>`;
  }

  header(columns, x0, cell, selectedIndex) {
    const every = cell >= 20 ? 1 : cell >= 10 ? 5 : 10;
    const ticks = [];
    for (let index = 0; index < columns; index += 1) {
      if (index % every !== 0 && index !== selectedIndex) continue;
      ticks.push(`<span class="timeline__tick${index === selectedIndex ? " is-current" : ""}" style="left:${x0 + index * cell}px;width:${cell}px">${index}</span>`);
    }
    return `<div class="timeline__corner">job</div>${ticks.join("")}`;
  }

  render(state) {
    this.state = state;
    const { lanes, selected, jobs } = state;
    const width                 = Math.max(560, Math.floor(this.container.clientWidth));
    const laneH                 = window.matchMedia(Timeline.COMPACT).matches ? Timeline.LANE_H_SHORT : Timeline.LANE_H;
    const columns               = Timeline.columns(lanes, jobs);
    const x0                    = Timeline.LABEL_W;
    const cell                  = Math.max(6, Math.min(Timeline.CELL_MAX, (width - x0 - Timeline.VALUE_W) / columns));
    const end                   = x0 + cell * columns;
    const svgH                  = laneH * Math.max(1, lanes.length);
    const selectedLane          = lanes.find((lane) => lane.key === selected.lane);
    const column                = selectedLane && selectedLane.trace && selectedLane.trace.sequential ? selected.index : null;
    const geometry              = { laneH, cell, x0, end, scales: this.scales(lanes), selected };
    this.container.style.height = `${Timeline.HEAD_H + svgH + 2}px`;

    const band  = column === null ? "" : `<rect class="tl-column" x="${x0 + column * cell}" y="0" width="${cell}" height="${svgH}"></rect>`;
    const rows  = lanes.map((lane, index) => this.laneRow(lane, index, geometry)).join("");
    const heads = lanes.map((lane, index) => this.laneHead(lane, index, laneH, width)).join("");

    this.container.innerHTML = `
      <div class="timeline__inner" style="height:${Timeline.HEAD_H + svgH}px">
        ${this.header(columns, x0, cell, column)}
        <svg class="timeline__svg" width="${width}" height="${svgH}" style="top:${Timeline.HEAD_H}px" role="img" aria-label="The vehicle every agent chose for each job, with the added travel time and the route hours so far">${band}${rows}</svg>
        ${heads}
        <div class="timeline__axis" style="left:${width - Timeline.VALUE_W}px;width:${Timeline.VALUE_W - 12}px">return</div>
      </div>`;
  }
}
