import { esc, fmtDur, fmtFixed, fmtMin, fmtPct, fmtSigned, icon, isNum, NONE, plural, signClass, Store } from "../format.js";
import { FigureStates } from "../ui/figure_states.js";
import { infoText } from "../ui/panel.js";
import { Popover } from "../ui/popover.js";
import { kvTable } from "../ui/table.js";
import { Agents, Vehicles } from "./encoding.js";
import { PlanStats } from "./trace_model.js";

export class DecisionPanel {
  static OPEN = { vehicles: true, reward: true, route: false, plan: true };

  constructor(container, { onHighlight, onIsolate }) {
    this.container   = container;
    this.onHighlight = onHighlight;
    this.onIsolate   = onIsolate;
    this.current     = null;
    this.open        = { ...DecisionPanel.OPEN, ...Store.read("episode.sections", {}) };
    container.classList.add("decision");
    container.innerHTML = `<div class="fig-band decision__band">${HairlineFigure.html("insert", 'aria-hidden="true"')}</div><div class="decision__body"></div>`;
    this.band = container.querySelector(".decision__band > hairline-figure");
    this.body = container.querySelector(".decision__body");
    container.addEventListener("click", (event) => {
      const toggle = event.target.closest("[data-section-toggle]");
      if (toggle) {
        this.toggleSection(toggle);
        return;
      }
      const row = event.target.closest("tr[data-vehicle]");
      if (row) this.onIsolate(Number(row.dataset.vehicle));
    });
    container.addEventListener("pointerover", (event) => {
      const row = event.target.closest("tr[data-vehicle]");
      this.onHighlight(row ? { vehicleId: Number(row.dataset.vehicle) } : null);
    });
    container.addEventListener("pointerleave", () => this.onHighlight(null));
  }

  section(key, label, summary, body, info) {
    const open = this.open[key];
    return `
      <section class="dsec${open ? " is-open" : ""}" data-section="${key}">
        <header class="dsec__head">
          <button type="button" class="dsec__toggle" data-section-toggle aria-expanded="${open}" aria-controls="dsec-${key}">${icon("chevron-right")}<span class="dsec__label">${esc(label)}</span><b class="dsec__sum">${summary}</b></button>
          ${info ? `<span class="dsec__info">${Popover.infoButton(label, info)}</span>` : ""}
        </header>
        <div class="dsec__body" id="dsec-${key}"${open ? "" : " hidden"}>${body}</div>
      </section>`;
  }

  toggleSection(toggle) {
    const section = toggle.closest(".dsec");
    const key     = section.dataset.section;
    const open    = toggle.getAttribute("aria-expanded") !== "true";
    this.open[key] = open;
    Store.write("episode.sections", this.open);
    toggle.setAttribute("aria-expanded", String(open));
    section.classList.toggle("is-open", open);
    section.querySelector(".dsec__body").hidden = !open;
  }

  renderBand(trace, frame) {
    const name = trace.sequential ? "insert" : "fleet";
    if (this.band.getAttribute("name") !== name) {
      delete this.band.dataset.stateKey;
      this.band.setAttribute("name", name);
    }
    if (!trace.sequential) {
      FigureStates.write(this.band, FigureStates.fleet(trace.vehicles, frame.routes, frame.unassigned.length, false));
      return;
    }
    const route = frame.routes.find((entry) => entry.vehicle_id === frame.step.vehicle) || null;
    FigureStates.write(this.band, FigureStates.insert(PlanStats.pickups(route), frame.unassigned.length, !frame.step.fitted));
  }

  head(trace, frame) {
    const step   = frame.step;
    const states = [];
    if (step.best === null) states.push(`<span class="state state--warn"><i></i>no vehicle fits</span>`);
    else if (step.regret <= 1e-9) states.push(`<span class="state state--pass"><i></i>greedy pick</span>`);
    else states.push(`<span class="state state--warn"><i></i>greedy picks vehicle ${step.best}</span>`);
    if (step.probabilities) states.push(`<span class="decision__note" data-hint-title="Policy probability" data-hint="Probability the policy gave the chosen vehicle; the ${Agents.parse(trace.agentKey).sampled ? "lane samples" : "greedy lane takes the most probable vehicle"}.">p ${fmtFixed(step.probabilities[step.vehicle], 3)}</span>`);
    const title = step.fitted ? `Job ${step.job_id} to vehicle ${Vehicles.swatch(step.vehicle)}` : `Job ${step.job_id} does not fit vehicle ${Vehicles.swatch(step.vehicle)}`;
    return `
      <header class="decision__head">
        <h2>${title}</h2>
        <p class="decision__meta">${esc(Agents.label(trace.agentKey))}, step ${frame.index + 1} of ${trace.length}</p>
        <div class="decision__states">${states.join("")}</div>
      </header>`;
  }

  vehicles(trace, frame) {
    const step    = frame.step;
    const scale   = trace.reward.cost_scale_seconds;
    const penalty = trace.reward.unassigned_penalty;
    const policy  = Array.isArray(step.probabilities);
    const fits    = step.probes.filter(isNum);
    const top     = Math.max(1, ...fits);
    const rows    = trace.vehicles.map((vehicle) => {
      const id          = vehicle.id;
      const probe       = step.probes[id];
      const marks       = [id === step.vehicle ? "chosen" : null, id === step.best ? "greedy" : null].filter((mark) => mark);
      const reward      = isNum(probe) ? -probe / scale : -penalty;
      const probability = policy ? step.probabilities[id] : null;
      const share       = policy ? probability : isNum(probe) ? probe / top : 0;
      const bar         = `<span class="vbar${policy ? "" : " vbar--cost"}${isNum(probe) || policy ? "" : " is-none"}"><i style="width:${(Math.max(0, Math.min(1, share)) * 100).toFixed(1)}%"></i></span>`;
      return `
        <tr data-vehicle="${id}" aria-selected="${id === step.vehicle}">
          <td>${Vehicles.swatch(id)}</td>
          <td class="vcell">${bar}<span class="num">${policy ? fmtPct(probability, 1) : isNum(probe) ? fmtMin(probe, 1) : "no fit"}</span></td>
          ${policy ? `<td class="num">${isNum(probe) ? fmtMin(probe, 1) : "no fit"}</td>` : ""}
          <td class="num vreward ${signClass(reward)}">${fmtSigned(reward, 3)}</td>
          <td class="vmark">${marks.join(", ")}</td>
        </tr>`;
    }).join("");
    const head = policy ? `<th>Vehicle</th><th>Policy<small>%</small></th><th class="num">Added<small>min</small></th><th class="num vreward">Reward<small>pts</small></th><th></th>` : `<th>Vehicle</th><th>Added travel<small>min</small></th><th class="num vreward">Reward<small>pts</small></th><th></th>`;
    return `<div class="dtable dtable--dense dtable--static vtable${policy ? " vtable--policy" : ""}"><table><thead><tr>${head}</tr></thead><tbody>${rows}</tbody></table></div>`;
  }

  vehiclesInfo(trace) {
    return infoText("Before the commit every vehicle is probed with a single-vehicle VROOM solve of its jobs plus the current one. Added is the growth of that route's travel time; no fit means VROOM could not serve every job of the vehicle within its shift and capacity.", `Reward is the step reward that vehicle would earn if chosen: minus the added travel over ${fmtFixed(trace.reward.cost_scale_seconds, 0)} s, or minus ${fmtFixed(trace.reward.unassigned_penalty, 1)} when the job does not fit. Greedy insertion takes the vehicle with the least added travel.`);
  }

  reward(trace, frame) {
    const step    = frame.step;
    const travel  = step.fitted ? -step.cost_increase / trace.reward.cost_scale_seconds : 0;
    const penalty = step.fitted ? 0 : -trace.reward.unassigned_penalty;
    const parts   = [kvTable([
      ["Travel", `<span class="${signClass(travel)}">${fmtSigned(travel, 3)}</span> <span class="muted">${step.fitted ? `${fmtDur(step.cost_increase)} h:mm added` : "route unchanged"}</span>`],
      ["Unassigned penalty", `<span class="${signClass(penalty)}">${fmtSigned(penalty, 3)}</span>`],
      ["Step reward", `<b class="${signClass(step.reward)}">${fmtSigned(step.reward, 3)}</b>`],
      ["One-step regret", fmtFixed(step.regret, 3)],
      ["Return so far", fmtSigned(frame.returnSoFar, 3)],
    ])];
    if (isNum(step.value)) {
      const error = step.value - frame.returnToGo;
      parts.push(`
        <div class="decision__triple">
          <div data-hint-title="Critic" data-hint="The critic's estimate of the return from this step to the end."><span>Critic</span><b>${fmtSigned(step.value, 2)}</b></div>
          <div data-hint-title="Return to go" data-hint="The rewards this lane actually collected from this step to the end."><span>Return to go</span><b>${fmtSigned(frame.returnToGo, 2)}</b></div>
          <div data-hint-title="Error" data-hint="Critic minus the return to go."><span>Error</span><b class="${signClass(-Math.abs(error))}">${fmtSigned(error, 2)}</b></div>
        </div>`);
    }
    return parts.join("");
  }

  route(trace, frame) {
    const route = frame.routes.find((entry) => entry.vehicle_id === frame.step.vehicle) || null;
    if (!route) return `<p class="muted">Vehicle ${frame.step.vehicle} has no route yet.</p>`;
    const rows = route.stops.map((stop, index) => `<tr${stop.job_id === frame.step.job_id && stop.kind === "pickup" ? ' aria-selected="true"' : ""}><td class="num">${index + 1}</td><td>${stop.kind === "pickup" ? `job ${stop.job_id}` : `depot, job ${stop.job_id}`}</td><td class="num">${fmtDur(stop.arrival)}</td><td class="num">${stop.load}</td></tr>`).join("");
    return `
      <div class="dtable dtable--dense dtable--static"><table><thead><tr><th class="num">#</th><th>Stop</th><th class="num">Arrival<small>h:mm</small></th><th class="num">Load<small>bikes</small></th></tr></thead><tbody>${rows}</tbody></table></div>
      <p class="decision__fact">back at the depot ${fmtDur(route.finish)} of a ${fmtDur(trace.scenario.shift_seconds)} shift, capacity ${trace.vehicles[route.vehicle_id].capacity}</p>`;
  }

  stepBody(trace, frame) {
    const step  = frame.step;
    const route = frame.routes.find((entry) => entry.vehicle_id === step.vehicle) || null;
    return [
      this.head(trace, frame),
      this.section("vehicles", "Vehicles", step.fitted ? `+${fmtMin(step.cost_increase, 1)} min` : "no fit", this.vehicles(trace, frame), this.vehiclesInfo(trace)),
      this.section("reward", "Reward", fmtSigned(step.reward, 3), this.reward(trace, frame), infoText("Step reward: minus the added route hours, minus the unassigned penalty when the job does not fit. With gamma 1 the episode return is minus the total route hours minus the penalties.")),
      this.section("route", `Route of vehicle ${step.vehicle}`, route ? `${plural(PlanStats.pickups(route), "job")}, back ${fmtDur(route.finish)}` : NONE, this.route(trace, frame)),
    ].join("");
  }

  planBody(trace, frame) {
    const rows       = PlanStats.vehicleRows(trace.vehicles, frame.routes, trace.scenario.shift_seconds).map((row) => `<tr data-vehicle="${row.vehicle_id}"><td>${Vehicles.swatch(row.vehicle_id, row.idle)}</td><td class="num">${row.jobs}</td><td class="num">${row.idle ? NONE : fmtFixed(row.hours, 2)}</td><td class="num">${row.idle ? NONE : fmtDur(row.finish_s)}</td></tr>`).join("");
    const unassigned = frame.unassigned.length ? frame.unassigned.map((id) => `job ${id}`).join(", ") : "none";
    return `
      <header class="decision__head">
        <h2>One joint VROOM solve</h2>
        <p class="decision__meta">${esc(Agents.label(trace.agentKey))}, ${trace.jobs.length} jobs, ${trace.vehicles.length} vehicles</p>
        <div class="decision__states"><span class="state state--plain">reference plan</span></div>
      </header>
      ${this.section("plan", "Plan", `${fmtFixed(trace.summary.route_hours, 2)} h`, `<div class="dtable dtable--dense dtable--static vtable"><table><thead><tr><th>Vehicle</th><th class="num">Jobs</th><th class="num">Travel<small>h</small></th><th class="num">Back<small>h:mm</small></th></tr></thead><tbody>${rows}</tbody></table></div><p class="decision__fact">unassigned: ${esc(unassigned)}</p>`, infoText("VROOM assigns and orders every job in one solve, with every vehicle and the whole job list known at once. The sequential agents see the jobs one at a time, so this plan is the reference their route hours are compared with."))}`;
  }

  empty(html) {
    this.current        = null;
    this.body.innerHTML = html;
  }

  render(trace, frame) {
    const changed = !this.current || this.current.trace !== trace || this.current.index !== frame.index;
    const scroll  = changed ? 0 : this.container.scrollTop;
    this.current  = { trace, index: frame.index };
    this.renderBand(trace, frame);
    this.body.innerHTML      = trace.sequential ? this.stepBody(trace, frame) : this.planBody(trace, frame);
    this.container.scrollTop = scroll;
  }
}
