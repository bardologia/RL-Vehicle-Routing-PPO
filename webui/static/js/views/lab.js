import { api } from "../api.js";
import { el, esc, fmtAge, fmtDur, fmtFixed, fmtMin, fmtSigned, icon, NONE, plural, Store } from "../format.js";
import { keys } from "../keys.js";
import { AgentPicker } from "../episode/agent_picker.js";
import { Compare } from "../episode/compare.js";
import { Agents, Sources, Vehicles } from "../episode/encoding.js";
import { MapView } from "../episode/map_view.js";
import { RouteTable } from "../episode/plan_tables.js";
import { Recording } from "../episode/recording.js";
import { Drawer } from "../ui/drawer.js";
import { infoText } from "../ui/panel.js";
import { Popover } from "../ui/popover.js";
import { errorBlock, failView } from "../ui/status.js";
import { FigureStates } from "../ui/figure_states.js";
import { DataTable } from "../ui/table.js";

const TOOLS = [
  { key: "select", label: "Select", iconName: "cursor", hint: "Click a job or a vehicle to edit it. Drag any marker to move it. Key Escape." },
  { key: "job", label: "Add job", iconName: "job", hint: "Click the map to place a job; it is presented after the jobs already placed." },
  { key: "vehicle", label: "Add vehicle", iconName: "vehicle", hint: "Click the map to place a vehicle start." },
  { key: "depot", label: "Move depot", iconName: "depot", hint: "Click the map to move the depot." },
];

export class LabView {
  static MAX_JOBS     = 40;
  static MAX_VEHICLES = 8;
  static NAME         = /^[A-Za-z0-9_-]{1,48}$/;

  constructor(app, root) {
    this.app         = app;
    this.root        = root;
    this.templates   = null;
    this.blank       = null;
    this.saved       = [];
    this.checkpoints = [];
    this.draft       = Store.read("lab.draft", null);
    this.recording   = null;
    this.plans       = { a: null, b: null };
    this.picked      = { a: false, b: false };
    this.split       = Store.read("lab.split", false);
    this.selected    = null;
    this.tool        = "select";
    this.built       = false;
    this.loaded      = false;
    this.notice      = null;
    this.syncing     = false;

    keys.bind("lab", "Escape", "Back to the select tool", () => this.setTool("select"));
    keys.bind("lab", "s", "Show two plans side by side", () => this.toggleSplit());
    app.onHealth(() => {
      if (this.built) this.renderRun();
    });
  }

  get scenario() {
    return this.draft.scenario;
  }

  leave() {
    if (this.recording) this.recording.stop();
  }

  dropRecording() {
    if (this.recording) this.recording.stop();
    this.recording = null;
    this.plans     = { a: null, b: null };
    this.picked    = { a: false, b: false };
    Store.remove("lab.recording");
  }

  persist() {
    Store.write("lab.draft", this.draft);
  }

  adopt(scenario, { name, origin, template, keepView }) {
    this.draft    = { scenario: structuredClone(scenario), name: name || null, origin, template: template || null, edited: false };
    this.selected = null;
    this.dropRecording();
    this.persist();
    if (keepView) return;
    this.mapA.resetFit();
    this.mapB.resetFit();
  }

  adoptTemplate(key) {
    const template = this.templates.find((entry) => entry.key === key);
    this.adopt(template.scenario, { origin: "template", template: template.key });
  }

  template() {
    return this.draft.template && this.templates ? this.templates.find((entry) => entry.key === this.draft.template) || null : null;
  }

  touch() {
    this.draft.edited = true;
    this.dropRecording();
    this.persist();
  }

  lanePlan(key) {
    const lane = key && this.recording ? this.recording.lane(key) : null;
    return lane && lane.trace ? lane.trace : null;
  }

  choosePlans() {
    const ready  = this.recording ? this.recording.ready.map((lane) => lane.key) : [];
    const keep   = (name, fallback) => (this.picked[name] && (this.plans[name] === null || ready.includes(this.plans[name])) ? this.plans[name] : fallback);
    const joint  = ready.find((key) => !Agents.sequential(key)) || null;
    this.plans.a = keep("a", ready.find((key) => Agents.sequential(key)) || ready[0] || null);
    this.plans.b = keep("b", joint && joint !== this.plans.a ? joint : ready.find((key) => key !== this.plans.a) || null);
  }

  renderTools() {
    this.toolsNode.innerHTML = TOOLS.map((tool) => `<button type="button" role="radio" data-tool="${tool.key}" aria-checked="${this.tool === tool.key}" data-hint-title="${esc(tool.label)}" data-hint="${esc(tool.hint)}">${icon(tool.iconName)}<span>${tool.label}</span></button>`).join("");
    this.mapA.setCursor(this.tool === "select" ? "" : "place");
  }

  setTool(tool) {
    if (this.split && tool !== "select") return;
    this.tool = tool;
    this.renderTools();
  }

  renderFigure() {
    const trace   = this.lanePlan(this.plans.a);
    const running = Boolean(this.recording && this.recording.running);
    const state   = trace ? FigureStates.fleet(trace.vehicles, trace.plan.routes, trace.plan.unassigned.length, running) : FigureStates.fleet(this.scenario.vehicles, null, this.scenario.jobs.length, running);
    FigureStates.write(this.fleet, state);
  }

  sourceNote() {
    return `${this.draft.origin}${this.draft.edited ? ", edited" : ""}`;
  }

  renderSource() {
    const template        = this.template();
    const scenario        = this.scenario;
    const templateOptions = (this.templates || []).map((entry) => `<option value="${esc(entry.key)}"${this.draft.template === entry.key ? " selected" : ""}>${esc(entry.title)}</option>`).join("");
    const info            = template ? Popover.infoButton(template.title, infoText(template.description, `Expected: ${template.expected}`, this.draft.edited ? "The scenario was edited, so the expectation may no longer hold." : null)) : "";
    const field           = (name, label, value, unit, ch) => `<label class="ctl"><span class="ctl__label">${label}${unit ? `<small>${unit}</small>` : ""}</span><input class="input input--num" data-scenario="${name}" inputmode="decimal" style="--ch:${ch}" value="${esc(value)}"></label>`;

    this.sourceNode.innerHTML = `
      ${this.notice ? errorBlock(this.notice.cause, this.notice.details) : ""}
      <header class="lab__blockhead"><h3>Scenario</h3><span class="muted" title="${esc(this.sourceNote())}">${esc(this.sourceNote())}</span><span class="lab__info">${info}</span></header>
      <label class="fieldlabel"><span>Template</span>
        <select class="select" data-role="template"><option value="">Choose a template</option>${templateOptions}</select>
      </label>
      ${template && !this.draft.edited ? `<p class="lab__expect">${esc(template.expected)}</p>` : ""}
      <div class="lab__srcbtns">
        <button type="button" class="btn btn--sm" data-action="saved" aria-haspopup="dialog" aria-expanded="false">Saved<span class="tabs__count">${this.saved.length}</span></button>
        <button type="button" class="btn btn--sm" data-action="sampler" aria-haspopup="dialog" aria-expanded="false">Sample by seed</button>
        <button type="button" class="btn btn--sm" data-action="blank"${this.blank ? "" : " disabled"} data-hint-title="Blank scenario" data-hint="Start an empty scenario that keeps the current depot, with the console's shift and depot service; then place vehicles and jobs on the map.">Blank</button>
      </div>
      <div class="ctls lab__settings">${field("shift_hours", "Shift", fmtFixed(scenario.shift_seconds / 3600, 2), "h", 5)}${field("depot_service", "Depot service", scenario.depot_service, "s", 4)}</div>
      <div data-role="source-error"></div>`;
  }

  savedHtml() {
    const rows = this.saved.map((entry) => `
      <li class="lab__saved${this.draft.name === entry.name ? " is-current" : ""}">
        <button type="button" class="lab__savedname" data-open="${esc(entry.name)}">${esc(entry.name)}</button>
        <span class="lab__savedmeta">${plural(entry.jobs, "job")}, ${plural(entry.vehicles, "vehicle")}, ${esc(fmtAge(entry.mtime))}</span>
        <button type="button" class="tbtn tbtn--sm" data-delete="${esc(entry.name)}" aria-label="Delete ${esc(entry.name)}" title="Delete ${esc(entry.name)}">${icon("trash")}</button>
      </li>`).join("");
    return `
      <header class="popover__head"><h3>Saved scenarios</h3></header>
      ${this.saved.length ? `<ul class="lab__savedlist">${rows}</ul>` : `<p class="muted">None saved yet.</p>`}
      <div class="lab__saveas"><input class="input" data-role="save-name" placeholder="name, letters digits _ -" value="${esc(this.draft.name || "")}" aria-label="Scenario name"><button type="button" class="btn btn--sm" data-action="save">Save as</button></div>
      <div data-role="popover-error"></div>`;
  }

  samplerHtml() {
    const seed = Store.read("lab.sample", 7);
    return `
      <header class="popover__head"><h3>Sample a scenario</h3></header>
      <p class="popover__lede">The console's sampler draws the depot, vehicles and jobs from the seed, as a seed recording in Episode does.</p>
      <div class="ctls"><label class="ctl"><span class="ctl__label">Seed</span><input class="input input--num" data-role="sample-seed" inputmode="numeric" style="--ch:10" value="${seed}"></label><button type="button" class="btn btn--sm" data-action="sample">Sample</button></div>
      <div data-role="popover-error"></div>`;
  }

  sourceError(cause, details) {
    const target = Popover.current && this.sourceNode.contains(Popover.current.anchor) ? Popover.current.node.querySelector("[data-role=popover-error]") : this.sourceNode.querySelector("[data-role=source-error]");
    target.innerHTML = cause ? errorBlock(cause, details) : "";
    Popover.reflow();
  }

  renderTables() {
    const trace     = this.lanePlan(this.plans.a);
    const vehicleOf = trace ? trace.assignment() : null;
    const routes    = trace ? trace.plan.routes : [];
    this.jobTable.setRows(this.scenario.jobs.map((job) => ({ id: job.id, service: job.service, vehicle: vehicleOf ? vehicleOf[job.id] : null, planned: Boolean(trace) })));
    this.vehicleTable.setRows(this.scenario.vehicles.map((vehicle) => {
      const route = routes.find((entry) => entry.vehicle_id === vehicle.id) || null;
      return { id: vehicle.id, capacity: vehicle.capacity, idle: Boolean(trace) && !route, jobs: route ? route.stops.filter((stop) => stop.kind === "pickup").length : null, hours: route ? route.cost / 3600 : null };
    }));
    this.root.querySelector("[data-role=job-count]").textContent = `${this.scenario.jobs.length} of at most ${LabView.MAX_JOBS}`;
    this.root.querySelector("[data-role=vehicle-count]").textContent = `${this.scenario.vehicles.length} of at most ${LabView.MAX_VEHICLES}`;
    this.jobTable.setSelected(this.selected && this.selected.kind === "job" ? this.selected.id : null);
    this.vehicleTable.setSelected(this.selected && this.selected.kind === "vehicle" ? this.selected.id : null);
  }

  entity() {
    if (!this.selected) return null;
    const list = this.selected.kind === "job" ? this.scenario.jobs : this.scenario.vehicles;
    return list.find((entry) => entry.id === this.selected.id) || null;
  }

  renderEditor() {
    const entity = this.entity();
    if (!entity) {
      this.editorNode.innerHTML = `<header class="lab__blockhead"><h3>Edit</h3></header><p class="lab__hint">Select a job or a vehicle to edit it; drag a marker to move it. Any edit clears the plans of the last run.</p>`;
      return;
    }
    const field  = (name, label, value, unit) => `<label class="fieldlabel lab__field"><span>${label}${unit ? `<small>${unit}</small>` : ""}</span><input class="input input--num" data-field="${name}" inputmode="numeric" value="${esc(value)}"></label>`;
    const remove = `<button type="button" class="tbtn tbtn--sm" data-action="delete" aria-label="Delete" title="Delete">${icon("trash")}</button>`;
    const where  = (lonLat) => `${lonLat[0].toFixed(4)}, ${lonLat[1].toFixed(4)}`;

    if (this.selected.kind === "job") {
      this.editorNode.innerHTML = `
        <header class="lab__blockhead"><h3>Job ${entity.id}</h3><span class="muted">${where(entity.location)}</span>${remove}</header>
        <div class="lab__fields">${field("service", "Service", entity.service, "s")}</div>
        <p class="lab__hint">Presented as step ${entity.id + 1} of ${this.scenario.jobs.length}; deleting a job renumbers the ones after it.</p>
        <div data-role="editor-error"></div>`;
      return;
    }
    this.editorNode.innerHTML = `
      <header class="lab__blockhead"><h3>Vehicle ${Vehicles.swatch(entity.id)}</h3><span class="muted">${where(entity.start)}</span>${remove}</header>
      <div class="lab__fields">${field("capacity", "Capacity", entity.capacity, "bikes")}</div>
      <div data-role="editor-error"></div>`;
  }

  select(kind, id) {
    this.selected = { kind, id };
    this.jobTable.setSelected(kind === "job" ? id : null);
    this.vehicleTable.setSelected(kind === "vehicle" ? id : null);
    for (const map of [this.mapA, this.mapB]) map.highlight(kind === "job" ? { jobId: id } : { vehicleId: id });
    this.renderEditor();
  }

  planReadout(trace) {
    if (!trace) return `<span class="lab__readout muted">${plural(this.scenario.jobs.length, "job")}, ${plural(this.scenario.vehicles.length, "vehicle")}</span>`;
    const summary = trace.summary;
    return `<span class="lab__readout"><b>${fmtFixed(summary.route_hours, 2)}</b> h, <b>${summary.unassigned}</b> unassigned, gap <b>${fmtSigned(summary.gap_pct, 1)}</b>%</span>`;
  }

  renderPicks() {
    const ready = this.recording ? this.recording.ready : [];
    for (const name of ["a", "b"]) {
      const node    = this.root.querySelector(`[data-pick=${name}]`);
      const current = this.plans[name];
      const options = [`<option value=""${current ? "" : " selected"}>Scenario only</option>`, ...ready.map((lane) => `<option value="${esc(lane.key)}"${lane.key === current ? " selected" : ""}>${esc(Agents.label(lane.key))}</option>`)].join("");
      node.innerHTML = `<span class="lab__lanestroke ${current ? `lanekey--${Agents.style(current)}` : ""}"><i></i></span><select class="select" data-role="plan" aria-label="Plan shown on map ${name.toUpperCase()}"${ready.length ? "" : " disabled"}>${options}</select>${this.planReadout(this.lanePlan(current))}`;
    }
    const split = this.footNode.querySelector("[data-action=split]");
    split.disabled = ready.length < 2;
    split.setAttribute("aria-pressed", String(this.split && ready.length >= 2));
    this.mapsNode.classList.toggle("is-split", this.split && ready.length >= 2);
    this.toolsNode.hidden = this.split && ready.length >= 2;
  }

  toggleSplit() {
    if (!this.recording || this.recording.ready.length < 2) return;
    this.split = !this.split;
    Store.write("lab.split", this.split);
    if (this.split) this.setTool("select");
    this.renderPicks();
    requestAnimationFrame(() => {
      this.mapA.map.invalidateSize({ animate: false });
      this.mapB.map.invalidateSize({ animate: false });
      this.mapA.fit(false);
    });
  }

  syncView(from, to) {
    if (this.syncing || !this.split || !this.mapsNode.classList.contains("is-split")) return;
    this.syncing = true;
    to.setView(from.view());
    this.syncing = false;
  }

  scene(trace) {
    const scenario = this.scenario;
    return {
      depot: scenario.depot,
      vehicles: scenario.vehicles,
      jobs: scenario.jobs,
      routes: trace ? trace.plan.routes : [],
      status: trace ? (jobId) => (trace.plan.unassigned.includes(jobId) ? "unassigned" : "assigned") : () => "pending",
      current: null,
      reference: trace ? trace.joint.routes : null,
    };
  }

  renderMaps(fit) {
    const editable = !(this.split && this.mapsNode.classList.contains("is-split"));
    for (const [name, map] of [["a", this.mapA], ["b", this.mapB]]) {
      const trace = this.lanePlan(this.plans[name]);
      map.setEditable(name === "a" && editable);
      map.setAvailable({ reference: Boolean(trace && trace.sequential) });
      if (fit) map.resetFit();
      map.setScene(this.scene(trace));
    }
    if (this.selected) this.select(this.selected.kind, this.selected.id);
  }

  renderDrawer() {
    const tab = this.drawer.tab;
    for (const pane of this.drawer.body.querySelectorAll("[data-pane]")) pane.classList.toggle("hidden", pane.dataset.pane !== tab);
    for (const actions of this.drawer.actions.querySelectorAll("[data-actions]")) actions.hidden = actions.dataset.actions !== tab;
    const lanes = this.recording ? this.recording.lanes : [];
    this.drawer.tabs.setCount("plans", this.recording ? this.recording.ready.length : null);
    if (tab === "plans") this.compare.render(lanes, this.plans.a);
    const trace = this.lanePlan(this.plans.a);
    if (tab === "routes") this.routeTable.render(this.scenario.vehicles, trace ? trace.plan.routes : [], this.scenario.shift_seconds, null);
  }

  problems() {
    const scenario = this.scenario;
    const out      = [];
    if (!scenario.jobs.length) out.push("needs at least one job");
    if (!scenario.vehicles.length) out.push("needs at least one vehicle");
    return out;
  }

  renderRun() {
    if (!this.loaded) return;
    if (!this.picker) this.picker = new AgentPicker(this.runNode.querySelector("[data-role=picker]"), { checkpoints: this.checkpoints, preferredRun: this.app.context.run, storeKey: "lab.agents" });
    const note     = this.footNode.querySelector("[data-role=run-note]");
    const button   = this.footNode.querySelector("[data-action=run]");
    const link     = this.footNode.querySelector("[data-role=open-episode]");
    const problems = this.problems();
    const running  = Boolean(this.recording && this.recording.running);
    const up       = this.app.servicesUp;
    button.disabled = problems.length > 0 || running || !up;
    if (this.recording && this.recording.ready.length) {
      const lane = this.plans.a || this.recording.ready[0].key;
      link.href = `#/episode/ep/${this.recording.id}/${encodeURIComponent(lane)}/0`;
      link.hidden = false;
    } else {
      link.hidden = true;
    }
    if (!this.app.health) note.textContent = "checking OSRM and VROOM";
    else if (!up) note.textContent = "needs OSRM and VROOM";
    else if (problems.length) note.textContent = problems.join(", ");
    else if (running) note.textContent = `recording, ${this.recording.ready.length} of ${this.recording.lanes.length} lanes done`;
    else if (this.recording) note.textContent = `${this.recording.ready.length} plans of this scenario, recorded ${fmtAge(this.recording.status.created)}`;
    else note.textContent = `${plural(this.scenario.jobs.length, "job")}, ${plural(this.scenario.vehicles.length, "vehicle")}, shift ${fmtDur(this.scenario.shift_seconds)}`;
  }

  renderResults(fit) {
    this.renderTables();
    this.renderPicks();
    this.renderMaps(fit);
    this.renderDrawer();
    this.renderRun();
    this.renderFigure();
  }

  edited() {
    this.touch();
    this.renderSource();
    this.renderEditor();
    this.renderResults(false);
  }

  onEditorChange(event) {
    const entity = this.entity();
    const target = event.target;
    const name   = target.dataset.field;
    if (!entity || !name) return;
    const errorNode = this.editorNode.querySelector("[data-role=editor-error]");
    const value     = Number(target.value);
    const valid     = name === "capacity" ? Number.isInteger(value) && value >= 1 && value <= 20 : Number.isInteger(value) && value >= 0 && value <= 7200;
    target.setAttribute("aria-invalid", String(!valid));
    errorNode.innerHTML = valid ? "" : errorBlock(name === "capacity" ? "The capacity is a whole number of bikes from 1 to 20." : "The service is a whole number of seconds from 0 to 7200.");
    if (!valid) return;
    entity[name] = value;
    this.edited();
  }

  onEditorClick(event) {
    if (!event.target.closest("[data-action=delete]")) return;
    const { kind, id } = this.selected;
    if (kind === "job") this.scenario.jobs = this.scenario.jobs.filter((job) => job.id !== id).map((job, index) => ({ ...job, id: index }));
    else this.scenario.vehicles = this.scenario.vehicles.filter((vehicle) => vehicle.id !== id).map((vehicle, index) => ({ ...vehicle, id: index }));
    this.selected = null;
    this.edited();
  }

  onMapClick(lonLat) {
    if (this.tool === "select" || this.split) return;
    if (this.tool === "job") {
      if (this.scenario.jobs.length >= LabView.MAX_JOBS) return;
      const id = this.scenario.jobs.length;
      this.scenario.jobs.push({ id, location: lonLat, service: 600 });
      this.selected = { kind: "job", id };
    } else if (this.tool === "vehicle") {
      if (this.scenario.vehicles.length >= LabView.MAX_VEHICLES) return;
      const id = this.scenario.vehicles.length;
      this.scenario.vehicles.push({ id, start: lonLat, capacity: 4 });
      this.selected = { kind: "vehicle", id };
    } else {
      this.scenario.depot = lonLat;
      this.setTool("select");
    }
    this.edited();
  }

  onDrag(kind, id, lonLat) {
    if (kind === "depot") this.scenario.depot = lonLat;
    else if (kind === "job") this.scenario.jobs[id].location = lonLat;
    else this.scenario.vehicles[id].start = lonLat;
    this.edited();
  }

  pickPlan(name, laneKey) {
    const other = name === "a" ? "b" : "a";
    this.plans[name] = laneKey;
    this.picked[name] = true;
    if (laneKey && this.plans[other] === laneKey && !this.picked[other]) this.plans[other] = this.recording.ready.map((lane) => lane.key).find((key) => key !== laneKey) || null;
    this.renderResults(false);
  }

  runError(cause, details) {
    this.runNode.querySelector("[data-role=run-error]").innerHTML = cause ? errorBlock(cause, details) : "";
  }

  watch() {
    const recording = this.recording;
    recording.watch(() => {
      if (recording !== this.recording) return;
      const before = this.plans.a;
      this.choosePlans();
      if (!recording.running) this.drawer.setCollapsed(false);
      this.renderResults(before !== this.plans.a);
    }, (error) => {
      if (recording !== this.recording) return;
      this.runError("The recording stopped answering.", error.message);
    });
  }

  attach(recording) {
    this.recording = recording;
    Store.write("lab.recording", recording.id);
    this.choosePlans();
    if (recording.running) this.watch();
  }

  async restoreRecording(episodeId) {
    const recording = new Recording(episodeId);
    try {
      await recording.refresh();
    } catch (error) {
      if (error.status === 404) Store.remove("lab.recording");
      else this.runError("The saved recording could not be restored.", error.message);
      return;
    }
    this.attach(recording);
  }

  async adoptRecording(episodeId) {
    const stored = await api.get(`/api/episodes/${encodeURIComponent(episodeId)}/scenario`);
    this.adopt(stored.scenario, { name: stored.source.kind === "scenario" ? stored.source.name : null, origin: `recording, ${Sources.short(stored.source, true)}` });
    await this.restoreRecording(episodeId);
  }

  renderAll(fit) {
    this.renderTools();
    this.renderSource();
    this.renderEditor();
    this.renderRun();
    this.renderResults(fit);
  }

  onSourceChange(event) {
    const target = event.target;
    if (target.dataset.role === "template" && target.value) {
      this.notice = null;
      this.adoptTemplate(target.value);
      this.renderAll(true);
      return;
    }
    const name = target.dataset.scenario;
    if (!name) return;
    const value = Number(target.value);
    const valid = name === "shift_hours" ? Number.isFinite(value) && value > 0 && value <= 24 : Number.isInteger(value) && value >= 0 && value <= 3600;
    target.setAttribute("aria-invalid", String(!valid));
    if (!valid) {
      this.sourceError(name === "shift_hours" ? "The shift is a number of hours above 0 and at most 24." : "The depot service is a whole number of seconds from 0 to 3600.");
      return;
    }
    this.sourceError(null);
    if (name === "shift_hours") this.scenario.shift_seconds = Math.round(value * 3600);
    else this.scenario.depot_service = value;
    this.edited();
  }

  async openSaved(name) {
    try {
      const stored = await api.get(`/api/scenarios/${encodeURIComponent(name)}`);
      this.notice  = null;
      Popover.close();
      this.adopt(stored.scenario, { name: stored.name, origin: `saved as ${stored.name}` });
      this.renderAll(true);
    } catch (error) {
      this.sourceError("The saved scenario could not be loaded.", error.message);
    }
  }

  async run() {
    this.runError(null);
    const agents = this.picker.agents();
    if (!agents.length) {
      this.runError("Select at least one agent.");
      return;
    }
    const template = this.template();
    const name     = this.draft.name || (template && !this.draft.edited ? template.title : null);
    let created;
    try {
      created = await Recording.create({ kind: "scenario", scenario: this.scenario, name, seed: 0 }, agents);
    } catch (error) {
      this.runError("The agents were not started.", error.message);
      return;
    }
    this.dropRecording();
    const recording = new Recording(created.episode_id);
    try {
      await recording.refresh();
    } catch (error) {
      this.runError("The recording could not be read.", error.message);
      return;
    }
    this.attach(recording);
    this.renderResults(false);
  }

  async onPopoverClick(event) {
    const value = (role) => Popover.current.node.querySelector(`[data-role=${role}]`).value.trim();
    const open  = event.target.closest("[data-open]");
    if (open) {
      this.openSaved(open.dataset.open);
      return;
    }
    const remove = event.target.closest("[data-delete]");
    if (remove) {
      const name = remove.dataset.delete;
      try {
        await api.del(`/api/scenarios/${encodeURIComponent(name)}`);
        this.saved = (await api.get("/api/scenarios")).scenarios;
      } catch (error) {
        this.sourceError("The scenario was not deleted.", error.message);
        return;
      }
      if (this.draft.name === name) {
        this.draft.name   = null;
        this.draft.origin = "unsaved";
        this.persist();
      }
      this.app.toast.confirm(`Scenario ${name} deleted`);
      this.reopenSource("saved");
      return;
    }
    const button = event.target.closest("button[data-action]");
    if (!button) return;

    if (button.dataset.action === "sample") {
      const text = value("sample-seed");
      if (!/^\d+$/.test(text) || Number(text) > 2 ** 31 - 1) {
        this.sourceError("The seed is a whole number from 0 to 2147483647.");
        return;
      }
      Store.write("lab.sample", Number(text));
      try {
        const sampled = await api.post("/api/scenario/sample", { seed: Number(text) });
        Popover.close();
        this.notice = null;
        this.adopt(sampled.scenario, { origin: `sampled from seed ${sampled.seed}` });
        this.renderAll(true);
      } catch (error) {
        this.sourceError("The sampler failed.", error.message);
      }
    }

    if (button.dataset.action === "save") {
      const name = value("save-name");
      if (!LabView.NAME.test(name)) {
        this.sourceError("A name has 1 to 48 letters, digits, underscores or hyphens.");
        return;
      }
      try {
        await api.put(`/api/scenarios/${encodeURIComponent(name)}`, { scenario: this.scenario });
        this.saved = (await api.get("/api/scenarios")).scenarios;
      } catch (error) {
        this.sourceError("The scenario was not saved.", error.message);
        return;
      }
      this.draft.name   = name;
      this.draft.origin = `saved as ${name}`;
      this.draft.edited = false;
      this.persist();
      this.app.toast.confirm(`Scenario saved as ${name}`);
      Popover.close();
      this.renderSource();
    }
  }

  toggleSourcePopover(button) {
    const saved = button.dataset.action === "saved";
    const node  = Popover.toggle(button, saved ? this.savedHtml() : this.samplerHtml(), { label: saved ? "Saved scenarios" : "Sample a scenario", className: "popover--wide" });
    if (node) node.addEventListener("click", (event) => this.onPopoverClick(event));
  }

  reopenSource(action) {
    Popover.close();
    this.renderSource();
    this.toggleSourcePopover(this.sourceNode.querySelector(`[data-action=${action}]`));
  }

  onSourceClick(event) {
    const button = event.target.closest("button[data-action]");
    if (!button || button.disabled) return;
    this.sourceError(null);
    if (button.dataset.action === "saved" || button.dataset.action === "sampler") this.toggleSourcePopover(button);
    if (button.dataset.action === "blank") {
      this.notice = null;
      this.adopt({ ...this.blank, depot: [...this.scenario.depot] }, { origin: "blank", keepView: true });
      this.renderAll(false);
    }
  }

  build() {
    this.root.innerHTML = "";
    this.root.appendChild(el(`
      <div class="lab">
        <aside class="lab__left">
          <div class="fig-band lab__band">${HairlineFigure.html("fleet")}</div>
          <section class="lab__block" data-role="source"></section>
          <section class="lab__block lab__block--grow">
            <header class="lab__blockhead"><h3>Jobs</h3><span class="muted" data-role="job-count"></span></header>
            <div data-role="jobs" class="lab__table"></div>
          </section>
          <section class="lab__block lab__block--grow">
            <header class="lab__blockhead"><h3>Vehicles</h3><span class="muted" data-role="vehicle-count"></span></header>
            <div data-role="vehicles" class="lab__table"></div>
          </section>
        </aside>
        <div class="lab__center">
          <div class="lab__maps">
            <div class="lab__pane" data-pane="a"><div class="lab__panebar"><div class="segmented lab__tools" role="radiogroup" aria-label="Map tool"></div><div class="lab__planpick glass" data-pick="a"></div></div></div>
            <div class="lab__pane" data-pane="b"><div class="lab__panebar"><div class="lab__planpick glass" data-pick="b"></div></div></div>
          </div>
        </div>
        <aside class="lab__right">
          <div class="lab__scroll scroll-y">
            <section class="lab__block" data-role="editor"></section>
          </div>
          <div class="lab__dock">
            <section class="lab__block" data-role="agents">
              <span class="ctl__label">Agents</span>
              <div data-role="picker"></div>
              <div data-role="run-error"></div>
            </section>
            <footer class="lab__foot">
              <button type="button" class="btn btn--primary" data-action="run" data-hint-title="Run agents" data-hint="Records one episode of this scenario with every selected agent; the plans appear on the map and in the Plans drawer.">${icon("play")}<span>Run agents</span></button>
              <button type="button" class="btn btn--sm" data-action="split" aria-pressed="false" data-hint-title="Side by side" data-hint="Show a second plan in a second map that follows the first. Key S.">Side by side</button>
              <a class="btn btn--sm btn--quiet" data-role="open-episode" hidden>Open in Episode</a>
              <span class="lab__footnote" data-role="run-note"></span>
            </footer>
          </div>
        </aside>
      </div>`));
    const find      = (role) => this.root.querySelector(`[data-role=${role}]`);
    this.sourceNode = find("source");
    this.editorNode = find("editor");
    this.runNode    = find("agents");
    this.footNode   = this.root.querySelector(".lab__foot");
    this.toolsNode  = this.root.querySelector(".lab__tools");
    this.mapsNode   = this.root.querySelector(".lab__maps");
    this.fleet      = this.root.querySelector("hairline-figure[name=fleet]");

    const pane = (name) => this.root.querySelector(`.lab__pane[data-pane=${name}]`);
    this.mapA  = new MapView(pane("a"), {
      controls: ["fit", "buildings", "reference"],
      onSelect: (entity) => this.select(entity.kind, entity.id),
      onMapClick: (lonLat) => this.onMapClick(lonLat),
      onDrag: (kind, id, lonLat) => this.onDrag(kind, id, lonLat),
    });
    this.mapB = new MapView(pane("b"), { controls: ["fit", "buildings", "reference"], onSelect: (entity) => this.select(entity.kind, entity.id) });
    for (const name of ["a", "b"]) pane(name).appendChild(pane(name).querySelector(".lab__panebar"));
    this.mapA.map.on("move", () => this.syncView(this.mapA, this.mapB));
    this.mapB.map.on("move", () => this.syncView(this.mapB, this.mapA));

    this.drawer = new Drawer(this.root.querySelector(".lab__center"), {
      storeKey: "lab.drawer",
      startCollapsed: true,
      tabs: [{ value: "plans", label: "Plans" }, { value: "routes", label: "Routes" }],
      onTab: () => this.renderDrawer(),
    });
    this.drawer.body.innerHTML    = `<div data-pane="plans"></div><div data-pane="routes"></div>`;
    this.drawer.actions.innerHTML = `<span class="drawer__paneactions" data-actions="plans"><span class="drawer__info">${Popover.infoButton("Plans", Compare.info())}</span></span><span class="drawer__paneactions" data-actions="routes"></span>`;
    this.compare                  = new Compare(this.drawer.body.querySelector("[data-pane=plans]"), { storeKey: "lab.compare", menuHost: this.drawer.actions.querySelector("[data-actions=plans]"), onSelect: (laneKey) => this.pickPlan("a", laneKey) });
    this.routeTable               = new RouteTable(this.drawer.body.querySelector("[data-pane=routes]"), {
      storeKey: "lab.routes",
      menuHost: this.drawer.actions.querySelector("[data-actions=routes]"),
      onIsolate: (vehicleId) => this.select("vehicle", vehicleId),
      onHover: (vehicleId) => this.mapA.highlight(vehicleId === null ? null : { vehicleId }),
    });

    this.jobTable = new DataTable(find("jobs"), {
      rowKey: (row) => row.id,
      emptyText: "No jobs yet.",
      onSelect: (row) => this.select("job", row.id),
      onHover: (row) => this.mapA.highlight(row ? { jobId: row.id } : null),
      columns: [
        { key: "id", label: "Job", numeric: true },
        { key: "service", label: "Service", unit: "min", numeric: true, format: (value) => fmtMin(value) },
        { key: "vehicle", label: "Vehicle", sortValue: (row) => row.vehicle, render: (row) => (row.vehicle === null ? `<span class="muted">${row.planned ? "unassigned" : NONE}</span>` : Vehicles.swatch(row.vehicle)) },
      ],
    });
    this.vehicleTable = new DataTable(find("vehicles"), {
      rowKey: (row) => row.id,
      emptyText: "No vehicles yet.",
      onSelect: (row) => this.select("vehicle", row.id),
      onHover: (row) => this.mapA.highlight(row ? { vehicleId: row.id } : null),
      columns: [
        { key: "id", label: "Vehicle", render: (row) => Vehicles.swatch(row.id, row.idle) },
        { key: "capacity", label: "Cap", title: "Capacity, bikes", numeric: true },
        { key: "jobs", label: "Jobs", numeric: true },
        { key: "hours", label: "Travel", unit: "h", numeric: true, format: (value) => fmtFixed(value, 2) },
      ],
    });

    this.sourceNode.addEventListener("change", (event) => this.onSourceChange(event));
    this.sourceNode.addEventListener("click", (event) => this.onSourceClick(event));
    this.editorNode.addEventListener("change", (event) => this.onEditorChange(event));
    this.editorNode.addEventListener("click", (event) => this.onEditorClick(event));
    this.footNode.addEventListener("click", (event) => {
      const button = event.target.closest("[data-action=run]");
      if (button && !button.disabled) this.run();
      const split = event.target.closest("[data-action=split]");
      if (split && !split.disabled) this.toggleSplit();
    });
    this.toolsNode.addEventListener("click", (event) => {
      const button = event.target.closest("button[data-tool]");
      if (button) this.setTool(button.dataset.tool);
    });
    for (const node of this.root.querySelectorAll(".lab__planpick")) {
      node.addEventListener("change", (event) => {
        if (event.target.dataset.role === "plan") this.pickPlan(node.dataset.pick, event.target.value || null);
      });
    }
    this.built = true;
  }

  async enter(parts, query) {
    if (!this.built) this.build();
    try {
      const [templates, checkpoints, saved] = await Promise.all([this.templates ? null : api.get("/api/scenario/templates"), api.get("/api/checkpoints"), api.get("/api/scenarios")]);
      if (templates) {
        this.templates = templates.templates;
        this.blank     = templates.blank;
      }
      this.checkpoints = checkpoints.checkpoints;
      this.saved       = saved.scenarios;
      if (query.episode) {
        await this.adoptRecording(query.episode);
        this.app.router.silent("#/lab");
      } else if (parts[0]) {
        const stored = await api.get(`/api/scenarios/${encodeURIComponent(parts[0])}`);
        this.adopt(stored.scenario, { name: stored.name, origin: `saved as ${stored.name}` });
      }
    } catch (error) {
      this.notice = { cause: "The Lab could not load its data.", details: error.message };
    }
    this.loaded = true;
    if (!this.draft && this.templates) this.adoptTemplate(this.templates[0].key);
    if (!this.draft) {
      this.built          = false;
      this.root.innerHTML = `<div class="view__pad">${failView(this.notice.cause, this.notice.details)}</div>`;
      return;
    }
    if (!this.recording && Store.read("lab.recording", null)) await this.restoreRecording(Store.read("lab.recording", null));
    this.renderAll(true);
  }
}
