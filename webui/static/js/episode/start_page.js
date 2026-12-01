import { api } from "../api.js";
import { esc, fmtAge, fmtSigned, isNum, NONE, Store } from "../format.js";
import { PageHead } from "../ui/page_head.js";
import { infoText, panelHead } from "../ui/panel.js";
import { errorBlock, failView, skeleton, statusChip } from "../ui/status.js";
import { FigureStates } from "../ui/figure_states.js";
import { AgentPicker } from "./agent_picker.js";
import { Agents, Sources } from "./encoding.js";
import { Recording } from "./recording.js";

export class StartPage {
  static SOURCES = [
    { value: "seed", label: "Seed", hint: "The console's sampler draws the depot, vehicles and jobs from this seed, as training and evaluation do." },
    { value: "evaluation", label: "Evaluation report", hint: "Replays one scenario of a stored report under its environment and reward, so every lane's return matches the report row." },
  ];

  static MAX_SEED = 2 ** 31 - 1;

  constructor(app, container) {
    this.app       = app;
    this.container = container;
    this.kind      = Store.read("episode.source", "seed");
    this.runs      = [];
    this.picker    = null;
    this.recent    = [];
    const extra    = `<div class="start__form" data-role="form"></div>`;
    container.innerHTML = `<div class="view__pad start">${PageHead.html({ title: "Episode", lead: "Play every agent on one scenario and step through the vehicle it chose for each job.", extra, form: "hero", figure: HairlineFigure.html("recording") })}<div class="start__body" data-role="body"></div></div>`;
    this.form   = container.querySelector("[data-role=form]");
    this.body   = container.querySelector("[data-role=body]");
    this.figure = container.querySelector("hairline-figure[name=recording]");
    this.body.addEventListener("pointerover", (event) => this.followRow(event.target));
    this.body.addEventListener("focusin", (event) => this.followRow(event.target));
    this.body.addEventListener("pointerleave", () => this.followRow(null));
    this.body.addEventListener("click", (event) => this.onRow(event));
    this.form.addEventListener("click", (event) => this.onClick(event));
    this.form.addEventListener("change", (event) => this.onChange(event));
    this.form.addEventListener("input", (event) => {
      if (event.target.dataset.field) this.syncRecord();
    });
    app.onHealth(() => this.syncRecord());
  }

  followRow(target) {
    const row     = target instanceof Element ? target.closest("tr[data-recent]") : null;
    const episode = row ? this.recent[Number(row.dataset.recent)] : this.recent[0];
    FigureStates.write(this.figure, FigureStates.recording(episode || null));
  }

  readSaved(useContext) {
    const context = this.app.context;
    const saved   = Store.read("episode.form", { seed: 7, run: null, report: null, index: 0 });
    if (useContext && context.run && this.runs.some((run) => run.name === context.run)) saved.run = context.run;
    if (!this.runs.some((run) => run.name === saved.run)) saved.run = this.runs.length ? this.runs[0].name : null;
    const run     = this.runs.find((entry) => entry.name === saved.run);
    const reports = run ? run.reports : [];
    if (!reports.some((report) => report.seed === saved.report)) saved.report = reports.length ? reports[0].seed : null;
    return saved;
  }

  numberField(name, label, value, ch, title) {
    return `<label class="ctl"><span class="ctl__label">${esc(label)}</span><input class="input input--num" data-field="${name}" inputmode="numeric" style="--ch:${ch}" value="${esc(value)}"${title ? ` title="${esc(title)}"` : ""}><span class="field__error" role="alert" data-error="${name}"></span></label>`;
  }

  fieldsHtml() {
    const saved = this.values;
    if (this.kind === "seed") return this.numberField("seed", "Seed", saved.seed, 10);
    if (!this.runs.length) return `<span class="start__none">No run has an evaluation report yet. <a href="#/launch/evaluate">Evaluate a run</a></span>`;
    const run          = this.runs.find((entry) => entry.name === saved.run);
    const reports      = run ? run.reports : [];
    const report       = reports.find((entry) => entry.seed === saved.report);
    const runSelect    = `<select class="select" data-field="run">${this.runs.map((entry) => `<option value="${esc(entry.name)}"${entry.name === saved.run ? " selected" : ""}>${esc(entry.name)}</option>`).join("")}</select>`;
    const reportSelect = `<select class="select" data-field="report">${reports.map((entry) => `<option value="${entry.seed}"${entry.seed === saved.report ? " selected" : ""}>${entry.seed}</option>`).join("")}</select>`;
    return `${PageHead.control("Run", runSelect)}${PageHead.control("Report seed", reportSelect)}${this.numberField("index", "Scenario", saved.index, 4, report ? `0 to ${report.episodes - 1}` : "")}`;
  }

  sourceHtml() {
    const items = StartPage.SOURCES.map((source) => `<button type="button" role="radio" data-source="${source.value}" aria-checked="${this.kind === source.value}" data-hint-title="${esc(source.label)}" data-hint="${esc(source.hint)}">${esc(source.label)}</button>`).join("");
    return `<span class="ctl" role="group" aria-label="Source"><span class="ctl__label">Source</span><span class="segmented" role="radiogroup" aria-label="Scenario source">${items}</span></span>`;
  }

  laneCell(episode, agent) {
    const keys = Agents.sort(Object.keys(episode.lanes)).filter((key) => Agents.style(key) === agent);
    if (!keys.length) return `<td class="num faint">${NONE}</td>`;
    const entry  = episode.lanes[keys[0]];
    const value  = entry.status === "finished" && isNum(entry.return) ? fmtSigned(entry.return, 2) : statusChip(entry.status);
    const others = keys.length > 1 ? ` title="${esc(keys.map((key) => `${Agents.label(key)}: ${isNum(episode.lanes[key].return) ? fmtSigned(episode.lanes[key].return, 2) : episode.lanes[key].status}`).join("; "))}"` : "";
    return `<td class="num"${others}>${value}${keys.length > 1 ? `<small class="start__more">+${keys.length - 1}</small>` : ""}</td>`;
  }

  href(episode) {
    const keys  = Agents.sort(Object.keys(episode.lanes));
    const first = keys.find((key) => episode.lanes[key].status === "finished") || keys[0];
    return `#/episode/ep/${episode.episode_id}/${encodeURIComponent(first)}/0`;
  }

  recentHtml(recent) {
    const lanes = Agents.NAMES.map((name) => `<th class="num">${Agents.chip(name)}</th>`).join("");
    const rows  = recent.length ? recent.map((episode, index) => `
      <tr data-recent="${index}" data-href="${esc(this.href(episode))}">
        <td class="nowrap mono"><a href="${esc(this.href(episode))}">${esc(fmtAge(episode.created))}</a></td>
        <td class="mono" title="${esc(Sources.text(episode.source))}">${esc(Sources.short(episode.source, true))}</td>
        <td class="num">${episode.jobs}</td>
        <td class="num">${episode.vehicles}</td>
        ${Agents.NAMES.map((name) => this.laneCell(episode, name)).join("")}
      </tr>`).join("") : `<tr class="dtable__empty"><td colspan="${4 + Agents.NAMES.length}">No recordings yet.</td></tr>`;
    return `
      <section class="panel panel--flush">
        ${panelHead("Recent recordings", { note: "last ten, return in pts", info: infoText("The last ten recordings, stored under logs/webui/episodes. Each agent column holds that lane's episode return: minus the route hours, minus the penalty per unassigned job. A lane that did not finish shows its state.") })}
        <div class="panel__body"><div class="dtable dtable--static start__recent"><table><thead><tr><th>Recorded</th><th>Scenario</th><th class="num">Jobs</th><th class="num">Vehicles</th>${lanes}</tr></thead><tbody>${rows}</tbody></table></div></div>
      </section>`;
  }

  onRow(event) {
    if (!(event.target instanceof Element) || event.target.closest("a, button")) return;
    const row = event.target.closest("tr[data-href]");
    if (row) this.app.router.go(row.dataset.href);
  }

  limits() {
    const run    = this.runs.find((entry) => entry.name === this.values.run);
    const report = run ? run.reports.find((entry) => entry.seed === this.values.report) : null;
    return {
      seed: { label: "Seed", min: 0, max: StartPage.MAX_SEED, kind: "seed" },
      index: { label: "Scenario index", min: 0, max: report ? report.episodes - 1 : 0, kind: "evaluation" },
    };
  }

  parse(name, limit) {
    const node = this.form.querySelector(`[data-field="${name}"]`);
    if (!node) return { node: null, value: this.values[name], problem: null, short: null };
    const text = node.value.trim();
    if (!/^\d+$/.test(text)) return { node, value: null, problem: `${limit.label} must be a whole number from ${limit.min} to ${limit.max}.`, short: "whole number" };
    const value = Number(text);
    if (value < limit.min || value > limit.max) return { node, value: null, problem: `${limit.label} must be from ${limit.min} to ${limit.max}.`, short: `${limit.min} to ${limit.max}` };
    return { node, value, problem: null, short: null };
  }

  validate() {
    const problems = [];
    for (const [name, limit] of Object.entries(this.limits())) {
      const { node, problem, short } = this.parse(name, limit);
      if (!node) continue;
      node.setAttribute("aria-invalid", String(Boolean(problem)));
      this.form.querySelector(`[data-error="${name}"]`).textContent = short || "";
      if (problem && limit.kind === this.kind) problems.push(problem);
    }
    return problems;
  }

  syncRecord() {
    const button = this.form.querySelector("[data-action=record]");
    if (!button) return;
    const note        = this.form.querySelector("[data-role=record-note]");
    const up          = this.app.servicesUp;
    const needsReport = this.kind === "evaluation" && !this.values.report;
    const invalid     = this.validate();
    button.disabled = !up || needsReport || invalid.length > 0;
    if (!this.app.health) note.textContent = "checking OSRM and VROOM";
    else if (!up) note.innerHTML = statusChip("DOWN", "routing services");
    else if (needsReport) note.textContent = "needs a run with an evaluation report";
    else if (invalid.length) note.innerHTML = `${statusChip("FAIL")} ${esc(invalid.join(" "))}`;
    else note.textContent = "";
  }

  renderForm() {
    this.form.innerHTML = `
      <div class="ctls">${this.sourceHtml()}<a class="btn btn--sm" href="#/lab" data-hint-title="Scenario built by hand" data-hint="Place the depot, vehicles and jobs on the map, or start from a template, then run the agents on it.">Open the Lab</a></div>
      <div class="ctls" data-role="fields">${this.fieldsHtml()}</div>
      <div class="ctls"><span class="ctl start__agents" role="group" aria-label="Agents"><span class="ctl__label">Agents</span><span data-role="picker"></span></span></div>
      <div class="start__record">
        <button type="button" class="btn btn--primary" data-action="record" data-hint-title="Record" data-hint="Every selected agent gets its own lane on the same scenario. A sequential lane probes every vehicle at every step, a few seconds each; the VROOM joint plan takes a tenth of a second.">Record</button>
        <span data-role="record-note" class="start__note"></span>
      </div>
      <div data-role="record-error"></div>`;
    this.picker = new AgentPicker(this.form.querySelector("[data-role=picker]"), { checkpoints: this.checkpoints, preferredRun: this.app.context.run, storeKey: "episode.agents" });
    this.syncRecord();
  }

  readForm() {
    const select = (name) => {
      const node = this.form.querySelector(`[data-field="${name}"]`);
      return node ? node.value : null;
    };
    const values = { ...this.values, run: select("run") || this.values.run, report: select("report") ? Number(select("report")) : this.values.report };
    this.values  = values;
    for (const [name, limit] of Object.entries(this.limits())) {
      const { value } = this.parse(name, limit);
      if (value !== null) values[name] = value;
    }
    Store.write("episode.form", this.values);
  }

  setSource(kind) {
    if (kind === this.kind) return;
    this.readForm();
    this.kind = kind;
    Store.write("episode.source", kind);
    for (const button of this.form.querySelectorAll("button[data-source]")) button.setAttribute("aria-checked", String(button.dataset.source === kind));
    this.form.querySelector("[data-role=fields]").innerHTML = this.fieldsHtml();
    this.syncRecord();
  }

  onChange(event) {
    const target = event.target;
    if (!target.dataset.field) return;
    this.readForm();
    if (target.dataset.field === "run") {
      this.values = this.readSaved();
      this.form.querySelector("[data-role=fields]").innerHTML = this.fieldsHtml();
    }
    this.syncRecord();
  }

  async record() {
    this.readForm();
    const errorNode = this.form.querySelector("[data-role=record-error]");
    errorNode.innerHTML = "";
    const invalid = this.validate();
    if (invalid.length) {
      errorNode.innerHTML = errorBlock("The recording was not started.", invalid.join(" "));
      return;
    }
    const agents = this.picker.agents();
    if (!agents.length) {
      errorNode.innerHTML = errorBlock("Select at least one agent.");
      return;
    }
    const source = this.kind === "seed" ? { kind: "seed", seed: this.values.seed } : { kind: "evaluation", run: this.values.run, report_seed: this.values.report, index: this.values.index };
    let created;
    try {
      created = await Recording.create(source, agents);
    } catch (error) {
      errorNode.innerHTML = errorBlock("The recording was not started.", error.message);
      return;
    }
    this.app.router.go(`#/episode/ep/${created.episode_id}/${encodeURIComponent(created.agent_keys[0])}/0`);
  }

  onClick(event) {
    const source = event.target.closest("button[data-source]");
    if (source) {
      this.setSource(source.dataset.source);
      return;
    }
    const button = event.target.closest("button[data-action=record]");
    if (button && !button.disabled) this.record();
  }

  render(recent) {
    this.recent = recent;
    this.values = this.readSaved(true);
    this.renderForm();
    this.body.innerHTML = this.recentHtml(recent);
    this.followRow(null);
  }

  async show() {
    this.form.innerHTML = "";
    this.body.innerHTML = skeleton(5);
    let checkpoints;
    let runs;
    let episodes;
    try {
      [checkpoints, runs, episodes] = await Promise.all([api.get("/api/checkpoints"), api.get("/api/runs"), api.get("/api/episodes")]);
    } catch (error) {
      this.body.innerHTML = failView("The episode start page could not be loaded.", error.message, error);
      return;
    }
    this.checkpoints = checkpoints.checkpoints;
    this.runs        = runs.runs.filter((run) => run.reports.length);
    this.render(episodes.episodes.slice(0, 10));
  }
}
