import { api } from "../api.js";
import { FindingsList } from "../diagnose/findings_list.js";
import { Links } from "../diagnose/links.js";
import { Agents, Sources } from "../episode/encoding.js";
import { el, esc, fmtAge, fmtFixed, fmtSigned, NONE, plural } from "../format.js";
import { AgentTable } from "../diagnose/agent_table.js";
import { kpiRow } from "../ui/kpi.js";
import { PageHead } from "../ui/page_head.js";
import { focusTarget, infoText, panelHead } from "../ui/panel.js";
import { Popover } from "../ui/popover.js";
import { errorBlock, failView, skeleton, statusTone } from "../ui/status.js";
import { FigureStates } from "../ui/figure_states.js";

const DOCKER = 'sg docker -c "docker compose up -d"';

const OVERVIEW_TIMING = Object.freeze({
  activityPollMs:   15000,
  resizeDebounceMs: 150,
});

export class OverviewView {
  static ACTIVITY = 3;

  constructor(app, root) {
    this.app      = app;
    this.root     = root;
    this.timer    = null;
    this.token    = 0;
    this.selected = null;
    this.report   = null;

    root.appendChild(el(`
      <div class="view__pad over">
        ${PageHead.html({
          title: "Overview",
          form: "hero",
          controls: `${PageHead.control("Run", `<select class="select" data-role="run" aria-label="Run"></select>`)}<span class="ctl" data-role="status-actions"></span>`,
          after: `<section class="panel over__board" data-region="status"><div data-role="status"></div></section>`,
          figure: HairlineFigure.html("plans"),
        })}
        <div data-role="error"></div>
        <section class="panel" data-region="findings">
          ${panelHead("Findings", { info: infoText("Rules flagged WARN or FAIL for the selected run. FAIL rules state their finding; open a row for its numbers, its rule id and its links. The title opens the evidence.") })}
          <div class="panel__body" data-role="findings"></div>
        </section>
        <div class="grid-12 over__pair">
          <section class="panel span-7" data-region="checkpoints">
            ${panelHead("Checkpoints", { info: infoText("Every run directory that holds a policy file; it loads when it is an assignment-v1 checkpoint that restores on the current code.", "Updates: PPO updates the checkpoint was saved after. Vs greedy: model minus greedy insertion on the newest report, paired, in points. A report seed opens that report in Diagnose.") })}
            <div class="panel__body figcard"><div class="figcard__fig">${HairlineFigure.html("checkpoint")}</div><div class="figcard__body" data-role="checkpoints"></div></div>
          </section>
          <section class="panel span-5" data-region="activity">
            ${panelHead("Activity", { info: infoText("Jobs of this server session and the latest recordings.") })}
            <div class="panel__body figcard"><div class="figcard__fig">${HairlineFigure.html("queue")}</div><div class="figcard__body" data-role="activity"></div></div>
          </section>
        </div>
      </div>`));
    this.nodes = {};
    for (const node of root.querySelectorAll("[data-role]")) this.nodes[node.dataset.role] = node;
    this.figures = {};
    for (const node of root.querySelectorAll("hairline-figure")) this.figures[node.getAttribute("name")] = node;
    this.slotNames = [];
    this.figures.checkpoint.addEventListener("figure-pick", (event) => this.pickSlot(event.detail.slot));
    this.nodes.run.addEventListener("change", () => {
      this.selected = this.nodes.run.value;
      this.renderCheckpoints();
      this.loadRun();
    });
    this.nodes.status.addEventListener("click", (event) => this.onRecord(event));
    this.nodes.kpis.addEventListener("click", (event) => this.onKpi(event));
    this.nodes.kpis.addEventListener("keydown", (event) => {
      if (event.key === "Enter" || event.key === " ") this.onKpi(event);
    });
    this.nodes["status-actions"].addEventListener("click", (event) => this.onRecord(event));
    app.onHealth(() => this.syncRecord());

    let timer = null;
    window.addEventListener("resize", () => {
      clearTimeout(timer);
      timer = setTimeout(() => {
        if (this.app.active === "overview" && this.report) this.drawBoard();
      }, OVERVIEW_TIMING.resizeDebounceMs);
    });
  }

  focusSearch() {
    this.nodes.run.focus();
  }

  onKpi(event) {
    const tile = event.target.closest(".kpi[data-kpi=findings]");
    if (!tile) return;
    event.preventDefault();
    focusTarget(this.root.querySelector("[data-region=findings]"));
  }

  leave() {
    clearInterval(this.timer);
    this.timer = null;
  }

  syncRecord() {
    const up = this.app.servicesUp;
    for (const link of this.root.querySelectorAll('a[href="#/episode"].btn')) {
      link.classList.toggle("is-disabled", !up);
      link.setAttribute("aria-disabled", String(!up));
      link.title = up ? "" : `Recording needs OSRM and VROOM: ${DOCKER}`;
    }
  }

  onRecord(event) {
    const link = event.target.closest('a[href="#/episode"]');
    if (link && link.classList.contains("is-disabled")) {
      event.preventDefault();
      return;
    }

    if (event.target.closest('a[href="#/episode"]') && this.run) this.app.setContext(this.run.name, this.run.reports.length ? this.run.reports[0].seed : null);
  }

  static dateline(run, seed, report) {
    const parts = [`updated ${fmtAge(run.mtime)}`];
    if (run.progress) parts.push(`update ${run.progress.update} of ${run.progress.updates}${run.progress.complete ? "" : ", training"}`);
    if (seed !== null) parts.push(`report seed ${seed}`);
    if (report) parts.push(`n = ${report.meta.episodes}`, report.meta.greedy ? "greedy" : "sampled");
    return parts.join(", ");
  }

  static boardNote(sentence, actionHtml) {
    return `<div class="over__note"><p>${esc(sentence)}</p>${actionHtml || ""}</div>`;
  }

  renderHead() {
    const tiles = [...(this.statusTiles || [])];
    if (this.findingCounts) tiles.push({ key: "findings", label: "Findings", detail: "fail / warn", value: `${this.findingCounts.FAIL} / ${this.findingCounts.WARN}`, subs: [`of ${plural(this.findingTotal, "rule")}`], title: "Rules flagged FAIL and WARN for this run. Click to open the list." });
    this.nodes.kpis.innerHTML = tiles.length ? kpiRow(tiles, { columns: 4 }) : "";
    const link                = this.nodes.kpis.querySelector(".kpi[data-kpi=findings]");
    if (link) {
      link.tabIndex = 0;
      link.setAttribute("role", "link");
      link.classList.add("kpi--link");
    }
  }

  drawBoard() {
    if (!this.report) return;
    const info = Popover.infoButton("Agents", infoText(`Mean episode return of every agent in the report of the selected run, and its paired difference against greedy insertion, both with a 95% interval, in points, n = ${this.report.meta.episodes}.`, "Hover a row for its interval. Diagnose holds the full agent table and the scenarios."));
    AgentTable.render(this.nodes.status, this.report, { set: "brief", tail: info });
  }

  renderStatus(run, seed) {
    const record = run.loadable ? `<a class="btn btn--sm btn--quiet" href="#/episode">Record episode</a>` : "";
    if (!run.loadable) {
      this.nodes["status-actions"].innerHTML = `<a class="btn" href="${esc(Links.runs(run.name))}">Open run</a>`;
      this.nodes.status.innerHTML = errorBlock(`${run.name} does not load: ${run.reason || "no reason given"}.`);
      return;
    }
    if (!this.report) {
      this.nodes["status-actions"].innerHTML = record;
      this.syncRecord();
      this.nodes.status.innerHTML = OverviewView.boardNote(`${run.name} loads but has no evaluation report. Evaluating 200 held-out scenarios with the five agents takes about 3 to 4 minutes.`, `<a class="btn btn--primary" href="${esc(Links.evaluate(run.name))}">Evaluate this run</a>`);
      return;
    }

    const report = this.report;
    FigureStates.write(this.figures.plans, FigureStates.plans(report));
    this.nodes.dateline.textContent = OverviewView.dateline(run, seed, report);
    this.nodes["status-actions"].innerHTML = `<a class="btn btn--primary" href="${esc(Links.diagnose(run.name, seed))}">Open in Diagnose</a>${record}`;
    const model      = report.agents.model;
    const paired     = model.paired;
    const separable  = AgentTable.separable(paired);
    this.statusTiles = [
      { key: "return", label: "Model return", value: fmtSigned(model.mean_return), unit: "pts", subs: [`${fmtFixed(model.mean_route_hours, 2)} h, ${fmtFixed(model.mean_unassigned, 2)} unassigned`], title: "Mean episode return on the report scenarios: minus the route hours, minus the penalty per unassigned job." },
      { key: "paired", label: "Vs greedy insertion", value: fmtSigned(paired.mean), unit: "pts", tone: separable ? (paired.mean > 0 ? "gain" : "loss") : "", subs: [`${paired.wins} / ${paired.ties} / ${paired.losses} won, tied, lost`], title: `Model minus greedy insertion on the same scenarios, paired. 95% interval ${fmtSigned(paired.low)} to ${fmtSigned(paired.high)} points${separable ? "" : ", not separable at this n"}.` },
      { key: "gap", label: "Gap to VROOM", value: fmtSigned(model.mean_gap_pct, 1), unit: "%", subs: [`joint plan ${fmtFixed(report.agents.vroom_joint.mean_route_hours, 2)} h`], title: "Model route hours over those of one joint VROOM solve with every job and vehicle, in percent, averaged over scenarios." },
    ];
    this.renderHead();
    this.drawBoard();
    this.syncRecord();
  }

  renderFindings(run, seed, findings) {
    const counts       = FindingsList.counts(findings);
    this.findingCounts = counts;
    this.findingTotal  = findings.length;
    this.renderHead();
    const actions                 = { report: `<a class="btn btn--sm" href="${esc(Links.evaluate(run.name))}">Evaluate this run</a>`, curves: `<a class="btn btn--sm" href="${esc(Links.runs(run.name, "health"))}">Training health</a>` };
    this.nodes.findings.innerHTML = FindingsList.list(findings, { actions, columns: true, emptyText: `No rule is flagged for ${run.name}.` });
  }

  async loadRun() {
    const token               = (this.token += 1);
    this.report               = null;
    this.statusTiles          = [];
    this.findingCounts        = null;
    this.nodes.kpis.innerHTML = "";
    FigureStates.write(this.figures.plans, FigureStates.plans(null));
    const run = this.runs.find((entry) => entry.name === this.selected) || null;
    this.run  = run;
    if (!run) {
      this.nodes.dateline.textContent = "";
      this.nodes["status-actions"].innerHTML = "";
      this.nodes.status.innerHTML   = OverviewView.boardNote("No checkpoint loads on the current code. A training run of the default 80 updates takes about 20 minutes and writes the first usable policy.", `<a class="btn btn--primary" href="#/launch/train">Launch train</a>`);
      this.nodes.findings.innerHTML = `<p class="muted">Findings need a run.</p>`;
      return;
    }

    const seed                      = run.reports.length ? run.reports[0].seed : null;
    this.nodes.dateline.textContent = OverviewView.dateline(run, seed, null);
    this.nodes.status.innerHTML     = skeleton(3);
    this.nodes.findings.innerHTML   = skeleton(3);
    const base                      = `/api/runs/${encodeURIComponent(run.name)}`;
    let report                      = null;
    let findings;
    try {
      [report, findings] = await Promise.all([seed === null ? Promise.resolve(null) : api.get(`${base}/evaluation/${seed}`), api.get(`${base}/findings${seed === null ? "" : `?seed=${seed}`}`)]);
    } catch (error) {
      if (token !== this.token) return;
      this.nodes.status.innerHTML   = errorBlock(`The report of "${run.name}" could not be loaded.`, error.message);
      this.nodes.findings.innerHTML = "";
      return;
    }
    if (token !== this.token) return;
    this.report = report;
    this.renderStatus(run, seed);
    this.renderFindings(run, seed, findings.findings);
  }

  renderCheckpoints() {
    const shelf    = FigureStates.checkpoints(this.runs, this.selected);
    this.slotNames = shelf.names;
    FigureStates.write(this.figures.checkpoint, shelf.state);
    const byRun = new Map(this.runs.map((run) => [run.name, run]));
    const dash  = `<span class="faint">${NONE}</span>`;
    const rows  = this.checkpoints.map((checkpoint) => {
      const run     = byRun.get(checkpoint.run);
      const brief   = run && run.reports.length ? run.reports[0] : null;
      const model   = brief ? brief.agents.model : null;
      const reports = checkpoint.reports.length ? checkpoint.reports.map((seed) => `<a href="${esc(Links.diagnose(checkpoint.run, seed))}" data-hint="Open the report in Diagnose">${seed}</a>`).join(", ") : dash;
      const word    = checkpoint.loadable ? "LOADABLE" : "NOT LOADABLE";
      const hint    = ` data-hint="${esc(checkpoint.reason || "an assignment-v1 checkpoint that restores")}" data-hint-title="${word.toLowerCase()}"`;
      const vs      = model ? `<span class="${AgentTable.separable(model.paired) ? (model.paired.mean > 0 ? "gain" : "loss") : ""}" data-hint="${esc(`95% interval ${fmtSigned(model.paired.low)} to ${fmtSigned(model.paired.high)}`)}">${fmtSigned(model.paired.mean)}</span>` : dash;
      return `
        <tr${checkpoint.run === this.selected ? ' aria-selected="true"' : ""}>
          <td class="over__run"><span class="state state--${checkpoint.loadable ? "pass" : "fail"}"${hint}><i></i><span class="sr-only">${word.toLowerCase()}</span></span><a href="${esc(Links.runs(checkpoint.run))}">${esc(checkpoint.run)}</a></td>
          <td class="num">${esc(fmtAge(checkpoint.mtime).replace(/ ago$/, ""))}</td>
          <td class="num">${checkpoint.update_index === null ? dash : checkpoint.update_index}</td>
          <td class="num">${vs}</td>
          <td class="num">${reports}</td>
        </tr>`;
    }).join("");
    this.nodes.checkpoints.innerHTML = this.checkpoints.length ? `
      <div class="dtable dtable--dense dtable--static"><table>
        <thead><tr><th data-hint="State dot: loadable or not">Run</th><th class="num" data-hint="Time since the checkpoint file was written">Saved</th><th class="num" data-hint="PPO updates the checkpoint was saved after">Updates</th><th class="num" data-hint="Model minus greedy insertion, paired, newest report">Vs greedy<small>pts</small></th><th class="num" data-hint="Seeds with an evaluation report">Report</th></tr></thead>
        <tbody>${rows}</tbody>
      </table></div>` : `<p class="muted">No run holds a checkpoint yet. <a href="#/launch/train">Launch train</a></p>`;
  }

  pickSlot(slot) {
    const name = this.slotNames[slot];
    const run  = this.runs ? this.runs.find((entry) => entry.name === name) : null;
    if (!run) return;
    if (!run.has_checkpoint) {
      this.app.router.go(Links.runs(run.name));
      return;
    }
    this.selected        = run.name;
    this.nodes.run.value = run.name;
    this.renderCheckpoints();
    this.loadRun();
  }

  async loadActivity() {
    let jobs;
    let episodes;
    try {
      [jobs, episodes] = await Promise.all([api.get("/api/jobs"), api.get("/api/episodes")]);
    } catch (error) {
      this.nodes.activity.innerHTML = errorBlock("Jobs and recordings could not be loaded.", error.message);
      return;
    }
    FigureStates.write(this.figures.queue, FigureStates.queue(jobs.jobs));
    const row     = (state, href, title, sub, age, hint) => `<li class="actlist__row"${hint ? ` data-hint="${esc(hint)}"` : ""}><span class="state state--${statusTone(state)}"><i></i><span class="sr-only">${esc(state)}</span></span><a class="actlist__title" href="${esc(href)}">${esc(title)}${sub ? ` <span class="actlist__sub">${esc(sub)}</span>` : ""}</a><span class="actlist__state">${state === "finished" ? "" : esc(state)}</span><span class="actlist__age">${esc(age)}</span></li>`;
    const jobRows = jobs.jobs.slice(0, OverviewView.ACTIVITY).map((job) => {
      const state = job.status === "failed" && job.stopped ? "stopped" : job.status;
      const run   = job.overrides && job.overrides["io.run_name"] ? job.overrides["io.run_name"] : "";
      return row(state, `#/console/${job.job_id}`, job.title, run, fmtAge(Date.parse(job.started) / 1000).replace(/ ago$/, ""), `${job.title}${run ? `, ${run}` : ""}, ${state}, started ${job.started.replace("T", " ").slice(0, 16)}`);
    }).join("");
    const episodeRows = episodes.episodes.slice(0, OverviewView.ACTIVITY).map((episode) => {
      const keys = Agents.sort(Object.keys(episode.lanes));
      return row(episode.status, `#/episode/ep/${episode.episode_id}/${encodeURIComponent(keys[0])}/0`, Sources.short(episode.source, true), "", fmtAge(episode.created).replace(/ ago$/, ""), `${Sources.text(episode.source)}, ${plural(keys.length, "agent")}, ${episode.status}`);
    }).join("");
    this.nodes.activity.innerHTML = `
      <div class="actlist__head"><h4 class="ctl__label">Jobs</h4><a class="actlist__all" href="#/console">All jobs</a></div>
      ${jobRows ? `<ul class="actlist">${jobRows}</ul>` : `<p class="muted">No job in this server session. <a href="#/launch">Open Launch</a></p>`}
      <div class="actlist__head over__sub"><h4 class="ctl__label">Recordings</h4><a class="actlist__all" href="#/episode">All recordings</a></div>
      ${episodeRows ? `<ul class="actlist">${episodeRows}</ul>` : `<p class="muted">No recording yet. <a href="#/episode">Open Episode</a></p>`}`;
  }

  async load() {
    const token                = (this.token += 1);
    this.nodes.error.innerHTML = "";
    let runs;
    let checkpoints;
    try {
      [runs, checkpoints] = await Promise.all([api.get("/api/runs"), api.get("/api/checkpoints")]);
    } catch (error) {
      this.nodes.error.innerHTML = failView("The runs and checkpoints could not be loaded.", error.message, error);
      return;
    }
    if (token !== this.token) return;
    this.runs        = runs.runs;
    this.checkpoints = checkpoints.checkpoints;
    this.loadActivity();

    const context    = this.app.context;
    const loadable   = this.runs.filter((run) => run.loadable);
    const remembered = this.runs.find((entry) => entry.name === context.run && entry.reports.length);
    const preferred  = this.selected || (remembered ? remembered.name : null);
    const run        = this.runs.find((entry) => entry.name === preferred && entry.has_checkpoint) || loadable.find((entry) => entry.reports.length) || loadable[0] || null;
    this.selected    = run ? run.name : null;
    this.renderCheckpoints();
    const options            = this.runs.filter((entry) => entry.has_checkpoint);
    this.nodes.run.innerHTML = options.length ? options.map((entry) => `<option value="${esc(entry.name)}"${entry.name === this.selected ? " selected" : ""}>${esc(entry.name)}${entry.loadable ? "" : " (not loadable)"}</option>`).join("") : `<option>none</option>`;
    this.nodes.run.disabled  = !options.length;
    await this.loadRun();
  }

  enter() {
    this.load();
    if (!this.timer) this.timer = setInterval(() => this.loadActivity(), OVERVIEW_TIMING.activityPollMs);
  }
}
