import { api } from "../api.js";
import { AgentTable, Student } from "../diagnose/agent_table.js";
import { FindingsList } from "../diagnose/findings_list.js";
import { Links } from "../diagnose/links.js";
import { Agents } from "../episode/encoding.js";
import { el, esc, fmtFixed, fmtInt, fmtSigned, isNum, NONE, plural } from "../format.js";
import { ColumnChart, IntervalPlot, Scatter } from "../ui/charts.js";
import { kpiRow } from "../ui/kpi.js";
import { PageHead } from "../ui/page_head.js";
import { infoText, panelHead } from "../ui/panel.js";
import { emptyBlock, failView, skeleton } from "../ui/status.js";
import { FigureStates } from "../ui/figure_states.js";
import { DataTable } from "../ui/table.js";
import { Segmented } from "../ui/tabs.js";
import { Tooltip } from "../ui/tooltip.js";

const REFERENCES = ["greedy_insertion", "vroom_joint", "nearest", "random"];

export class ScenarioGroups {
  static bands(meta) {
    const lo = meta.env.jobs_min;
    const hi = meta.env.jobs_max;
    const width = Math.max(1, Math.ceil((hi - lo + 1) / 3));
    const bands = [];
    for (let start = lo; start <= hi; start += width) bands.push([start, Math.min(hi, start + width - 1)]);
    return bands;
  }

  static rows(report) {
    const difference = (scenario) => scenario.return.model - scenario.return.greedy_insertion;
    const row = (label, scenarios) => {
      const interval = Student.interval(scenarios.map(difference));
      return { label, mean: interval.mean, lo: interval.low, hi: interval.high, n: interval.n, style: "model" };
    };
    const fleets = [...new Set(report.scenarios.map((scenario) => scenario.vehicles))].sort((a, b) => a - b);
    const byFleet = fleets.map((size) => row(plural(size, "vehicle"), report.scenarios.filter((scenario) => scenario.vehicles === size)));
    const byJobs = ScenarioGroups.bands(report.meta).map(([lo, hi]) => [lo, hi, report.scenarios.filter((scenario) => scenario.jobs >= lo && scenario.jobs <= hi)]).filter(([, , scenarios]) => scenarios.length).map(([lo, hi, scenarios]) => row(lo === hi ? plural(lo, "job") : `${lo} to ${hi} jobs`, scenarios));
    return [row("all scenarios", report.scenarios), ...byFleet, ...byJobs];
  }
}

export class DiagnoseView {
  constructor(app, root) {
    this.app = app;
    this.root = root;
    this.runs = [];
    this.run = null;
    this.seed = null;
    this.report = null;
    this.findings = [];
    this.reference = "greedy_insertion";
    this.table = null;
    this.token = 0;

    root.appendChild(el(`
      <div class="view__pad diag">
        ${PageHead.html({
          title: "Diagnose",
          controls: `${PageHead.control("Run", `<select class="select" data-role="run" aria-label="Run"></select>`)}<label class="ctl" data-role="seedwrap"><span class="ctl__label">Report seed</span><select class="select" data-role="seed" aria-label="Report"></select></label><a class="btn btn--sm btn--quiet" data-role="evaluate" href="#/launch/evaluate">Evaluate</a>`,
          extra: `<div data-role="flags"></div>`,
          figure: `${HairlineFigure.html("diverge")}${HairlineFigure.html("fleet")}`,
          form: "duo",
        })}
        <div data-role="error"></div>
        <div data-role="content" class="diag__content"></div>
      </div>`));
    this.runSelect = root.querySelector("[data-role=run]");
    this.seedSelect = root.querySelector("[data-role=seed]");
    this.seedWrap = root.querySelector("[data-role=seedwrap]");
    this.dateline = root.querySelector("[data-role=dateline]");
    this.kpis = root.querySelector("[data-role=kpis]");
    this.flags = root.querySelector("[data-role=flags]");
    this.evaluateLink = root.querySelector("[data-role=evaluate]");
    this.errorNode = root.querySelector("[data-role=error]");
    this.content = root.querySelector("[data-role=content]");
    this.figures = { diverge: root.querySelector("hairline-figure[name=diverge]"), share: root.querySelector("hairline-figure[name=fleet]") };

    this.runSelect.addEventListener("change", () => this.app.router.go(Links.diagnose(this.runSelect.value, null)));
    this.seedSelect.addEventListener("change", () => this.app.router.go(Links.diagnose(this.run, this.seedSelect.value)));

    app.keys.bind("diagnose", "j", "Next row of the scenario table", () => this.moveRow(1));
    app.keys.bind("diagnose", "k", "Previous row of the scenario table", () => this.moveRow(-1));
    app.keys.bind("diagnose", "Enter", "Open the selected scenario in Episode", () => this.openSelected());

    let timer = null;
    window.addEventListener("resize", () => {
      clearTimeout(timer);
      timer = setTimeout(() => {
        if (this.app.active === "diagnose" && this.report) this.drawCharts();
      }, 150);
    });
  }

  focusSearch() {
    this.runSelect.focus();
  }

  leave() {}

  async enter(parts, query) {
    const token = (this.token += 1);
    this.errorNode.innerHTML = "";
    try {
      this.runs = (await api.get("/api/runs")).runs;
    } catch (error) {
      if (token !== this.token) return;
      this.runs = [];
      this.clearReport();
      this.renderSelectors(null, null);
      this.content.innerHTML = "";
      this.errorNode.innerHTML = failView("The run list could not be loaded.", error.message, error);
      return;
    }
    if (token !== this.token) return;

    const context = this.app.context;
    const withReports = this.runs.filter((run) => run.reports.length);
    const wanted = parts[0] || (withReports.some((run) => run.name === context.run) ? context.run : null) || (withReports.find((run) => run.loadable) || withReports[0] || {}).name;
    if (!wanted) {
      this.clearReport();
      this.renderSelectors(null, null);
      this.content.innerHTML = `<section class="panel"><div class="panel__body">${emptyBlock("No run has an evaluation report yet. Evaluating 200 held-out scenarios with the five agents takes about 3 to 4 minutes.", `<a class="btn" href="#/launch/evaluate">Open Launch: evaluate</a>`)}</div></section>`;
      return;
    }
    const run = this.runs.find((entry) => entry.name === wanted);
    if (!run) {
      this.clearReport();
      this.renderSelectors(null, wanted);
      this.content.innerHTML = failView(`Run "${wanted}" does not exist.`, "The hash names a run that is not in the runs directory.", { status: 404 });
      return;
    }
    const seeds = run.reports.map((report) => report.seed);
    const seed = parts[1] !== undefined && seeds.includes(Number(parts[1])) ? Number(parts[1]) : parts[1] === undefined && context.run === run.name && seeds.includes(context.seed) ? context.seed : seeds[0];
    if (seed !== undefined && (parts[0] !== run.name || Number(parts[1]) !== seed)) {
      this.app.router.replace(Links.diagnose(run.name, seed, query.panel));
      return;
    }

    this.clearReport();
    this.run = run.name;
    this.seed = seed === undefined ? null : seed;
    this.renderSelectors(run, null);
    this.evaluateLink.href = Links.evaluate(run.name);

    if (this.seed === null) {
      this.content.innerHTML = `<section class="panel"><div class="panel__body">${emptyBlock(`Run "${run.name}" has no evaluation report. Evaluating 200 held-out scenarios with the five agents takes about 3 to 4 minutes.`, run.loadable ? `<a class="btn btn--primary" href="${esc(Links.evaluate(run.name))}">Evaluate this run</a>` : "")}</div></section>`;
      return;
    }

    this.app.setContext(this.run, this.seed);
    this.content.innerHTML = `<section class="panel"><div class="panel__body">${skeleton(5)}</div></section>`;
    let report;
    let findings;
    try {
      [report, findings] = await Promise.all([api.get(`/api/runs/${encodeURIComponent(this.run)}/evaluation/${this.seed}`), api.get(`/api/runs/${encodeURIComponent(this.run)}/findings?seed=${this.seed}`)]);
    } catch (error) {
      if (token !== this.token) return;
      this.content.innerHTML = "";
      this.errorNode.innerHTML = failView(`The report of "${this.run}", seed ${this.seed}, could not be loaded.`, error.message, error);
      return;
    }
    if (token !== this.token) return;
    this.report = report;
    this.findings = findings.findings;
    this.render();
    if (query.panel) this.focusPanel(query.panel);
  }

  clearReport() {
    this.run = null;
    this.seed = null;
    this.report = null;
    this.findings = [];
    this.table = null;
    this.dateline.textContent = "";
    this.kpis.innerHTML = "";
    this.flags.innerHTML = "";
    this.evaluateLink.href = "#/launch/evaluate";
    this.writeFigures();
  }

  writeFigures() {
    FigureStates.write(this.figures.diverge, FigureStates.diverge(this.report));
    FigureStates.write(this.figures.share, FigureStates.share(this.report));
  }

  renderSelectors(run, missing) {
    const ordered = [...this.runs].sort((a, b) => Number(Boolean(b.loadable && b.reports.length)) - Number(Boolean(a.loadable && a.reports.length)) || Number(b.reports.length > 0) - Number(a.reports.length > 0));
    const placeholder = run ? "" : `<option value="" selected disabled>${missing ? `${esc(missing)} (not found)` : "no run selected"}</option>`;
    this.runSelect.innerHTML = placeholder + ordered.map((entry) => `<option value="${esc(entry.name)}"${run && entry.name === run.name ? " selected" : ""}>${esc(entry.name)}${entry.reports.length ? "" : " (no report)"}${entry.loadable === false ? " (not loadable)" : ""}</option>`).join("");
    this.runSelect.disabled = !this.runs.length;
    const seeds = run ? run.reports.map((report) => report.seed) : [];
    this.seedSelect.innerHTML = seeds.length ? seeds.map((seed) => `<option value="${seed}"${seed === this.seed ? " selected" : ""}>${seed}</option>`).join("") : `<option>none</option>`;
    this.seedSelect.disabled = seeds.length < 2;
    this.seedWrap.hidden = seeds.length < 2;
  }

  renderFacts() {
    const meta = this.report.meta;
    this.dateline.textContent = [plural(meta.episodes, "scenario"), `seeds ${meta.seed} to ${meta.seed + meta.episodes - 1}`, meta.greedy ? "greedy" : "sampled", `update ${meta.update_index}`, `${Math.round(meta.seconds)} s`].join(", ");
    const actions = { report: `<a class="btn btn--sm" href="${esc(Links.evaluate(this.run))}">Evaluate this run</a>`, curves: `<a class="btn btn--sm" href="${esc(Links.runs(this.run, "health"))}">Training health</a>` };
    this.flags.innerHTML = FindingsList.strip(this.findings, { actions, scope: `Rules over report seed ${this.seed}, the checkpoint and the training curves.` });
  }

  render() {
    this.renderFacts();
    const meta = this.report.meta;
    const model = this.report.model;
    this.content.innerHTML = `
      <section class="panel" data-panel="agents">
        ${panelHead("Agents", { note: `pts, n = ${meta.episodes}`, info: AgentTable.info(this.report) })}
        <div class="panel__body" data-role="agents"></div>
      </section>
      <div class="grid-12">
        <section class="panel span-5 diag__scatter" data-panel="paired-scatter">
          ${panelHead("Model against", { note: "pts", info: infoText("One point per scenario: the model's return against the return of the chosen agent on the same scenario.", "Points above the diagonal are scenarios the model won. Click a point to replay the scenario in Episode with every agent."), actions: `<span data-role="reference"></span>` })}
          <div class="panel__body"><div data-role="scatter"></div></div>
        </section>
        <section class="panel panel--flush span-7" data-panel="scenarios">
          ${panelHead("Scenarios", { note: "worst for the model first", info: infoText("One row per held-out scenario. Vs greedy and vs joint are the model's return minus that agent's on the same scenario, in points; negative means the model did worse. Route hours, gap and unassigned are the model's.", "J and K move, Enter or a click replays the scenario in Episode with the five agents. The Columns menu holds the seed and every agent's return.") })}
          <div class="panel__body"><div data-role="scenarios" class="diag__scenarios"></div></div>
        </section>
      </div>
      <div class="grid-12">
        <section class="panel span-7" data-panel="by-size">
          ${panelHead("Model minus greedy insertion by scenario size", { note: "pts per scenario", info: infoText("Mean paired return difference, model minus greedy insertion, over the scenarios of each fleet size and each band of job counts, with a 95% Student t interval.", "A group of one scenario has no interval.") })}
          <div class="panel__body"><div data-role="by-size"></div></div>
        </section>
        <section class="panel span-5" data-panel="decisions">
          ${panelHead("Vehicle share", { note: `% of ${fmtInt(model.decisions)} picks`, info: infoText("Share of the model's picks per fleet index, over every decision on the report scenarios.", "Index 2 exists only in fleets of three or more and index 3 only in fleets of four, so their shares are lower by construction. One index taking 90% of the picks fails the collapse rule.") })}
          <div class="panel__body"><div data-role="vehicle-share"></div></div>
        </section>
      </div>`;

    const available = REFERENCES.filter((key) => this.report.agents[key]).map((key) => ({ value: key, label: Agents.label(key) }));
    if (!available.some((option) => option.value === this.reference)) this.reference = available[0].value;
    new Segmented(this.content.querySelector("[data-role=reference]"), available, this.reference, (value) => {
      this.reference = value;
      this.drawScatter();
    }, "Reference agent");

    this.writeFigures();
    this.buildScenarios();
    this.renderDecisions();
    this.drawCharts();
  }

  renderDecisions() {
    const model = this.report.model;
    const ev = model.explained_variance;
    const decisions = `of ${fmtInt(model.decisions)} decisions`;
    this.kpis.innerHTML = kpiRow([
      { key: "confidence", label: "Chosen probability", value: fmtFixed(model.mean_chosen_probability, 2), subs: [decisions], title: "Mean policy probability of the vehicle the model picked, over its greedy picks on the report scenarios." },
      { key: "critic", label: "Critic", value: isNum(ev) ? fmtFixed(ev, 2) : NONE, subs: ["explained variance"], title: isNum(ev) ? "Explained variance of the critic's value estimate against the return to go, over the same decisions." : "The returns to go do not vary, so explained variance is undefined." },
      { key: "bias", label: "Value bias", value: fmtSigned(model.value_bias, 3), unit: "pts", subs: ["estimate minus return"], title: "Mean value estimate minus the return to go, in points." },
    ], { columns: 3 });
  }

  drawCharts() {
    AgentTable.render(this.content.querySelector("[data-role=agents]"), this.report);
    this.drawScatter();
    IntervalPlot.render(this.content.querySelector("[data-role=by-size]"), ScenarioGroups.rows(this.report), { zeroLine: true, signed: true, xLabel: "model minus greedy insertion, pts" });
    const shares = this.report.model.vehicle_share.map((share, index) => ({ label: String(index), value: share * 100, tip: Tooltip.rows(`vehicle index ${index}`, [["share of picks", `${fmtFixed(share * 100, 1)}%`], ["picks", fmtInt(this.report.model.decisions)]]) }));
    ColumnChart.render(this.content.querySelector("[data-role=vehicle-share]"), shares, { xLabel: "vehicle index", yLabel: "% of picks", height: 212, digits: 1 });
  }

  drawScatter() {
    const node = this.content.querySelector("[data-role=scatter]");
    const reference = this.reference;
    const points = this.report.scenarios.map((scenario) => ({ x: scenario.return[reference], y: scenario.return.model, title: `Scenario ${scenario.index}, ${plural(scenario.jobs, "job")}, ${plural(scenario.vehicles, "vehicle")}`, scenario }));
    Scatter.render(node, points, { xLabel: `${Agents.label(reference)} return`, yLabel: "model return", height: this.scatterHeight(node), onClick: (point) => this.openScenario(point.scenario) });
  }

  scatterHeight(node) {
    const table = this.content.querySelector("[data-panel=scenarios] .dtable");
    if (!table || !table.offsetHeight) return 320;
    const height = table.getBoundingClientRect().bottom - 18 - node.getBoundingClientRect().top;
    return Math.round(Math.max(240, Math.min(420, height)));
  }

  scenarioHash(scenario) {
    return Links.episode(this.run, this.seed, scenario.index);
  }

  openScenario(scenario) {
    this.app.router.go(this.scenarioHash(scenario));
  }

  buildScenarios() {
    const versus = (agent) => (row) => row.return.model - row.return[agent];
    const signed = (value) => `<span class="${isNum(value) && Math.abs(value) > 5e-7 ? (value > 0 ? "gain" : "loss") : ""}">${fmtSigned(value)}</span>`;
    const worst = Math.max(1e-9, ...this.report.scenarios.map((row) => Math.max(0, -versus("greedy_insertion")(row))));
    const agentReturn = (agent) => ({ key: `return_${agent}`, label: Agents.label(agent), unit: "pts", numeric: true, hideable: true, hidden: true, full: `Return of ${Agents.label(agent)}`, sortValue: (row) => row.return[agent], render: (row) => fmtSigned(row.return[agent]) });

    const columns = [
      { key: "index", label: "Scenario", numeric: true, render: (row) => `<a href="${esc(this.scenarioHash(row))}" data-hint="Replay with every agent in Episode">${row.index}</a>` },
      { key: "seed", label: "Seed", numeric: true, hideable: true, hidden: true },
      { key: "jobs", label: "Jobs", numeric: true },
      { key: "vehicles", label: "Vehicles", numeric: true },
      { key: "vs_greedy", label: "Vs greedy", full: "Model minus greedy insertion return", unit: "pts", numeric: true, sortValue: versus("greedy_insertion"), render: (row) => signed(versus("greedy_insertion")(row)), bar: { value: (row) => Math.max(0, -versus("greedy_insertion")(row)), max: () => worst } },
      { key: "vs_joint", label: "Vs joint", full: "Model minus VROOM joint return", unit: "pts", numeric: true, sortValue: versus("vroom_joint"), render: (row) => signed(versus("vroom_joint")(row)) },
      { key: "route_hours", label: "Route", full: "Model route hours", unit: "h", numeric: true, sortValue: (row) => row.route_hours.model, render: (row) => fmtFixed(row.route_hours.model, 2) },
      { key: "gap", label: "Gap", full: "Model route hours over the VROOM joint plan", unit: "%", numeric: true, sortValue: (row) => row.gap_pct.model, render: (row) => fmtSigned(row.gap_pct.model, 1) },
      { key: "unassigned", label: "Unassigned", full: "Jobs the model left unassigned", unit: "jobs", numeric: true, sortValue: (row) => row.unassigned.model, render: (row) => (row.unassigned.model ? `<span class="loss">${row.unassigned.model}</span>` : "0") },
      ...Agents.NAMES.filter((agent) => this.report.agents[agent]).map(agentReturn),
    ];

    this.table = new DataTable(this.content.querySelector("[data-role=scenarios]"), {
      columns,
      rowKey: (row) => row.index,
      storeKey: "diagnose.scenarios",
      menuHost: this.content.querySelector("[data-panel=scenarios] [data-role=panel-actions]"),
      sort: { key: "vs_greedy", descending: false },
      onOpen: (row) => this.openScenario(row),
      emptyText: "The report holds no scenario.",
    });
    this.table.setRows(this.report.scenarios);
    const first = this.table.sortedRows()[0];
    if (first) this.table.setSelected(first.index);
  }

  moveRow(step) {
    if (!this.table || !this.report) return false;
    const rows = this.table.sortedRows();
    const at = rows.findIndex((row) => String(row.index) === this.table.selected);
    const next = rows[Math.max(0, Math.min(rows.length - 1, at + step))];
    if (next) this.table.setSelected(next.index, true);
    return true;
  }

  openSelected() {
    if (!this.table || !this.report || this.table.selected === null) return false;
    const focus = document.activeElement;
    if (focus && focus !== document.body && !this.table.container.contains(focus)) return false;
    this.openScenario(this.table.find(this.table.selected));
    return true;
  }

  focusPanel(key) {
    const panel = this.content.querySelector(`[data-panel="${CSS.escape(key)}"]`);
    if (!panel) return;
    panel.scrollIntoView({ block: "start", behavior: "auto" });
    panel.classList.add("is-target");
    setTimeout(() => panel.classList.remove("is-target"), 2400);
  }
}
