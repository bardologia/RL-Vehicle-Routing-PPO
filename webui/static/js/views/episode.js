import { api } from "../api.js";
import { el, esc, icon, plural } from "../format.js";
import { keys } from "../keys.js";
import { Router } from "../router.js";
import { AgentPicker } from "../episode/agent_picker.js";
import { Compare } from "../episode/compare.js";
import { DecisionPanel } from "../episode/decision_panel.js";
import { Agents } from "../episode/encoding.js";
import { KpiStrip } from "../episode/kpi_strip.js";
import { MapView } from "../episode/map_view.js";
import { JobTable, RouteTable } from "../episode/plan_tables.js";
import { Recording } from "../episode/recording.js";
import { StartPage } from "../episode/start_page.js";
import { Timeline } from "../episode/timeline.js";
import { Drawer } from "../ui/drawer.js";
import { Popover } from "../ui/popover.js";
import { errorBlock, failView, skeleton } from "../ui/status.js";
import { FigureStates } from "../ui/figure_states.js";

export class EpisodeView {
  static PLAY_MS = 900;

  constructor(app, root) {
    this.app         = app;
    this.root        = root;
    this.recording   = null;
    this.selected    = { lane: null, index: null };
    this.pending     = null;
    this.missingLane = null;
    this.isolated    = null;
    this.playTimer   = null;
    this.token       = 0;
    this.built       = false;

    this.startNode  = el(`<div class="episode-start"></div>`);
    this.recordNode = el(`<div class="ep hidden"></div>`);
    root.append(this.startNode, this.recordNode);
    this.start = new StartPage(app, this.startNode);

    this.bindKeys();
    app.onHealth(() => {
      if (this.built && this.recording && this.recording.status) this.renderBar();
    });
  }

  lane(key) {
    if (!this.recording) return null;
    return this.recording.lane(key === undefined ? this.selected.lane : key);
  }

  active() {
    const lane = this.lane();
    return Boolean(this.built && lane && lane.trace && this.selected.index !== null);
  }

  showRecording() {
    this.startNode.classList.add("hidden");
    this.recordNode.classList.remove("hidden");
    document.documentElement.dataset.episode = "record";
    this.app.backdrop.setStopped(true);
  }

  async reportRecording(run, seed, index) {
    const [{ meta }, { episodes }] = await Promise.all([api.get(`/api/runs/${encodeURIComponent(run)}/evaluation/${seed}`), api.get("/api/episodes")]);
    const model  = Agents.key({ agent: "model", run_name: run, greedy: meta.greedy });
    const wanted = [model, ...Agents.NAMES.filter((name) => name !== "model")];
    const match  = episodes.find((episode) => {
      const source = episode.source;
      if (source.kind !== "evaluation" || source.run !== run || source.report_seed !== seed || source.index !== index) return false;
      return wanted.every((key) => episode.lanes[key] && ["finished", "queued", "running"].includes(episode.lanes[key].status));
    });
    if (match) return { episodeId: match.episode_id, model };
    const agents = [{ agent: "model", run_name: run, greedy: meta.greedy }, ...Agents.NAMES.filter((name) => name !== "model").map((agent) => ({ agent }))];
    return { episodeId: (await Recording.create({ kind: "evaluation", run, report_seed: seed, index }, agents)).episode_id, model };
  }

  settleSelection() {
    const ready = this.recording.ready;
    if (!ready.length) return false;
    const pending = this.pending;
    const index   = pending && pending.index !== null ? pending.index : 0;
    if (pending) {
      const wanted = pending.lane ? this.lane(pending.lane) : null;
      if (wanted && wanted.trace) {
        this.selected = { lane: wanted.key, index: wanted.trace.clamp(index) };
        this.pending  = null;
        return true;
      }
      if (wanted && Recording.ACTIVE.includes(wanted.info.status)) {
        if (this.selected.index !== null) return false;
        this.selected = { lane: ready[0].key, index: ready[0].trace.clamp(index) };
        return true;
      }
      if (pending.lane && !wanted) this.missingLane = pending.lane;
      this.pending = null;
    }
    if (this.lane() && this.lane().trace && this.selected.index !== null) return false;
    this.selected = { lane: ready[0].key, index: ready[0].trace.clamp(index) };
    return true;
  }

  titleParts() {
    const status = this.recording.status;
    const source = status.source;
    const size   = `${plural(status.jobs, "job")}, ${plural(status.vehicles, "vehicle")}`;
    if (source.kind === "evaluation") return { title: `${source.run}, scenario ${source.index}`, meta: `report ${source.report_seed}, seed ${source.seed}, ${size}`, hint: `Scenario ${source.index} of the evaluation report at seed ${source.report_seed}, played under that report's environment and reward.` };
    if (source.kind === "seed") return { title: `Seed ${source.seed}`, meta: size, hint: "Scenario drawn by the console's sampler from this seed." };
    return { title: source.name ? `Lab, ${source.name}` : "Lab scenario", meta: `seed ${source.seed}, ${size}`, hint: "Scenario built in the Lab; the seed drives the random agent." };
  }

  renderBar() {
    if (!this.recording || !this.recording.status) {
      this.barNode.innerHTML = `<span class="muted">Opening the recording.</span>`;
      return;
    }
    const reopen   = Popover.current && this.barNode.contains(Popover.current.anchor) ? Popover.current.anchor.dataset.action : null;
    const lane     = this.lane();
    const trace    = lane && lane.trace ? lane.trace : null;
    const running  = this.recording.running;
    const playing  = Boolean(this.playTimer);
    const position = !trace || this.selected.index === null ? "no step yet" : trace.sequential ? `step ${this.selected.index + 1} of ${trace.length}` : "joint plan";
    const { title, meta, hint } = this.titleParts();
    const up = this.app.servicesUp;

    this.barNode.innerHTML = `
      <a class="tbtn" href="#/episode" title="Episodes" aria-label="Back to the episode start page">${icon("back")}</a>
      <span class="ep__source" data-hint-title="${esc(title)}" data-hint="${esc(hint)}"><b>${esc(title)}</b><span class="ep__meta">${esc(meta)}</span></span>
      <span class="ep__transport" role="group" aria-label="Playback">
        <button type="button" class="tbtn" data-action="back" title="Previous step (Left)" aria-label="Previous step">${icon("step-back")}</button>
        <button type="button" class="tbtn tbtn--play" data-action="play" title="Play or pause (Space)" aria-label="${playing ? "Pause" : "Play"}" aria-pressed="${playing}">${icon(playing ? "pause" : "play")}</button>
        <button type="button" class="tbtn" data-action="forward" title="Next step (Right)" aria-label="Next step">${icon("step-forward")}</button>
        <span class="readout ep__position">${position}</span>
      </span>
      <span class="ep__spacer"></span>
      <a class="btn btn--sm" href="#/lab?episode=${esc(this.recording.id)}" data-hint-title="Open in the Lab" data-hint="Load this scenario and its plans into the Lab, to edit it or compare the plans side by side.">Open in Lab</a>
      <button type="button" class="btn btn--sm" data-action="add" aria-haspopup="dialog" aria-expanded="false"${up ? "" : ' disabled title="Needs OSRM and VROOM"'}>Add agent</button>
      ${running ? `<button type="button" class="btn btn--sm" data-action="cancel">Cancel queued</button>` : ""}
      <div class="ep__error" data-role="bar-error"></div>`;
    if (reopen) Popover.reanchor(this.barNode.querySelector(`[data-action="${reopen}"]`));
  }

  missingNote() {
    const shown    = this.lane() ? ` The ${Agents.label(this.selected.lane)} lane is shown instead.` : "";
    const recorded = this.recording.lanes.map((lane) => Agents.label(lane.key)).join(", ");
    return `<p class="noteblock"><span>The link asks for the <b>${esc(Agents.label(this.missingLane))}</b> lane, which is not part of this recording. Recorded lanes: ${esc(recorded)}.${esc(shown)}</span><button type="button" class="btn btn--sm" data-action="dismiss-missing">Dismiss</button></p>`;
  }

  renderAlerts() {
    if (!this.recording) return;
    const failed              = this.recording.lanes.filter((lane) => lane.info.status === "failed");
    const broken              = this.recording.lanes.filter((lane) => lane.error);
    this.alertsNode.innerHTML = [
      this.missingLane ? this.missingNote() : "",
      ...failed.map((lane) => errorBlock(`${Agents.label(lane.key)}: ${lane.info.error || "the lane failed"}`, lane.info.traceback)),
      ...broken.map((lane) => errorBlock(`${Agents.label(lane.key)}: the trace could not be read.`, lane.error)),
    ].join("");
  }

  renderTimeline() {
    if (!this.recording || !this.recording.status) return;
    this.timeline.render({ lanes: this.recording.lanes, selected: this.selected, jobs: this.recording.status.jobs });
  }

  frame() {
    const lane = this.lane();
    return lane && lane.trace && this.selected.index !== null ? lane.trace.frame(this.selected.index) : null;
  }

  syncCover() {
    if (!this.coverNode || this.frame()) return;
    const running = this.recording && this.recording.running;
    FigureStates.write(this.coverFigure, FigureStates.recording(this.recording && this.recording.status ? this.recording.status : null));
    this.coverNode.querySelector("p").textContent = running ? "Recording. Every step probes each vehicle with VROOM, so a lane takes a few seconds." : "No lane of this recording finished.";
    this.coverNode.hidden = false;
  }

  syncMapCover() {
    if (!this.map) return;
    const overlay = getComputedStyle(this.drawer.root).position === "absolute";
    const cover   = overlay ? this.map.root.getBoundingClientRect().bottom - this.drawer.root.getBoundingClientRect().top : 0;
    this.map.setCover(Math.max(0, Math.round(cover)));
  }

  renderDrawer() {
    const lane  = this.lane();
    const frame = this.frame();
    const tab   = this.drawer.tab;
    for (const pane of this.drawer.body.querySelectorAll("[data-pane]")) pane.classList.toggle("hidden", pane.dataset.pane !== tab);
    for (const actions of this.drawer.actions.querySelectorAll("[data-actions]")) actions.hidden = actions.dataset.actions !== tab;
    this.drawer.tabs.setCount("jobs", frame ? frame.unassigned.length || null : null);
    if (tab === "compare") {
      this.compare.render(this.recording ? this.recording.lanes : [], this.selected.lane);
      return;
    }
    if (!frame) return;
    if (tab === "routes") this.routeTable.render(lane.trace.vehicles, frame.routes, lane.trace.scenario.shift_seconds, this.isolated);
    if (tab === "jobs") this.jobTable.render(lane.trace, frame);
  }

  renderFrame(animate) {
    const lane  = this.lane();
    const frame = this.frame();
    if (!frame) {
      this.kpiNode.innerHTML = "";
      this.map.setScene(null);
      this.syncCover();
      this.decision.empty(this.recording.running ? `<div class="decision__head">${skeleton(4)}</div>` : `<p class="decision__rule muted">No lane of this recording has finished.</p>`);
      this.renderDrawer();
      return;
    }
    this.coverNode.hidden = true;
    const trace           = lane.trace;
    const step            = frame.step;
    this.app.router.silent(Router.build(["episode", "ep", this.recording.id, lane.key, frame.index]));
    this.kpiNode.innerHTML = KpiStrip.html(trace, frame);
    this.map.setAvailable({ reference: trace.sequential });
    this.map.setScene({
      depot: trace.depot,
      vehicles: trace.vehicles,
      jobs: trace.jobs,
      routes: frame.routes,
      status: (jobId) => trace.status(frame, jobId),
      current: step ? { jobId: step.job_id, vehicleId: step.vehicle, fitted: step.fitted, track: step.fitted, animate } : null,
      reference: trace.joint.routes,
    });
    this.map.isolate(this.isolated);
    this.decision.render(trace, frame);
    this.renderDrawer();
  }

  stopPlay() {
    const wasPlaying = Boolean(this.playTimer);
    clearInterval(this.playTimer);
    this.playTimer = null;
    if (wasPlaying) HairlineFigureBase.hold(false);
    if (this.map) this.map.playing = false;
    if (wasPlaying && this.built && this.recording && this.recording.status) this.renderBar();
  }

  isolate(vehicleId) {
    this.isolated = vehicleId;
    this.map.isolate(vehicleId);
    this.routeTable.setIsolated(vehicleId);
  }

  cycleIsolation() {
    const frame = this.frame();
    const ids   = frame.routes.map((route) => route.vehicle_id);
    if (!ids.length) return;
    const index = ids.indexOf(this.isolated);
    this.isolate(index === ids.length - 1 ? null : ids[index + 1]);
  }

  highlightEntity(entity) {
    this.map.highlight(entity.kind === "job" ? { jobId: entity.id } : { vehicleId: entity.id });
  }

  barError(cause, details) {
    this.barNode.querySelector("[data-role=bar-error]").innerHTML = errorBlock(cause, details);
  }

  async cancel() {
    try {
      await this.recording.cancel();
    } catch (error) {
      this.barError("The queued lanes were not cancelled.", error.message);
    }
  }

  closePopover() {
    if (Popover.current && this.recordNode.contains(Popover.current.anchor)) Popover.close();
  }

  leave() {
    if (this.recording) this.recording.stop();
    this.stopPlay();
    this.closePopover();
  }

  showStart() {
    this.leave();
    this.token += 1;
    this.recording = null;
    this.recordNode.classList.add("hidden");
    this.startNode.classList.remove("hidden");
    document.documentElement.dataset.episode = "start";
    this.app.backdrop.setStopped(false);
    this.start.show();
  }

  fail(cause, details, error) {
    this.leave();
    this.built     = false;
    this.map       = null;
    this.recording = null;
    this.showRecording();
    this.recordNode.innerHTML = `<div class="view__pad ep__lost">${failView(cause, details, error)}<p><a class="btn" href="#/episode">Back to the episode start page</a></p></div>`;
  }

  async recordFromReport(run, seed, index, laneKey) {
    this.leave();
    this.token += 1;
    const token = this.token;
    this.showRecording();
    this.built                = false;
    this.map                  = null;
    this.recording            = null;
    this.recordNode.innerHTML = `<div class="view__pad"><p class="muted">Opening scenario ${index} of the ${esc(run)} report at seed ${seed}.</p>${skeleton(3)}</div>`;
    let recorded;
    try {
      recorded = await this.reportRecording(run, seed, index);
    } catch (error) {
      if (token === this.token) this.fail(`Scenario ${index} of the ${run} report could not be recorded.`, error.message, error);
      return;
    }
    if (token !== this.token) return;
    this.app.router.replace(`#/episode/ep/${recorded.episodeId}/${encodeURIComponent(laneKey || recorded.model)}/0`);
  }

  select(laneKey, index) {
    const lane = this.lane(laneKey);
    if (!lane || !lane.trace) return;
    this.pending = null;
    const target = lane.trace.clamp(index === null || index === undefined ? (this.selected.index === null ? 0 : this.selected.index) : index);
    if (laneKey === this.selected.lane && target === this.selected.index) return;
    const animate = laneKey === this.selected.lane && target === this.selected.index + 1;
    this.selected = { lane: laneKey, index: target };
    this.closePopover();
    this.renderBar();
    this.renderTimeline();
    this.renderFrame(animate);
  }

  step(delta) {
    this.select(this.selected.lane, this.selected.index + delta);
  }

  stepLane(delta) {
    const usable = this.recording.ready;
    const index  = usable.findIndex((lane) => lane.key === this.selected.lane);
    const next   = usable[index + delta];
    if (next) this.select(next.key, null);
  }

  selectJob(jobId) {
    const lane = this.lane();
    if (lane && lane.trace.sequential) this.select(lane.key, jobId);
    this.map.highlight({ jobId });
  }

  togglePlay() {
    if (this.playTimer) {
      this.stopPlay();
      return;
    }
    const lane = this.lane();
    if (!lane.trace.sequential) return;
    if (this.selected.index >= lane.trace.length - 1) this.select(lane.key, 0);
    this.map.playing = true;
    HairlineFigureBase.hold(true);
    this.playTimer = setInterval(() => {
      if (this.selected.index >= this.lane().trace.length - 1) this.stopPlay();
      else this.step(1);
    }, EpisodeView.PLAY_MS);
    this.renderBar();
  }

  bindKeys() {
    const bind = (key, description, handler) => keys.bind("episode", key, description, () => (this.active() ? handler() : false));
    bind("ArrowRight", "Next step", () => this.step(1));
    bind("ArrowLeft", "Previous step", () => this.step(-1));
    bind("Home", "First step", () => this.select(this.selected.lane, 0));
    bind("End", "Last step", () => this.select(this.selected.lane, this.lane().trace.length - 1));
    bind("Space", "Play or pause", () => this.togglePlay());
    bind("ArrowUp", "Previous lane", () => this.stepLane(-1));
    bind("ArrowDown", "Next lane", () => this.stepLane(1));
    bind("v", "Cycle vehicle isolation", () => this.cycleIsolation());
    bind("0", "Clear isolation", () => this.isolate(null));
    bind("Escape", "Close popovers and clear isolation", () => {
      this.closePopover();
      this.isolate(null);
    });
    bind("b", "Toggle buildings", () => this.map.control("buildings"));
    bind("g", "Toggle the reference plan", () => this.map.control("reference"));
    bind("f", "Fit the scenario", () => this.map.control("fit"));
    bind("l", "Toggle the legend", () => this.map.toggleLegend());
  }

  renderAll() {
    this.renderBar();
    this.renderAlerts();
    this.renderTimeline();
    this.renderFrame(false);
  }

  watch() {
    const token = this.token;
    this.recording.watch((changed) => {
      if (token !== this.token) return;
      if (this.settleSelection()) {
        this.renderAll();
        return;
      }
      this.renderBar();
      this.renderAlerts();
      this.renderTimeline();
      this.syncCover();
      if (changed) this.renderDrawer();
    }, (error) => {
      if (token === this.token) this.fail("The recording stopped answering.", error.message, error);
    });
  }

  async addAgents(agents) {
    try {
      await this.recording.addAgents(agents);
    } catch (error) {
      this.barError("The lane was not added.", error.message);
      return;
    }
    this.closePopover();
    this.renderBar();
    this.renderTimeline();
    this.watch();
  }

  async fillAdd(node) {
    let checkpoints;
    try {
      checkpoints = (await api.get("/api/checkpoints")).checkpoints;
    } catch (error) {
      node.innerHTML = errorBlock("The checkpoint list could not be loaded.", error.message);
      Popover.reflow();
      return;
    }
    node.innerHTML = `<header class="popover__head"><h3>Add lanes to this recording</h3></header><div data-role="picker"></div><div class="popover__foot"><button type="button" class="btn btn--primary" data-action="confirm-add">Add</button><span class="muted">Lanes already recorded are skipped.</span></div><div data-role="add-error"></div>`;
    Popover.reflow();
    const picker = new AgentPicker(node.querySelector("[data-role=picker]"), { checkpoints, preferredRun: null, storeKey: "episode.add" });
    node.querySelector("[data-action=confirm-add]").addEventListener("click", () => {
      const existing = new Set(this.recording.lanes.map((lane) => lane.key));
      const agents   = picker.agents().filter((agent) => !existing.has(Agents.key(agent)));
      if (!agents.length) {
        node.querySelector("[data-role=add-error]").innerHTML = errorBlock("Every selected agent already has a lane.");
        Popover.reflow();
        return;
      }
      this.addAgents(agents);
    });
  }

  toggleAdd(anchor) {
    const node = Popover.toggle(anchor, skeleton(3), { label: "Add an agent", className: "popover--wide" });
    if (node) this.fillAdd(node);
  }

  onBarClick(event) {
    const button = event.target.closest("button[data-action]");
    if (!button || button.disabled) return;
    const action = button.dataset.action;
    if (action === "back" && this.active()) this.step(-1);
    if (action === "forward" && this.active()) this.step(1);
    if (action === "play" && this.active()) this.togglePlay();
    if (action === "add") this.toggleAdd(button);
    if (action === "cancel") this.cancel();
  }

  build() {
    if (this.map) this.map.destroy();
    if (this.timeline) this.timeline.observer.disconnect();
    if (this.coverObserver) this.coverObserver.disconnect();
    this.recordNode.innerHTML = `
      <div class="ep__bar"></div>
      <div class="ep__alerts"></div>
      <div class="ep__timeline"></div>
      <div class="ep__main">
        <div class="ep__left">
          <div class="ep__kpis"></div>
          <div class="ep__map"></div>
        </div>
        <aside class="ep__decision" aria-label="Step"></aside>
      </div>`;
    this.barNode    = this.recordNode.querySelector(".ep__bar");
    this.alertsNode = this.recordNode.querySelector(".ep__alerts");
    this.alertsNode.addEventListener("click", (event) => {
      if (!event.target.closest("[data-action=dismiss-missing]")) return;
      this.missingLane = null;
      this.renderAlerts();
    });
    this.kpiNode   = this.recordNode.querySelector(".ep__kpis");
    const left     = this.recordNode.querySelector(".ep__left");
    this.coverNode = el(`<div class="fig-cover" hidden>${HairlineFigure.html("recording", 'aria-hidden="true"')}<p class="figure-empty__text"></p></div>`);
    this.recordNode.querySelector(".ep__map").appendChild(this.coverNode);
    this.coverFigure = this.coverNode.querySelector("hairline-figure");

    this.timeline = new Timeline(this.recordNode.querySelector(".ep__timeline"), { onSelect: (laneKey, index) => this.select(laneKey, index) });
    this.map      = new MapView(this.recordNode.querySelector(".ep__map"), {
      onSelect: (entity) => this.highlightEntity(entity),
      onIsolate: (vehicleId) => this.isolate(this.isolated === vehicleId ? null : vehicleId),
    });
    this.decision = new DecisionPanel(this.recordNode.querySelector(".ep__decision"), {
      onHighlight: (target) => this.map.highlight(target),
      onIsolate: (vehicleId) => this.isolate(this.isolated === vehicleId ? null : vehicleId),
    });
    this.drawer = new Drawer(left, {
      storeKey: "episode.drawer",
      startCollapsed: true,
      tabs: [{ value: "routes", label: "Routes" }, { value: "jobs", label: "Jobs" }, { value: "compare", label: "Compare" }],
      onTab: () => this.renderDrawer(),
    });
    this.coverObserver = new ResizeObserver(() => this.syncMapCover());
    this.coverObserver.observe(this.drawer.root);
    this.coverObserver.observe(this.recordNode.querySelector(".ep__map"));
    this.drawer.body.innerHTML    = `<div data-pane="routes"></div><div data-pane="jobs"></div><div data-pane="compare"></div>`;
    this.drawer.actions.innerHTML = `<span class="drawer__paneactions" data-actions="routes"></span><span class="drawer__paneactions" data-actions="compare"></span>`;
    const actions                 = (pane) => this.drawer.actions.querySelector(`[data-actions=${pane}]`);
    this.routeTable               = new RouteTable(this.drawer.body.querySelector("[data-pane=routes]"), {
      storeKey: "episode.routes",
      menuHost: actions("routes"),
      onIsolate: (vehicleId) => this.isolate(this.isolated === vehicleId ? null : vehicleId),
      onHover: (vehicleId) => this.map.highlight(vehicleId === null ? null : { vehicleId }),
    });
    this.jobTable = new JobTable(this.drawer.body.querySelector("[data-pane=jobs]"), {
      onSelect: (jobId) => this.selectJob(jobId),
      onHover: (jobId) => this.map.highlight(jobId === null ? null : { jobId }),
    });
    actions("compare").insertAdjacentHTML("beforeend", `<span class="drawer__info">${Popover.infoButton("Compare", Compare.info())}</span>`);
    this.compare = new Compare(this.drawer.body.querySelector("[data-pane=compare]"), { storeKey: "episode.compare", menuHost: actions("compare"), onSelect: (laneKey) => this.select(laneKey, null) });

    this.barNode.addEventListener("click", (event) => this.onBarClick(event));
    this.built = true;
  }

  async open(episodeId, laneKey, indexText) {
    const index = indexText === undefined || !/^\d+$/.test(indexText) ? null : Number(indexText);
    if (this.built && this.recording && this.recording.id === episodeId) {
      this.missingLane = laneKey && !this.lane(laneKey) ? laneKey : null;
      this.renderAlerts();
      const lane = this.lane(laneKey) || this.lane();
      if (lane && lane.trace) this.select(lane.key, index === null ? 0 : index);
      if (this.recording.running) this.watch();
      return;
    }

    this.leave();
    this.token += 1;
    const token      = this.token;
    this.recording   = new Recording(episodeId);
    this.selected    = { lane: null, index: null };
    this.pending     = { lane: laneKey || null, index };
    this.missingLane = null;
    this.isolated    = null;
    this.showRecording();
    this.build();

    try {
      await this.recording.refresh();
    } catch (error) {
      if (token === this.token) this.fail(`Recording ${episodeId} could not be opened.`, error.message, error);
      return;
    }
    if (token !== this.token) return;
    this.settleSelection();
    this.renderAll();
    if (this.recording.running) this.watch();
  }

  enter(parts) {
    const [kind] = parts;
    if (kind === "ep" && parts[1]) return this.open(parts[1], parts[2], parts[3]);
    if (kind === "report" && parts.length >= 4) return this.recordFromReport(parts[1], Number(parts[2]), Number(parts[3]), parts[4]);
    return this.showStart();
  }
}
