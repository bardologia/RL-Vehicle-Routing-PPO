import { el, esc, Store } from "../format.js";
import { Agents } from "./encoding.js";

export class AgentPicker {
  static HINTS = {
    model: "The policy of a run's checkpoint, greedy or sampled. Each step probes every vehicle with VROOM, so a lane takes a few seconds.",
    random: "A uniformly random vehicle per job, seeded by the episode seed.",
    nearest: "The vehicle whose start or already assigned pickup is closest to the job.",
    greedy_insertion: "Probes every vehicle with VROOM and takes the smallest added travel time; the baseline of the evaluation report.",
    vroom_joint: "One VROOM solve over all jobs and vehicles: the reference plan, about 0.1 s.",
  };

  static DEFAULT = { model: true, run: null, sampled: false, random: true, nearest: true, greedy_insertion: true, vroom_joint: true };

  constructor(container, { checkpoints, preferredRun, storeKey }) {
    this.container   = container;
    this.storeKey    = storeKey;
    this.checkpoints = checkpoints;
    const loadable   = checkpoints.filter((entry) => entry.loadable);
    const saved      = { ...AgentPicker.DEFAULT, ...Store.read(storeKey, {}) };
    if (preferredRun && loadable.some((entry) => entry.run === preferredRun)) saved.run = preferredRun;
    if (!loadable.some((entry) => entry.run === saved.run)) saved.run = loadable.length ? loadable[0].run : null;
    if (!saved.run) saved.model = false;
    this.state = saved;
    container.addEventListener("click", (event) => this.onClick(event));
    container.addEventListener("change", (event) => this.onChange(event));
    this.render();
  }

  get noModel() {
    return !this.checkpoints.some((entry) => entry.loadable);
  }

  chip(name) {
    const disabled = name === "model" && this.noModel;
    return `<button type="button" class="chip chip--lane lanekey--${name}" data-agent="${name}" aria-pressed="${Boolean(this.state[name])}"${disabled ? " disabled" : ""} data-hint-title="${esc(Agents.LABELS[name])}" data-hint="${esc(AgentPicker.HINTS[name])}"><i></i>${esc(Agents.LABELS[name])}</button>`;
  }

  modelControls() {
    const state   = this.state;
    const options = this.checkpoints.map((entry) => `<option value="${esc(entry.run)}"${entry.loadable ? "" : " disabled"}${entry.run === state.run ? " selected" : ""}>${esc(entry.run)}${entry.loadable ? "" : " (does not load)"}</option>`).join("");
    const mode    = (value, label) => `<button type="button" role="radio" data-mode="${value}" aria-checked="${(value === "sampled") === Boolean(state.sampled)}">${label}</button>`;
    return `
      <span class="picker__model"${state.model ? "" : " hidden"}>
        <select class="select" data-role="run" aria-label="Checkpoint">${options}</select>
        <span class="segmented" role="radiogroup" aria-label="Vehicle choice">${mode("greedy", "greedy")}${mode("sampled", "sampled")}</span>
      </span>`;
  }

  persist() {
    Store.write(this.storeKey, this.state);
    this.container.dispatchEvent(new Event("picker-change", { bubbles: true }));
  }

  onClick(event) {
    const chip = event.target.closest("button[data-agent]");
    if (chip && !chip.disabled) {
      const name = chip.dataset.agent;
      this.state[name] = !this.state[name];
      chip.setAttribute("aria-pressed", String(this.state[name]));
      if (name === "model") this.container.querySelector(".picker__model").hidden = !this.state.model;
      this.persist();
      return;
    }
    const mode = event.target.closest("button[data-mode]");
    if (mode) {
      this.state.sampled = mode.dataset.mode === "sampled";
      for (const button of this.container.querySelectorAll("button[data-mode]")) button.setAttribute("aria-checked", String(button === mode));
      this.persist();
    }
  }

  onChange(event) {
    if (event.target.dataset.role !== "run") return;
    this.state.run = event.target.value || null;
    this.persist();
  }

  agents() {
    const out = [];
    for (const name of Agents.NAMES) {
      if (!this.state[name]) continue;
      if (name === "model") {
        if (this.state.run) out.push({ agent: "model", run_name: this.state.run, greedy: !this.state.sampled });
      } else {
        out.push({ agent: name });
      }
    }
    return out;
  }

  render() {
    this.container.innerHTML = "";
    this.container.appendChild(el(`
      <div class="picker">
        <span class="chips" role="group" aria-label="Agents">${Agents.NAMES.map((name) => this.chip(name)).join("")}</span>
        ${this.noModel ? `<span class="picker__none">No loadable checkpoint. <a href="#/launch/train">Launch training</a></span>` : this.modelControls()}
      </div>`));
  }
}
