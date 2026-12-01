import { api } from "../api.js";
import { Agents } from "./encoding.js";
import { TraceModel } from "./trace_model.js";

export class Recording {
  static ACTIVE = ["queued", "running"];

  static POLL_MS = 600;

  constructor(episodeId) {
    this.id      = episodeId;
    this.status  = null;
    this.lanes   = [];
    this.timer   = null;
    this.stopped = false;
  }

  get running() {
    return this.lanes.some((lane) => Recording.ACTIVE.includes(lane.info.status));
  }

  get ready() {
    return this.lanes.filter((lane) => lane.trace);
  }

  lane(key) {
    return this.lanes.find((lane) => lane.key === key) || null;
  }

  apply(status) {
    this.status = status;
    this.lanes  = Agents.sort(Object.keys(status.lanes)).map((key) => {
      const info     = status.lanes[key];
      const existing = this.lane(key);
      const keep     = existing && info.status === "finished" && existing.info.status === "finished" ? existing : null;
      return { key, info, trace: keep ? keep.trace : null, error: keep ? keep.error : null };
    });
  }

  async loadTraces() {
    const missing = this.lanes.filter((lane) => lane.info.status === "finished" && !lane.trace && !lane.error);
    await Promise.all(missing.map(async (lane) => {
      try {
        lane.trace = new TraceModel(lane.key, await api.get(`/api/traces/episode/${encodeURIComponent(this.id)}/${encodeURIComponent(lane.key)}`));
      } catch (error) {
        lane.error = error.message;
      }
    }));
    return missing.length > 0;
  }

  async refresh() {
    this.apply(await api.get(`/api/episodes/${encodeURIComponent(this.id)}`));
    return this.loadTraces();
  }

  stop() {
    this.stopped = true;
    clearTimeout(this.timer);
    this.timer = null;
  }

  watch(onChange, onError) {
    this.stop();
    this.stopped = false;
    const tick   = async () => {
      this.timer = null;
      let changed;
      try {
        changed = await this.refresh();
      } catch (error) {
        if (!this.stopped) onError(error);
        return;
      }
      if (this.stopped) return;
      onChange(changed);
      if (this.running) this.timer = setTimeout(tick, Recording.POLL_MS);
    };
    this.timer = setTimeout(tick, Recording.POLL_MS);
  }

  async addAgents(agents) {
    await api.post(`/api/episodes/${encodeURIComponent(this.id)}/agents`, { agents });
    this.apply(await api.get(`/api/episodes/${encodeURIComponent(this.id)}`));
  }

  async cancel() {
    await api.post(`/api/episodes/${encodeURIComponent(this.id)}/cancel`, {});
  }

  static async create(source, agents) {
    return api.post("/api/episodes", { source, agents });
  }
}
