import { api } from "../api.js";

export class StreamSubscription {
  constructor(hub, jobId, unit, handler) {
    this.hub     = hub;
    this.jobId   = jobId;
    this.unit    = unit;
    this.handler = handler;
    this.closed  = false;
  }

  get key() {
    return StreamHub.keyOf(this.jobId, this.unit);
  }

  close() {
    this.hub.unsubscribe(this);
  }
}

export class StreamKey {
  constructor(jobId, unit) {
    this.jobId  = jobId;
    this.unit   = unit;
    this.lastId = -1;
    this.subs   = new Set();
  }

  get viewers() {
    return [...this.subs].filter((sub) => !sub.closed);
  }

  deliver(data) {
    this.viewers.forEach((sub) => sub.handler(data));
  }
}

export class StreamHub {
  static RETRY_MS = 3000;

  constructor() {
    this.channel = StreamHub.channelId();
    this.source  = null;
    this.open    = false;
    this.boot    = null;
    this.keys    = new Map();
    this.retry   = null;
  }

  get connected() {
    return this.open;
  }

  static instance() {
    if (!StreamHub.page) StreamHub.page = new StreamHub();
    return StreamHub.page;
  }

  static keyOf(jobId, unit) {
    return unit == null ? jobId : `${jobId}/${unit}`;
  }

  static channelId() {
    const bytes = crypto.getRandomValues(new Uint8Array(12));
    return Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
  }

  static parseFrame(raw) {
    try {
      return JSON.parse(raw);
    } catch (error) {
      if (error instanceof SyntaxError) return null;
      throw error;
    }
  }

  _announced(key, res) {
    if (res.ok || res.stale || this.keys.get(StreamHub.keyOf(key.jobId, key.unit)) !== key) return;
    key.deliver({ type: "unavailable", error: res.error || "subscription refused" });
  }

  _announce(key) {
    api.post(`/api/stream/${this.channel}/subscribe`, { job_id: key.jobId, unit: key.unit, after: key.lastId }).then(
      (res) => this._announced(key, res),
      (error) => this._announced(key, { ok: false, error: error.message, stale: error.status === 404 && /channel/.test(error.message) }),
    );
  }

  _onHello(data) {
    const restarted = this.boot !== null && this.boot !== data.boot;
    this.boot       = data.boot;
    this.open       = true;

    this.keys.forEach((key) => {
      if (restarted) key.lastId = -1;
      this._announce(key);
    });
  }

  _broadcast(data) {
    this.keys.forEach((key) => key.deliver(data));
  }

  _onMessage(ev) {
    const data = StreamHub.parseFrame(ev.data);
    if (!data) return;

    if (data.type === "hello") {
      this._onHello(data);
      return;
    }
    if (data.type === "truncated") {
      this._broadcast(data);
      return;
    }

    const key = this.keys.get(data.key);
    if (!key) return;
    if (data.id != null) key.lastId = data.id;
    key.deliver(data);
  }

  _dropSource() {
    if (!this.source) return;
    this.source.close();
    this.source = null;
  }

  _disconnect() {
    clearTimeout(this.retry);
    this.retry = null;
    this.open  = false;
    this._dropSource();
  }

  unsubscribe(sub) {
    if (sub.closed) return;
    sub.closed = true;

    const key = this.keys.get(sub.key);
    if (!key || !key.subs.has(sub)) return;
    key.subs.delete(sub);
    if (key.subs.size) return;

    this.keys.delete(sub.key);
    if (this.open) api.post(`/api/stream/${this.channel}/unsubscribe`, { job_id: key.jobId, unit: key.unit }).catch((error) => { this.lastUnsubscribeError = error; });
    if (!this.keys.size) this._disconnect();
  }

  _connect() {
    clearTimeout(this.retry);
    this.retry            = null;
    this.source           = new EventSource(`/api/stream?channel=${this.channel}`);
    this.source.onmessage = (ev) => this._onMessage(ev);
    this.source.onerror   = () => this._onError();
  }

  _onError() {
    const closed = this.source !== null && this.source.readyState === EventSource.CLOSED;

    if (this.open) {
      this.open = false;
      this._broadcast({ type: "link", state: "lost" });
    }
    if (!closed) return;

    this._dropSource();
    if (this.keys.size && !this.retry) {
      this.retry = setTimeout(() => {
        this.retry = null;
        if (this.keys.size && !this.source) this._connect();
      }, StreamHub.RETRY_MS);
    }
  }

  subscribe(jobId, unit, handler) {
    const sub   = new StreamSubscription(this, jobId, unit, handler);
    const fresh = !this.keys.has(sub.key);
    if (fresh) this.keys.set(sub.key, new StreamKey(jobId, unit));

    const key = this.keys.get(sub.key);
    key.subs.add(sub);

    if (!this.source) this._connect();
    else if (this.open && fresh) this._announce(key);
    return sub;
  }
}
