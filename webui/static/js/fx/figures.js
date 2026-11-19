"use strict";

class FxCheck {
  static object(name, path, value, keys) {
    if (value === null || typeof value !== "object" || Array.isArray(value)) throw new Error(`${name}: ${path} must be an object with ${keys.join(", ")}, got ${value}`);
    const prefix = path === "state" ? "" : `${path}.`;
    for (const key of Object.keys(value)) if (!keys.includes(key)) throw new Error(`${name}: ${prefix}${key} is not a known key (expected ${keys.join(", ")})`);
    for (const key of keys) if (!(key in value)) throw new Error(`${name}: ${prefix}${key} is missing`);
    return value;
  }

  static number(name, key, value, lo = -Infinity, hi = Infinity) {
    if (typeof value !== "number" || !Number.isFinite(value)) throw new Error(`${name}: ${key} must be a finite number, got ${value}`);
    if (value < lo || value > hi) throw new Error(`${name}: ${key} must be in [${lo}, ${hi}], got ${value}`);
    return value;
  }

  static positive(name, key, value) {
    FxCheck.number(name, key, value);
    if (value <= 0) throw new Error(`${name}: ${key} must be above 0, got ${value}`);
    return value;
  }

  static integer(name, key, value, lo, hi) {
    FxCheck.number(name, key, value, lo, hi);
    if (!Number.isInteger(value)) throw new Error(`${name}: ${key} must be an integer, got ${value}`);
    return value;
  }

  static boolean(name, key, value) {
    if (typeof value !== "boolean") throw new Error(`${name}: ${key} must be a boolean, got ${value}`);
    return value;
  }

  static list(name, key, value, length) {
    const listed = Array.isArray(value) || (ArrayBuffer.isView(value) && !(value instanceof DataView));
    if (!listed) throw new Error(`${name}: ${key} must be an array of length ${length}, got ${value}`);
    if (value.length !== length) throw new Error(`${name}: ${key} must have length ${length}, got ${value.length}`);
    return value;
  }

  static shares(name, key, value, length) {
    FxCheck.list(name, key, value, length);
    let sum = 0;
    for (let i = 0; i < value.length; i++) sum += FxCheck.number(name, `${key}[${i}]`, value[i], 0, 1);
    if (sum !== 0 && Math.abs(sum - 1) > 1e-6) throw new Error(`${name}: ${key} must sum to 1 within 1e-6 or be all zeros, got a sum of ${sum}`);
    return Array.from(value);
  }
}

class FxLight {
  constructor() {
    this.el = null;
    this.lo = false;
  }

  set(el) {
    if (el === this.el) return;
    if (this.el) {
      this.el.classList.remove("hi");
      if (this.lo) this.el.classList.add("lo");
    }
    this.el = el;
    this.lo = false;
    if (!el) return;
    this.lo = el.classList.contains("lo");
    el.classList.remove("lo");
    el.classList.add("hi");
  }
}

class FxPrism {
  static EMPTY = { sil: "", crease: "" };

  constructor(P, front, ring, inner) {
    const o              = P(0, 0, 0);
    const ex             = P(1, 0, 0);
    const ey             = P(0, 1, 0);
    const ez             = P(0, 0, 1);
    this.ax              = ex[0] - o[0];
    this.ay              = ex[1] - o[1];
    this.bx              = ey[0] - o[0];
    this.by              = ey[1] - o[1];
    this.cy              = ez[1] - o[1];
    const [lower, upper] = FxPrism.chains(ring.map((q) => P(q.u, q.v, 0)));
    this.lower           = lower;
    this.upper           = upper;
    this.crease          = inner ? HL.run(inner, front).map((q) => P(q.u, q.v, 0)) : [];
  }

  static chains(flat) {
    const n   = flat.length;
    let left  = 0;
    let right = 0;
    for (let i = 1; i < n; i++) {
      const [x, y] = flat[i];
      if (x < flat[left][0] - 1e-6 || (Math.abs(x - flat[left][0]) <= 1e-6 && y > flat[left][1])) left = i;
      if (x > flat[right][0] + 1e-6 || (Math.abs(x - flat[right][0]) <= 1e-6 && y > flat[right][1])) right = i;
    }
    const a = FxPrism.walk(flat, left, right);
    const b = FxPrism.walk(flat, right, left);
    return FxPrism.meanY(a) >= FxPrism.meanY(b) ? [a, b] : [b.reverse(), a.reverse()];
  }

  static walk(flat, from, to) {
    const out = [];
    for (let i = from; ; i = (i + 1) % flat.length) {
      out.push(flat[i]);
      if (i === to) return out;
    }
  }

  static meanY(points) {
    return points.reduce((sum, p) => sum + p[1], 0) / points.length;
  }

  static r(v) {
    return Math.round(v * 100) / 100;
  }

  static closed(lower, ox, lo, upper, hi) {
    let d = "M";
    for (const p of lower) d += `${FxPrism.r(p[0] + ox)} ${FxPrism.r(p[1] + lo)}L`;
    for (const p of upper) d += `${FxPrism.r(p[0] + ox)} ${FxPrism.r(p[1] + hi)}L`;
    return d.slice(0, -1) + "Z";
  }

  static line(points, ox, oy) {
    if (points.length < 2) return "";
    let d = "M";
    for (const p of points) d += `${FxPrism.r(p[0] + ox)} ${FxPrism.r(p[1] + oy)}L`;
    return d.slice(0, -1);
  }

  path(x, y, z0, z1) {
    const ox = x * this.ax + y * this.bx;
    const oy = x * this.ay + y * this.by;
    const lo = oy + z0 * this.cy;
    const hi = oy + z1 * this.cy;
    return { sil: FxPrism.closed(this.lower, ox, lo, this.upper, hi), crease: FxPrism.line(this.crease, ox, hi) };
  }

  put(solid, x, y, z0, z1) {
    HL.put(solid, this.path(x, y, z0, z1));
  }
}

class FxRim {
  static STEPS = 16;

  constructor(P, r, plane) {
    const o     = P(0, 0, 0);
    this.points = Array.from({ length: FxRim.STEPS }, (_, k) => {
      const a = (k / FxRim.STEPS) * Math.PI * 2;
      const q = plane === "x" ? P(0, r * Math.cos(a), r * Math.sin(a)) : P(r * Math.cos(a), 0, r * Math.sin(a));
      return [q[0] - o[0], q[1] - o[1]];
    });
    this.P      = P;
  }

  path(x, y, z) {
    const [ox, oy] = this.P(x, y, z);
    let d          = "M";
    for (const p of this.points) d += `${FxPrism.r(p[0] + ox)} ${FxPrism.r(p[1] + oy)}L`;
    return d.slice(0, -1) + "Z";
  }
}

class FxShift {
  constructor(P) {
    const o = P(0, 0, 0);
    const x = P(1, 0, 0);
    const y = P(0, 1, 0);
    const z = P(0, 0, 1);
    this.ax = x[0] - o[0];
    this.ay = x[1] - o[1];
    this.bx = y[0] - o[0];
    this.by = y[1] - o[1];
    this.cy = z[1] - o[1];
  }

  of(x, y, z) {
    return `translate(${FxPrism.r(x * this.ax + y * this.bx)} ${FxPrism.r(x * this.ay + y * this.by + z * this.cy)})`;
  }
}

class FxDepth {
  constructor(parent) {
    this.layer = HL.mk("g", {}, parent);
    this.items = [];
    this.order = [];
    this.dirty = true;
  }

  add(depth) {
    const item = { group: HL.mk("g", {}, this.layer), depth };
    this.items.push(item);
    this.dirty = true;
    return item;
  }

  move(item, depth) {
    if (item.depth === depth) return;
    item.depth = depth;
    this.dirty = true;
  }

  remove(item) {
    item.group.remove();
    this.items = this.items.filter((other) => other !== item);
    this.order = this.order.filter((other) => other !== item);
    this.dirty = true;
  }

  sort() {
    if (!this.dirty) return;
    this.dirty   = false;
    const sorted = this.items.slice().sort((a, b) => a.depth - b.depth);
    let same     = sorted.length === this.order.length;
    for (let i = 0; same && i < sorted.length; i++) same = sorted[i] === this.order[i];
    if (same) return;
    for (const item of sorted) this.layer.appendChild(item.group);
    this.order = sorted;
  }
}

class FxPolyline {
  constructor(points) {
    this.points  = points;
    this.lengths = [0];
    for (let k = 1; k < points.length; k++) this.lengths.push(this.lengths[k - 1] + Math.hypot(points[k][0] - points[k - 1][0], points[k][1] - points[k - 1][1]));
    this.total   = this.lengths[this.lengths.length - 1];
  }

  at(t) {
    const target = HL.clamp(t, 0, 1) * this.total;
    for (let k = 1; k < this.points.length; k++) {
      if (target > this.lengths[k] && k < this.points.length - 1) continue;
      const span = this.lengths[k] - this.lengths[k - 1];
      const s    = span > 0 ? HL.clamp((target - this.lengths[k - 1]) / span, 0, 1) : 1;
      return [HL.lerp(this.points[k - 1][0], this.points[k][0], s), HL.lerp(this.points[k - 1][1], this.points[k][1], s)];
    }
    return this.points[0].slice();
  }
}

class FxLap {
  static arc(arcs, total, lap, hold, t) {
    const n     = arcs.length;
    const moves = lap - n * hold;
    let left    = t;
    let s       = 0;
    for (let k = 0; k <= n; k++) {
      const target = k < n ? arcs[k] : total;
      const travel = ((target - s) / total) * moves;
      if (left < travel) return { s: s + (left / travel) * (target - s), at: -1 };
      left        -= travel;
      s            = target;
      if (k === n) break;
      if (left < hold) return { s, at: k };
      left        -= hold;
    }
    return { s: total, at: -1 };
  }

  static heading(line, s) {
    const lengths = line.lengths;
    let k         = 1;
    while (k < lengths.length - 1 && s > lengths[k]) k++;
    const [ax, ay] = line.points[k - 1];
    const [bx, by] = line.points[k];
    return Math.abs(bx - ax) > Math.abs(by - ay) ? (bx > ax ? "x+" : "x-") : by > ay ? "y+" : "y-";
  }
}

class FxRank {
  static smooth(s) {
    const t = HL.clamp(s, 0, 1);
    return t * t * (3 - 2 * t);
  }
}

class FxParts {
  static led(parent, P, x, y, z, cls) {
    const el = HL.mk("circle", { r: 1.2, class: cls || "dot off" }, parent);
    HL.place(el, P(x, y, z));
    return el;
  }

  static box(P, front, parent, x0, y0, x1, y1, z0, z1, r, b) {
    const solid = HL.solid(parent);
    HL.put(solid, HL.prism(P, front, ...HL.rings(x0, y0, x1, y1, r === undefined ? 0.8 : r, b === undefined ? 0.5 : b), z0, z1));
    return solid;
  }

  static shape(P, front, x0, y0, x1, y1, r, b) {
    return new FxPrism(P, front, ...HL.rings(x0, y0, x1, y1, r, b));
  }

  static depot(P, front, parent, x0, y0, x1, y1, h) {
    const body = FxParts.box(P, front, parent, x0, y0, x1, y1, 0, h, 1.4, 0.9);
    FxParts.box(P, front, parent, x0 + 2, y0 + 2, x1 - 2, y1 - 2, h, h + 1.6, 1, 0.6);
    return body;
  }

  static flat(P, points, z) {
    return HL.poly(points.map(([x, y]) => P(x, y, z)));
  }

  static line(P, points, z) {
    return HL.open(points.map(([x, y]) => P(x, y, z)));
  }

  static set(el, cls) {
    if (el.getAttribute("class") !== cls) el.setAttribute("class", cls);
  }

  static show(el, on) {
    const value = on ? "inline" : "none";
    if (el.getAttribute("display") !== value) el.setAttribute("display", value);
  }
}

class FxVan {
  static BODY  = [-3.2, 1.2, 1.5, 3.2];
  static CAB   = [1.5, 3.2, 1.4, 2.5];
  static RIDE  = 0.8;
  static CAB_Z = 0.7;
  static AXLES = [-2.2, 2.3];
  static RIM   = 0.7;

  constructor(P, front, scale) {
    this.P     = P;
    this.front = front;
    this.k     = scale;
    this.shift = new FxShift(P);
    this.kinds = new Map();
  }

  _kind(heading) {
    if (this.kinds.has(heading)) return this.kinds.get(heading);
    const along = heading[0];
    const sign  = heading[1] === "+" ? 1 : -1;
    const k     = this.k;
    const span  = (a0, a1) => (sign > 0 ? [a0 * k, a1 * k] : [-a1 * k, -a0 * k]);
    const shape = ([a0, a1, half]) => {
      const [lo, hi] = span(a0, a1);
      const box      = along === "x" ? [lo, -half * k, hi, half * k] : [-half * k, lo, half * k, hi];
      return FxParts.shape(this.P, this.front, box[0], box[1], box[2], box[3], 0.6 * k, 0.4 * k);
    };
    const r     = FxVan.RIM * k;
    const rim   = new FxRim(this.P, r, along === "x" ? "y" : "x");
    const side  = FxVan.BODY[2] * k;
    const kind  = { sign, body: shape(FxVan.BODY), cab: shape(FxVan.CAB), wheels: FxVan.AXLES.map((a) => (along === "x" ? rim.path(sign * a * k, side, r) : rim.path(side, sign * a * k, r))).join("") };
    this.kinds.set(heading, kind);
    return kind;
  }

  make(parent) {
    const g = HL.mk("g", {}, parent);
    return { g, body: HL.solid(g), cab: HL.solid(g), wheels: HL.mk("path", {}, g), heading: "", grow: -1, at: "", dashed: false };
  }

  pose(van, heading, x, y, z, grow) {
    const size = grow === undefined ? 1 : grow;
    if (heading !== van.heading || size !== van.grow) {
      van.heading = heading;
      van.grow    = size;
      this._shape(van, heading, size);
    }
    const at = this.shift.of(x, y, z);
    if (at === van.at) return;
    van.at = at;
    van.g.setAttribute("transform", at);
  }

  _shape(van, heading, size) {
    if (!heading || size < 0.05) {
      HL.put(van.body, FxPrism.EMPTY);
      HL.put(van.cab, FxPrism.EMPTY);
      van.wheels.setAttribute("d", "");
      return;
    }
    const kind = this._kind(heading);
    const k    = this.k;
    const ride = FxVan.RIDE * k;
    kind.body.put(van.body, 0, 0, ride, ride + FxVan.BODY[3] * k * size);
    kind.cab.put(van.cab, 0, 0, FxVan.CAB_Z * k, FxVan.CAB_Z * k + FxVan.CAB[3] * k * size);
    van.wheels.setAttribute("d", size < 0.6 ? "" : kind.wheels);
    if (kind.sign > 0) van.g.insertBefore(van.body.g, van.cab.g);
    else van.g.insertBefore(van.cab.g, van.body.g);
  }

  dash(van, on) {
    if (on === van.dashed) return;
    van.dashed = on;
    van.body.sil.classList.toggle("dash", on);
    van.cab.sil.classList.toggle("dash", on);
    van.wheels.classList.toggle("dash", on);
  }
}

class FxDoor {
  constructor(P, front, parent, axis, at, centre, half, z0, height) {
    this.P     = P;
    this.axis  = axis;
    this.at    = at;
    this.c     = centre;
    this.half  = half;
    this.z0    = z0;
    this.h     = height;
    const ring = axis === "x" ? HL.rrect(at + 0.1, centre - half, at + 0.9, centre + half, 0.3) : HL.rrect(centre - half, at + 0.1, centre + half, at + 0.9, 0.3);
    this.shape = new FxPrism(P, front, ring, null);
    this.frame = HL.mk("path", { class: "nf", d: HL.open([this._pt(-half - 0.7, z0), this._pt(-half - 0.7, z0 + height + 1.2), this._pt(half + 0.7, z0 + height + 1.2), this._pt(half + 0.7, z0)]) }, parent);
    this.panel = HL.solid(parent);
    this.drawn = NaN;
  }

  _pt(s, z) {
    return this.axis === "x" ? this.P(this.at + 0.9, this.c + s, z) : this.P(this.c + s, this.at + 0.9, z);
  }

  draw(open) {
    if (Math.abs(open - this.drawn) < 0.002) return;
    this.drawn  = open;
    const top   = this.z0 + this.h;
    const z0    = this.z0 + HL.clamp(open, 0, 1) * this.h;
    if (top - z0 < 0.25) return HL.put(this.panel, FxPrism.EMPTY);
    const shape = this.shape.path(0, 0, z0, top);
    let slats   = "";
    for (let z = top - 1.4; z > z0 + 0.4; z -= 1.4) slats += HL.seg(this._pt(-this.half + 0.5, z), this._pt(this.half - 0.5, z));
    HL.put(this.panel, { sil: shape.sil, crease: slats });
  }
}

class FxPlansFigure extends HairlineFigureBase {
  static NAME    = "plans";
  static RANGE   = [1.5, 3, 5];
  static SCALE   = 4.4;
  static SPREAD  = 22;
  static PAD     = 16;
  static RING    = 10;
  static DEPOT   = [4, 3.6, 6.5];
  static OUTSET  = 2.6;
  static SLOTS   = [0.07, 0.18, 0.32, 0.43, 0.57, 0.68];
  static POST_H  = 4;
  static GAP     = 0.08;
  static DROP    = 3;
  static VAN     = 1.5;
  static LAP_S   = 7.5;
  static HOLD_S  = 0.45;
  static REST    = 0.5;
  static DEFAULT = { mine: 1200000, others: 1150000, alarm: false };

  constructor({ stage, svg }, value) {
    super(svg, value, FxPlansFigure.SCALE);
    this.light  = new FxLight();
    this.clock  = 0;
    this._camera(this._extent(), 160);
    this.vanKit = new FxVan(this.P, this.front, FxPlansFigure.VAN);
    this.post   = FxParts.shape(this.P, this.front, -0.8, -0.8, 0.8, 0.8, 0.5, 0.3);
    this.depth  = new FxDepth(this.g);
    this.sides  = [-1, 1].map((sign, k) => this._buildSide(sign, k));
    this.g.appendChild(this.depth.layer);
    this._apply(FxPlansFigure.DEFAULT);
    this._start(stage, svg);
    this._retarget(performance.now());
  }

  _extent() {
    const d = FxPlansFigure.SPREAD;
    const r = FxPlansFigure.PAD;
    const h = FxPlansFigure.DEPOT[2] + 1.6;
    return [[-d - r, -r, -3], [-d - r, r, -3], [-d + r, r, -3], [-d + r, -r, -3], [d - r, -r, -3], [d + r, -r, -3], [d + r, r, -3], [d - r, r, -3], [-d, 0, h], [d, 0, h], [-d - r, -r, 4]];
  }

  _corners(cx, cy, sign) {
    const r       = FxPlansFigure.RING;
    const corners = [[cx - r, cy - r], [cx + r, cy - r], [cx + r, cy + r], [cx - r, cy + r]];
    const ring    = sign < 0 ? corners : corners.slice(1).concat(corners.slice(0, 1));
    return ring.concat([ring[0]]);
  }

  _buildSide(sign, k) {
    const cx              = sign * FxPlansFigure.SPREAD;
    const cy              = 0;
    const pad             = FxPlansFigure.PAD;
    const [dx, dy, dh]    = FxPlansFigure.DEPOT;
    const ground          = HL.mk("g", {}, this.g);
    FxParts.box(this.P, this.front, ground, cx - pad, cy - pad, cx + pad, cy + pad, -3, 0, 4, 1.6);
    const points          = this._corners(cx, cy, sign);
    const spur            = sign < 0 ? [[cx - dx, cy], [cx - FxPlansFigure.RING, cy]] : [[cx, cy - dy], [cx, cy - FxPlansFigure.RING]];
    const road            = HL.mk("path", { class: "nf", d: FxParts.flat(this.P, points.slice(0, 4), 0) + FxParts.line(this.P, spur, 0) }, ground);
    const line            = new FxPolyline(points);
    const depotItem       = this.depth.add(cx + cy);
    FxParts.depot(this.P, this.front, depotItem.group, cx - dx, cy - dy, cx + dx, cy + dy, dh);
    const posts           = FxPlansFigure.SLOTS.map((share) => {
      const [px, py]  = line.at(share);
      const [ax, ay]  = line.at(Math.max(0, share - 0.01));
      const [bx, by]  = line.at(Math.min(1, share + 0.01));
      const len       = Math.hypot(bx - ax, by - ay) || 1;
      const x         = px + (FxPlansFigure.OUTSET * (by - ay)) / len;
      const y         = py - (FxPlansFigure.OUTSET * (bx - ax)) / len;
      const item      = this.depth.add(x + y);
      const solid     = HL.solid(item.group);
      this.post.put(solid, x, y, 0, FxPlansFigure.POST_H);
      const led       = HL.mk("circle", { r: 1.2, class: "dot m", display: "none" }, item.group);
      HL.place(led, this.P(x, y, FxPlansFigure.POST_H));
      return { share, x, y, solid, led, served: null, lit: "" };
    });
    const vanItem         = this.depth.add(cx + cy);
    const van             = this.vanKit.make(vanItem.group);
    return { k, sign, cx, cy, road, line, spur, posts, van, vanItem, count: -1, arcs: [], lap: FxPlansFigure.LAP_S, lift: HL.tween(0), phase: k * 0.37, at: this.P(cx, cy, 0) };
  }

  setState(state) {
    const name = FxPlansFigure.NAME;
    FxCheck.object(name, "state", state, ["mine", "others", "alarm"]);
    const next = { mine: FxCheck.number(name, "mine", state.mine), others: FxCheck.number(name, "others", state.others), alarm: FxCheck.boolean(name, "alarm", state.alarm) };
    const now  = performance.now();
    this._apply(next);
    this._retarget(now);
    this._tick(0, now);
  }

  _apply(state) {
    const big    = Math.max(Math.abs(state.mine), Math.abs(state.others), 1e-9);
    const slots  = FxPlansFigure.SLOTS.length;
    const served = (v) => Math.min(slots, Math.round((Math.max(0, v) / big) * slots));
    const drop   = Math.round(Math.min(1, Math.abs(state.mine - state.others) / (FxPlansFigure.GAP * big)) * FxPlansFigure.DROP);
    this.data    = state;
    this.leader  = state.mine > state.others ? 0 : state.others > state.mine ? 1 : 0;
    this.counts  = [served(state.mine), served(state.others)].map((count, k) => (k === this.leader ? count : Math.min(count, slots - drop)));
    for (const side of this.sides) {
      this.vanKit.dash(side.van, side.k === 0 && state.alarm);
      if (side.count === this.counts[side.k]) continue;
      side.count = this.counts[side.k];
      this._placePosts(side);
    }
  }

  _placePosts(side) {
    const total = side.line.total;
    side.arcs   = FxPlansFigure.SLOTS.slice(0, side.count).map((share) => share * total);
    side.lap    = FxPlansFigure.LAP_S + side.count * FxPlansFigure.HOLD_S;
    side.posts.forEach((post, i) => {
      const served = i < side.count;
      if (served === post.served) return;
      post.served = served;
      post.solid.sil.classList.toggle("dash", !served);
      post.solid.cr.setAttribute("display", served ? "inline" : "none");
      FxParts.show(post.led, served);
    });
    FxParts.set(side.road, side.count ? "nf" : "nf dash");
  }

  _tick(dt, now) {
    const still = HL.reducedMotion();
    if (!still) this.clock += dt;
    let moving  = false;
    for (const side of this.sides) moving = this._drawSide(side, now, still) || moving;
    this.light.set(this.sides[this.chosen === null ? this.leader : this.chosen].van.body.sil);
    this.depth.sort();
    return still ? moving : true;
  }

  _drawSide(side, now, still) {
    const lift = HL.tval(side.lift, now);
    const busy = !HL.tdone(side.lift, now);
    if (!side.count) {
      const [[x0, y0], [x1, y1]] = side.spur;
      const heading = Math.abs(x1 - x0) > Math.abs(y1 - y0) ? (x1 > x0 ? "x+" : "x-") : y1 > y0 ? "y+" : "y-";
      const x       = HL.lerp(x0, x1, 0.55);
      const y       = HL.lerp(y0, y1, 0.55);
      this.vanKit.pose(side.van, heading, x, y, lift);
      this.depth.move(side.vanItem, x + y);
      return busy;
    }
    const t         = still ? 0 : (this.clock + side.phase * side.lap) % side.lap;
    const { s, at } = FxLap.arc(side.arcs, side.line.total, side.lap, FxPlansFigure.HOLD_S, t);
    const [x, y]    = side.line.at(s / side.line.total);
    this.vanKit.pose(side.van, FxLap.heading(side.line, Math.min(s, side.line.total - 0.01)), x, y, lift);
    this.depth.move(side.vanItem, x + y);
    side.posts.forEach((post, i) => {
      if (!post.served) return;
      const lit = i === at ? "dot" : "dot m";
      if (lit === post.lit) return;
      post.lit = lit;
      post.led.setAttribute("class", lit);
    });
    return busy;
  }

  _move(p) {
    const centre = this.P(0, 0, 0)[0];
    this._choose(p[0] < centre ? 0 : 1);
  }

  _retarget(now) {
    const lit = this.chosen === null ? this.leader : this.chosen;
    for (const side of this.sides) HL.tset(side.lift, side.k !== lit ? 0 : this.chosen === null ? this.amount * FxPlansFigure.REST : this.amount, now, 0);
    this.light.set(this.sides[lit].van.body.sil);
    this.loop.wake();
  }
}

class FxFleetFigure extends HairlineFigureBase {
  static NAME    = "fleet";
  static RANGE   = [1.5, 3, 5];
  static SCALE   = 4.1;
  static PLINTH  = [-33, -25, 33, 25];
  static DEPOT   = [-6.5, -5, 6.5, 5, 7.5];
  static BLOCK   = [12.2, 25.8, 9.6, 18.8, 0.9];
  static LANE    = 2.4;
  static QUADS   = [[1, 1], [1, -1], [-1, 1], [-1, -1]];
  static VAN     = 1.3;
  static LAP_S   = 9;
  static HOLD_S  = 0.5;
  static SCAN_S  = 1.6;
  static POSTS   = 6;
  static CRATES  = 6;
  static PARKED  = [[15.4, -2.6], [15.4, 2.6], [24.6, -2.6], [24.6, 2.6]];
  static PAD     = [[-4.5, 12.5], [0, 12.5], [4.5, 12.5], [-4.5, 17], [0, 17], [4.5, 17]];
  static REST    = 0.5;
  static DOOR    = [0.15, 0.85];
  static DOOR_S  = 5;
  static DEFAULT = { routes: [{ stops: 5, drive: 0.4 }, { stops: 3, drive: 0.3 }, { stops: 4, drive: 0.3 }], unassigned: 2, idle: 1, solving: false };

  constructor({ stage, svg }, value) {
    super(svg, value, FxFleetFigure.SCALE);
    this.light = new FxLight();
    this.clock = 0;
    const [x0, y0, x1, y1] = FxFleetFigure.PLINTH;
    this._camera(this._extent(), 164);
    this._plinth(x0, y0, x1, y1, 6, 3);
    this.vanKit = new FxVan(this.P, this.front, FxFleetFigure.VAN);
    this.crate  = FxParts.shape(this.P, this.front, -1.6, -1.6, 1.6, 1.6, 0.5, 0.4);
    this.post   = FxParts.shape(this.P, this.front, -0.8, -0.8, 0.8, 0.8, 0.5, 0.3);
    this._buildLoops();
    this.scan   = HL.mk("path", { class: "nf dash", d: "" }, this.g);
    this.depth  = new FxDepth(this.g);
    this._buildBlocks();
    this._buildDepot();
    this._buildPosts();
    this._buildPad();
    this._buildVans();
    this._apply(FxFleetFigure.DEFAULT);
    this._start(stage, svg);
    this._retarget(performance.now());
  }

  _extent() {
    const [x0, y0, x1, y1] = FxFleetFigure.PLINTH;
    return [[x0, y0, -3], [x1, y0, -3], [x0, y1, -3], [x1, y1, -3], [0, 0, FxFleetFigure.DEPOT[4] + 1.6], [x0 + 8, y0 + 8, 8], [x1 - 5, y1 - 5, 4]];
  }

  _rect(sx, sy, grow) {
    const [a, b, c, d] = FxFleetFigure.BLOCK;
    const xs           = [sx * (a - grow), sx * (b + grow)].sort((p, q) => p - q);
    const ys           = [sy * (c - grow), sy * (d + grow)].sort((p, q) => p - q);
    return [xs[0], ys[0], xs[1], ys[1]];
  }

  _buildLoops() {
    const layer = HL.mk("g", {}, this.g);
    const L     = FxFleetFigure.LANE;
    this.loops  = FxFleetFigure.QUADS.map(([sx, sy], q) => {
      const [x0, y0, x1, y1] = this._rect(sx, sy, L);
      const near   = [sx > 0 ? x0 : x1, sy > 0 ? y0 : y1];
      const far    = [sx > 0 ? x1 : x0, sy > 0 ? y1 : y0];
      const points = [near, [far[0], near[1]], far, [near[0], far[1]], near];
      const spur   = [[sx * FxFleetFigure.DEPOT[2], sy * 2.4], [near[0], sy * 2.4], near];
      const path   = HL.mk("path", { class: "nf lo", d: FxParts.flat(this.P, points.slice(0, 4), 0) + FxParts.line(this.P, spur, 0) }, layer);
      const centre = [(x0 + x1) / 2, (y0 + y1) / 2];
      return { q, sx, sy, points, path, line: new FxPolyline(points), centre, at: this.P(centre[0], centre[1], 0), stops: 0, drive: 0, active: false, idle: false, posts: [], arcs: [], lap: FxFleetFigure.LAP_S, van: null, lift: HL.tween(0), phase: q * 0.25 };
    });
  }

  _buildBlocks() {
    const h = FxFleetFigure.BLOCK[4];
    for (const loop of this.loops) {
      const [x0, y0, x1, y1] = this._rect(loop.sx, loop.sy, 0);
      loop.blockItem = this.depth.add(loop.centre[0] + loop.centre[1]);
      loop.block     = FxParts.box(this.P, this.front, loop.blockItem.group, x0, y0, x1, y1, 0, h, 1.2, 0.8);
    }
  }

  _buildDepot() {
    const [x0, y0, x1, y1, h] = FxFleetFigure.DEPOT;
    const item                = this.depth.add(0);
    this.depot                = FxParts.depot(this.P, this.front, item.group, x0, y0, x1, y1, h);
    this.door                 = new FxDoor(this.P, this.front, item.group, "x", x1, 0, 2.6, 0, 5);
    this.door.draw(0.15);
  }

  _buildPosts() {
    for (const loop of this.loops) {
      loop.posts = Array.from({ length: FxFleetFigure.POSTS }, () => {
        const item  = this.depth.add(0);
        const solid = HL.solid(item.group);
        const led   = HL.mk("circle", { r: 1.2, class: "dot m", display: "none" }, item.group);
        return { item, solid, led, x: 0, y: 0, shown: false, lit: "" };
      });
    }
  }

  _buildPad() {
    this.pad = FxFleetFigure.PAD.map(([x, y]) => {
      const item  = this.depth.add(x + y);
      const solid = HL.solid(item.group);
      solid.sil.classList.add("dash");
      return { item, solid, x, y, shown: null };
    });
  }

  _buildVans() {
    for (const loop of this.loops) {
      loop.item = this.depth.add(0);
      loop.van  = this.vanKit.make(loop.item.group);
    }
    this.idleVans = FxFleetFigure.PARKED.map(([x, y]) => {
      const item = this.depth.add(x + y);
      const van  = this.vanKit.make(item.group);
      this.vanKit.dash(van, true);
      return { item, van, x, y, shown: null };
    });
  }

  setState(state) {
    const name   = FxFleetFigure.NAME;
    FxCheck.object(name, "state", state, ["routes", "unassigned", "idle", "solving"]);
    if (!Array.isArray(state.routes) || state.routes.length > 4) throw new Error(`${name}: routes must be an array of at most 4 routes, got ${state.routes}`);
    const routes = state.routes.map((route, k) => {
      FxCheck.object(name, `routes[${k}]`, route, ["stops", "drive"]);
      return { stops: FxCheck.integer(name, `routes[${k}].stops`, route.stops, 0, Infinity), drive: FxCheck.number(name, `routes[${k}].drive`, route.drive, 0, 1) };
    });
    const next   = { routes, unassigned: FxCheck.integer(name, "unassigned", state.unassigned, 0, Infinity), idle: FxCheck.integer(name, "idle", state.idle, 0, 4), solving: FxCheck.boolean(name, "solving", state.solving) };
    this._apply(next);
    const now    = performance.now();
    this._retarget(now);
    this._tick(0, now);
  }

  _apply(state) {
    this.data = state;
    this.loops.forEach((loop, q) => {
      const route = state.routes[q] || null;
      loop.active = Boolean(route && route.stops > 0);
      loop.idle   = Boolean(route && route.stops === 0);
      loop.stops  = route ? route.stops : 0;
      loop.drive  = route ? route.drive : 0;
      const empty = !state.routes.length;
      FxParts.set(loop.path, loop.active ? "nf" : loop.idle || empty ? "nf dash" : "nf lo");
      FxParts.set(loop.block.sil, loop.active ? "sil" : loop.idle || empty ? "sil dash" : "lo");
      this._placePosts(loop);
    });
    this.pad.forEach((crate, i) => {
      const shown = i < Math.min(FxFleetFigure.CRATES, state.unassigned);
      if (shown === crate.shown) return;
      crate.shown = shown;
      HL.put(crate.solid, shown ? this.crate.path(crate.x, crate.y, 0, 2.8) : FxPrism.EMPTY);
    });
    this.idleVans.forEach((spot, i) => {
      const shown = i < state.idle;
      if (shown === spot.shown) return;
      spot.shown = shown;
      this.vanKit.pose(spot.van, shown ? "x+" : "", spot.x, spot.y, 0);
    });
    let best    = -1;
    this.loops.forEach((loop) => {
      if (loop.active && (best < 0 || loop.stops > this.loops[best].stops)) best = loop.q;
    });
    this.rest   = best < 0 ? 0 : best;
  }

  _placePosts(loop) {
    const n     = loop.active ? Math.min(FxFleetFigure.POSTS, loop.stops) : 0;
    const total = loop.line.total;
    const h     = FxFleetFigure.BLOCK[4];
    const inset = FxFleetFigure.LANE + 1.1;
    loop.arcs   = Array.from({ length: n }, (_, k) => ((k + 0.5) / n) * total);
    loop.lap    = FxFleetFigure.LAP_S / (0.6 + 0.8 * loop.drive) + n * FxFleetFigure.HOLD_S;
    loop.posts.forEach((post, k) => {
      if (k >= n) {
        if (post.shown) HL.put(post.solid, FxPrism.EMPTY);
        FxParts.show(post.led, false);
        post.shown = false;
        return;
      }
      const [px, py] = loop.line.at(loop.arcs[k] / total);
      const [cx, cy] = loop.centre;
      const [x0, y0, x1, y1] = this._rect(loop.sx, loop.sy, 0);
      post.x         = HL.clamp(px + Math.sign(cx - px) * inset, x0 + 1.1, x1 - 1.1);
      post.y         = HL.clamp(py + Math.sign(cy - py) * inset, y0 + 1.1, y1 - 1.1);
      this.post.put(post.solid, post.x, post.y, h, h + 3.4);
      HL.place(post.led, this.P(post.x, post.y, h + 3.4));
      FxParts.show(post.led, true);
      this.depth.move(post.item, Math.max(post.x + post.y, loop.centre[0] + loop.centre[1] + 0.1));
      post.shown     = true;
    });
  }

  _tick(dt, now) {
    const still = HL.reducedMotion();
    if (!still && !this.data.solving) this.clock += dt;
    let moving  = false;
    for (const loop of this.loops) moving = this._drawLoop(loop, now, still) || moving;
    this._drawDoor(still);
    this._drawScan(still);
    this.light.set(this._hiTarget());
    this.depth.sort();
    return still ? moving : true;
  }

  _drawLoop(loop, now, still) {
    const lift = HL.tval(loop.lift, now);
    const busy = !HL.tdone(loop.lift, now);
    if (!loop.active) {
      this.vanKit.pose(loop.van, "", 0, 0, 0);
      return busy;
    }
    const t         = still ? 0 : (this.clock + loop.phase * loop.lap) % loop.lap;
    const { s, at } = FxLap.arc(loop.arcs, loop.line.total, loop.lap, FxFleetFigure.HOLD_S, t);
    const [x, y]    = loop.line.at(s / loop.line.total);
    this.vanKit.pose(loop.van, FxLap.heading(loop.line, Math.min(s, loop.line.total - 0.01)), x, y, lift);
    this.depth.move(loop.item, x + y);
    loop.posts.forEach((post, k) => {
      if (!post.shown) return;
      const lit = k === at ? "dot" : "dot m";
      if (lit === post.lit) return;
      post.lit = lit;
      post.led.setAttribute("class", lit);
    });
    return busy;
  }

  _drawDoor(still) {
    const parked = !this.loops.some((loop) => loop.active);
    const wave   = parked && !still ? 0.5 - 0.5 * Math.cos((2 * Math.PI * this.clock) / FxFleetFigure.DOOR_S) : 0;
    this.door.draw(FxFleetFigure.DOOR[0] + (FxFleetFigure.DOOR[1] - FxFleetFigure.DOOR[0]) * wave);
  }

  _drawScan(still) {
    if (!this.data.solving) {
      if (this.scan.getAttribute("d")) this.scan.setAttribute("d", "");
      return;
    }
    const [x0, y0, x1, y1] = FxFleetFigure.PLINTH;
    const share            = still ? 0.5 : (performance.now() / 1000 / FxFleetFigure.SCAN_S) % 1;
    const x                = HL.lerp(x0 + 4, x1 - 4, share);
    this.scan.setAttribute("d", HL.seg(this.P(x, y0 + 3, 0.2), this.P(x, y1 - 3, 0.2)));
  }

  _hiTarget() {
    const loop = this.loops[this.chosen === null ? this.rest : this.chosen];
    return loop.active ? loop.van.body.sil : loop.block.sil;
  }

  _move(p) {
    let best = 0;
    let gap  = Infinity;
    for (const loop of this.loops) {
      const d = Math.hypot(loop.at[0] - p[0], loop.at[1] - p[1]);
      if (d >= gap) continue;
      gap  = d;
      best = loop.q;
    }
    this._choose(best);
  }

  _retarget(now) {
    const lit = this.chosen === null ? this.rest : this.chosen;
    for (const loop of this.loops) HL.tset(loop.lift, loop.q !== lit ? 0 : this.chosen === null ? this.amount * FxFleetFigure.REST : this.amount, now, 0);
    this.light.set(this._hiTarget());
    this.loop.wake();
  }
}

class FxRecordingFigure extends HairlineFigureBase {
  static NAME    = "recording";
  static RANGE   = [1, 2, 3.5];
  static SCALE   = 4.05;
  static PLINTH  = [-38, -20, 38, 20];
  static RAILS   = [-12.5, -4.2, 4.2, 12.5];
  static TILES   = 12;
  static X0      = -31;
  static PITCH   = 5.4;
  static TILE    = [2.1, 3.1, 1];
  static GANTRY  = 10.5;
  static BLINK_S = 0.9;
  static SWEEP_S = 6;
  static REST_S  = 2;
  static LIFT    = 0.6;
  static STATUS  = ["queued", "running", "finished", "failed", "cancelled"];
  static DEFAULT = { lanes: [{ frames: 12, total: 12, status: "finished" }, { frames: 7, total: 12, status: "running" }, { frames: 12, total: 12, status: "finished" }, { frames: 0, total: null, status: "queued" }], rounds: 3 };

  constructor({ stage, svg }, value) {
    super(svg, value, FxRecordingFigure.SCALE);
    this.light = new FxLight();
    this.clock = 0;
    const [x0, y0, x1, y1] = FxRecordingFigure.PLINTH;
    this._camera(this._extent(), 168);
    this._plinth(x0, y0, x1, y1, 6, 3);
    this.shift = new FxShift(this.P);
    const [a, b] = FxRecordingFigure.TILE;
    this.tile  = FxParts.shape(this.P, this.front, -a, -b, a, b, 0.6, 0.4);
    this.cuts  = HL.mk("path", { class: "nf dash", d: "" }, this.g);
    this._buildLanes();
    this._buildGantry();
    this._apply(FxRecordingFigure.DEFAULT);
    this._start(stage, svg);
    this._retarget(performance.now());
  }

  _extent() {
    const [x0, y0, x1, y1] = FxRecordingFigure.PLINTH;
    return [[x0, y0, -3], [x1, y0, -3], [x0, y1, -3], [x1, y1, -3], [x0 + 6, y0 + 2, FxRecordingFigure.GANTRY + 3], [x1 - 6, y0 + 2, FxRecordingFigure.GANTRY + 3]];
  }

  _x(i) {
    return FxRecordingFigure.X0 + i * FxRecordingFigure.PITCH;
  }

  _buildLanes() {
    const end  = this._x(FxRecordingFigure.TILES - 1) + 4.5;
    this.lanes = FxRecordingFigure.RAILS.map((y, l) => {
      const rail  = HL.mk("path", { class: "nf lo", d: HL.seg(this.P(FxRecordingFigure.X0 - 4, y, 0), this.P(end, y, 0)) }, this.g);
      const tiles = Array.from({ length: FxRecordingFigure.TILES }, (_, i) => {
        const g     = HL.mk("g", {}, this.g);
        const solid = HL.solid(g);
        this.tile.put(solid, this._x(i), y, 0, FxRecordingFigure.TILE[2]);
        return { i, g, solid, shown: null, cls: "", at: "" };
      });
      const cap   = FxParts.led(this.g, this.P, end, y, 0, "dot off");
      return { l, y, rail, tiles, cap, count: 0, status: "queued", lift: HL.tween(0) };
    });
  }

  _buildGantry() {
    const top    = FxRecordingFigure.GANTRY;
    const y0     = FxRecordingFigure.RAILS[0] - 4.5;
    const y1     = FxRecordingFigure.RAILS[3] + 4.5;
    this.gantry  = HL.mk("g", {}, this.g);
    FxParts.box(this.P, this.front, this.gantry, -0.9, y0 - 0.9, 0.9, y0 + 0.9, 0, top, 0.5, 0.3);
    this.beam    = FxParts.box(this.P, this.front, this.gantry, -0.9, y0 - 0.9, 0.9, y1 + 0.9, top, top + 1.6, 0.5, 0.3);
    FxParts.box(this.P, this.front, this.gantry, -0.9, y1 - 0.9, 0.9, y1 + 0.9, 0, top, 0.5, 0.3);
    this.lamp    = FxParts.led(this.gantry, this.P, 0, y0 + 2, top + 1.6, "dot off");
    this.gantryX = HL.spring(FxRecordingFigure.X0, { k: 40, c: 11, eps: 0.01 });
    this.gantryAt = "";
  }

  setState(state) {
    const name  = FxRecordingFigure.NAME;
    FxCheck.object(name, "state", state, ["lanes", "rounds"]);
    if (!Array.isArray(state.lanes) || state.lanes.length > 4) throw new Error(`${name}: lanes must be an array of at most 4 lanes, got ${state.lanes}`);
    const lanes = state.lanes.map((lane, k) => {
      FxCheck.object(name, `lanes[${k}]`, lane, ["frames", "total", "status"]);
      if (!FxRecordingFigure.STATUS.includes(lane.status)) throw new Error(`${name}: lanes[${k}].status must be one of ${FxRecordingFigure.STATUS.join(", ")}, got ${lane.status}`);
      return { frames: FxCheck.integer(name, `lanes[${k}].frames`, lane.frames, 0, Infinity), total: lane.total === null ? null : FxCheck.integer(name, `lanes[${k}].total`, lane.total, 1, Infinity), status: lane.status };
    });
    const next  = { lanes, rounds: state.rounds === null ? null : FxCheck.integer(name, "rounds", state.rounds, 1, 10) };
    this._apply(next);
    const now   = performance.now();
    this._retarget(now);
    this._tick(0, now);
  }

  _apply(state) {
    this.data    = state;
    const n      = FxRecordingFigure.TILES;
    this.running = -1;
    this.lanes.forEach((lane, l) => {
      const src   = state.lanes[l] || null;
      lane.status = src ? src.status : "none";
      lane.count  = !src ? 0 : src.total ? Math.min(n, Math.ceil((n * src.frames) / src.total)) : Math.min(n, src.frames);
      if (src && src.status === "finished" && src.total === null && src.frames > 0) lane.count = n;
      FxParts.set(lane.rail, lane.status === "queued" ? "nf dash" : lane.status === "none" ? "nf lo dash" : "nf lo");
      FxParts.set(lane.cap, lane.status === "finished" ? "dot m" : "dot off");
      FxParts.show(lane.cap, lane.status !== "none");
      if (lane.status === "running" && (this.running < 0 || lane.count > this.lanes[this.running].count)) this.running = l;
      lane.tiles.forEach((tile) => {
        const last = tile.i === lane.count - 1;
        const cls  = (lane.status === "failed" || lane.status === "cancelled") && last ? "sil dash" : "sil";
        if (cls !== tile.cls) {
          tile.cls = cls;
          tile.solid.sil.setAttribute("class", cls);
        }
      });
    });
    let cuts     = "";
    const rounds = state.rounds || 1;
    for (let j = 1; j < rounds; j++) {
      const x = FxRecordingFigure.X0 - FxRecordingFigure.PITCH / 2 + (j / rounds) * n * FxRecordingFigure.PITCH;
      cuts   += HL.seg(this.P(x, FxRecordingFigure.RAILS[0] - 5, 0), this.P(x, FxRecordingFigure.RAILS[3] + 5, 0));
    }
    this.cuts.setAttribute("d", cuts);
    FxParts.set(this.lamp, this.running >= 0 ? "dot" : "dot off");
    let rest     = 0;
    this.lanes.forEach((lane, l) => {
      if (lane.count > 0 && this.lanes[rest].count === 0) rest = l;
    });
    this.rest    = this.running >= 0 ? this.running : rest;
  }

  _tick(dt, now) {
    const still  = HL.reducedMotion();
    if (!still) this.clock += dt;
    const blink  = still || (this.clock / FxRecordingFigure.BLINK_S) % 1 < 0.55;
    const period = FxRecordingFigure.SWEEP_S + FxRecordingFigure.REST_S;
    const sweep  = this.running < 0 && !still ? HL.clamp((this.clock % period) / FxRecordingFigure.SWEEP_S, 0, 1) : -1;
    const head   = this.running >= 0 ? this._x(Math.min(FxRecordingFigure.TILES - 1, this.lanes[this.running].count)) - FxRecordingFigure.PITCH / 2 : sweep >= 0 ? HL.lerp(this._x(0) - 4, this._x(FxRecordingFigure.TILES - 1) + 4, FxRank.smooth(sweep)) : this._x(0) - 4;
    this.gantryX.t = head;
    let moving   = HL.stepS(this.gantryX, dt);
    const gx     = this.gantryX.x;
    const at     = this.shift.of(gx, 0, 0);
    if (at !== this.gantryAt) {
      this.gantryAt = at;
      this.gantry.setAttribute("transform", at);
    }
    for (const lane of this.lanes) moving = this._drawLane(lane, now, blink, gx, sweep >= 0) || moving;
    return still ? moving : true;
  }

  _drawLane(lane, now, blink, gx, sweeping) {
    const lift    = HL.tval(lane.lift, now);
    const running = lane.status === "running";
    for (const tile of lane.tiles) {
      const shown = tile.i < lane.count || (running && tile.i === lane.count && blink && lane.count < FxRecordingFigure.TILES);
      if (shown !== tile.shown) {
        tile.shown = shown;
        FxParts.show(tile.g, shown);
      }
      if (!shown) continue;
      const near  = sweeping ? Math.max(0, 1 - Math.abs(this._x(tile.i) - gx) / FxRecordingFigure.PITCH) : 0;
      const z     = FxRecordingFigure.LIFT * near + (tile.i === lane.count - 1 ? lift : 0);
      const at    = this.shift.of(0, 0, z);
      if (at === tile.at) continue;
      tile.at     = at;
      tile.g.setAttribute("transform", at);
    }
    return !HL.tdone(lane.lift, now);
  }

  _hiTarget(lane) {
    if (lane.count > 0) return lane.tiles[lane.count - 1].solid.sil;
    return lane.rail;
  }

  _move(p) {
    const [, y] = HL.unproj(this.C, p[0], p[1], 0);
    this._choose(HairlineFigureBase.nearest(FxRecordingFigure.RAILS, y));
  }

  _retarget(now) {
    const lit = this.chosen === null ? this.rest : this.chosen;
    for (const lane of this.lanes) HL.tset(lane.lift, lane.l !== lit ? 0 : this.chosen === null ? this.amount * 0.5 : this.amount, now, 0);
    this.light.set(this._hiTarget(this.lanes[lit]));
    this.loop.wake();
  }
}

class FxInsertFigure extends HairlineFigureBase {
  static NAME    = "insert";
  static RANGE   = [1.5, 3, 5];
  static SCALE   = 5.05;
  static PLINTH  = [-30, -14, 30, 14];
  static ROAD    = [-23, 25, -4.5];
  static POST_Y  = 2.4;
  static TRAY    = [-16, 14, 9.6];
  static PERIOD  = 5;
  static RISE    = 8;
  static PASS_S  = 7;
  static GATE_X  = 23;
  static VAN     = 1.4;
  static DEFAULT = { operator: 0, stops: 4, unassigned: 3, wasted: false, commit: false };

  constructor({ stage, svg }, value) {
    super(svg, value, FxInsertFigure.SCALE);
    this.light = new FxLight();
    this.clock = 0;
    const [x0, y0, x1, y1] = FxInsertFigure.PLINTH;
    this._camera(this._extent(), 166);
    this._plinth(x0, y0, x1, y1, 6, 3);
    this.crate  = FxParts.shape(this.P, this.front, -2, -2, 2, 2, 0.6, 0.45);
    this.postShape = FxParts.shape(this.P, this.front, -1.2, -1.2, 1.2, 1.2, 0.6, 0.4);
    this.vanKit = new FxVan(this.P, this.front, FxInsertFigure.VAN);
    this._buildGround();
    this.depth  = new FxDepth(this.g);
    this._buildDepot();
    this._buildPosts();
    this._buildTray();
    this._buildGate();
    this._buildMover();
    const item  = this.depth.add(0);
    this.van    = this.vanKit.make(item.group);
    this.vanItem = item;
    this.drop   = HL.spring(0, { k: 18, c: 3.2, eps: 0.002 });
    this.phaseOf = -1;
    this._apply(FxInsertFigure.DEFAULT);
    this._start(stage, svg);
    this._retarget(performance.now());
  }

  _extent() {
    const [x0, y0, x1, y1] = FxInsertFigure.PLINTH;
    return [[x0, y0, -3], [x1, y0, -3], [x0, y1, -3], [x1, y1, -3], [0, 0, FxInsertFigure.RISE + 4], [-28, -10, 8], [FxInsertFigure.GATE_X, -10, 10]];
  }

  _buildGround() {
    const [a, b, y] = FxInsertFigure.ROAD;
    FxParts.box(this.P, this.front, this.g, a, y - 3.4, b, y + 3.4, 0, 0.5, 1.2, 0.7);
    const [t0, t1, ty] = FxInsertFigure.TRAY;
    FxParts.box(this.P, this.front, this.g, t0, ty - 3, t1, ty + 3, 0, 0.8, 1, 0.6);
    this.route = HL.mk("path", { class: "nf", d: "" }, this.g);
  }

  _buildDepot() {
    const item = this.depth.add(-40);
    this.depot = FxParts.depot(this.P, this.front, item.group, -29, -11, -23.5, 1.5, 8);
  }

  _buildPosts() {
    this.posts = Array.from({ length: 6 }, () => {
      const item = this.depth.add(0);
      return { item, solid: HL.solid(item.group), led: HL.mk("circle", { r: 1.2, class: "dot m", display: "none" }, item.group), x: 0, shown: false };
    });
  }

  _buildTray() {
    const [t0, t1, ty] = FxInsertFigure.TRAY;
    this.slots = Array.from({ length: 6 }, (_, k) => {
      const x    = t0 + 3.4 + k * 5.4;
      const item = this.depth.add(x + ty);
      const solid = HL.solid(item.group);
      solid.sil.classList.add("dash");
      return { k, x, y: ty, item, solid, drawn: NaN };
    });
  }

  _buildGate() {
    const x   = FxInsertFigure.GATE_X;
    const y   = FxInsertFigure.ROAD[2];
    const far = this.depth.add(x + y - 4);
    FxParts.box(this.P, this.front, far.group, x - 0.8, y - 4.6, x + 0.8, y - 3, 0, 8, 0.5, 0.3);
    const near = this.depth.add(x + y + 4);
    FxParts.box(this.P, this.front, near.group, x - 0.8, y + 3, x + 0.8, y + 4.6, 0, 8, 0.5, 0.3);
    this.bar  = HL.solid(near.group);
    this.barShape = FxParts.shape(this.P, this.front, x - 0.6, y - 3.8, x + 0.6, y + 3.8, 0.4, 0.25);
    this.barDrawn = NaN;
  }

  _buildMover() {
    this.moverItem = this.depth.add(0);
    this.mover     = HL.solid(this.moverItem.group);
    this.moverLed  = HL.mk("circle", { r: 1.2, class: "dot", display: "none" }, this.moverItem.group);
    this.moverKey  = "";
  }

  setState(state) {
    const name = FxInsertFigure.NAME;
    FxCheck.object(name, "state", state, ["operator", "stops", "unassigned", "wasted", "commit"]);
    const next = { operator: FxCheck.integer(name, "operator", state.operator, 0, 2), stops: FxCheck.integer(name, "stops", state.stops, 0, 40), unassigned: FxCheck.integer(name, "unassigned", state.unassigned, 0, Infinity), wasted: FxCheck.boolean(name, "wasted", state.wasted), commit: FxCheck.boolean(name, "commit", state.commit) };
    const now  = performance.now();
    this._apply(next);
    this._retarget(now);
    this._tick(0, now);
  }

  _apply(state) {
    this.data    = state;
    const n      = Math.min(6, state.stops);
    const xs     = Array.from({ length: n }, (_, k) => HL.lerp(-16, 17, n === 1 ? 0.5 : k / (n - 1)));
    const g      = Math.floor(n / 2);
    this.gap     = n === 0 ? 0 : n === 1 ? xs[0] + 6 : (xs[g - 1] + xs[g]) / 2;
    const shift  = 3.4;
    this.posts.forEach((post, k) => {
      post.shown = k < n;
      post.x     = k < n ? xs[k] + (n > 1 ? (k < g ? -shift : shift) * (2 / n) : 0) : 0;
      if (!post.shown) {
        HL.put(post.solid, FxPrism.EMPTY);
        FxParts.show(post.led, false);
        return;
      }
      this.postShape.put(post.solid, post.x, FxInsertFigure.POST_Y, 0, 4.6);
      HL.place(post.led, this.P(post.x, FxInsertFigure.POST_Y, 4.6));
      FxParts.show(post.led, true);
      this.depth.move(post.item, post.x + FxInsertFigure.POST_Y);
    });
    this.crates  = Math.min(5, state.unassigned);
    this.mover.sil.classList.toggle("dash", state.wasted);
    this.phaseOf = -1;
  }

  _phase(t) {
    const op = this.data.operator;
    const P  = FxInsertFigure.PERIOD;
    if (op === 2) return { kind: "wait", t };
    if (t < 0.6) return { kind: "rise", s: t / 0.6 };
    if (t < 1.4) return { kind: "cross", s: (t - 0.6) / 0.8 };
    if (t < 4.5) return { kind: "land", s: (t - 1.4) / 3.1, fresh: true };
    return { kind: "back", s: (t - 4.5) / (P - 4.5) };
  }

  _tick(dt, now) {
    const still = HL.reducedMotion();
    if (!still) this.clock += dt;
    const t     = still ? 3 : this.clock % FxInsertFigure.PERIOD;
    const phase = this._phase(t);
    this._drawWork(phase, dt, still);
    this._drawVan(still);
    this.light.set(this._hiTarget());
    this.depth.sort();
    return still ? false : true;
  }

  _endpoints() {
    const op   = this.data.operator;
    const slot = op === 0 ? 0 : Math.min(5, this.crates);
    const tray = [this.slots[slot].x, FxInsertFigure.TRAY[2], 0.8];
    const post = [this.gap, FxInsertFigure.POST_Y, 0];
    return op === 0 ? { from: tray, to: post } : { from: post, to: tray };
  }

  _drawWork(phase, dt, still) {
    const op      = this.data.operator;
    let hidden    = -1;
    let jog       = false;
    let pose      = null;
    let asPost    = false;
    let gate      = 0;
    if (op === 2) {
      const t     = phase.t;
      this.drop.t = t > 0.3 && t < 2.6 && this.crates > 0 ? 2 : 0;
      HL.stepS(this.drop, dt);
      if (this.crates > 0) {
        hidden    = 0;
        pose      = [this.slots[0].x, FxInsertFigure.TRAY[2], 0.8 + this.drop.x];
      }
      gate        = this.data.commit ? (still ? 1 : HL.clamp(Math.min((t - 0.5) / 1, (4.8 - t) / 0.6), 0, 1)) : 0;
    } else {
      const { from, to } = this._endpoints();
      const R     = FxInsertFigure.RISE;
      if (op === 0) hidden = 0;
      if (phase.kind === "rise") pose = [from[0], from[1], from[2] + R * FxRank.smooth(phase.s)];
      if (phase.kind === "cross") pose = [HL.lerp(from[0], to[0], FxRank.smooth(phase.s)), HL.lerp(from[1], to[1], FxRank.smooth(phase.s)), from[2] + R + 2 * Math.sin(Math.PI * phase.s)];
      if (phase.kind === "land") {
        if (this.phaseOf !== 2) {
          this.drop.x = to[2] + R;
          this.drop.v = 0;
          this.drop.t = to[2];
        }
        HL.stepS(this.drop, dt);
        pose        = [to[0], to[1], still ? to[2] : this.drop.x];
        asPost      = op === 0;
        jog         = op === 0;
      }
      if (phase.kind === "back") {
        pose        = [to[0], to[1], to[2]];
        asPost      = op === 0;
        jog         = op === 0 && phase.s < 0.5;
        pose.push(1 - phase.s);
        if (op === 0) hidden = phase.s > 0.5 ? -1 : 0;
      }
      if (op === 1 && phase.kind === "back") jog = phase.s > 0.5;
      this.phaseOf = phase.kind === "land" ? 2 : phase.kind === "back" ? 3 : 1;
    }
    this._drawTray(hidden);
    this._drawMover(pose, asPost);
    this._drawRoute(jog || (op === 1 && !pose));
    this._drawBar(gate);
  }

  _drawTray(hidden) {
    this.slots.forEach((slot) => {
      const shown = slot.k < this.crates && slot.k !== hidden;
      const want  = shown ? 1 : 0;
      if (want === slot.drawn) return;
      slot.drawn  = want;
      HL.put(slot.solid, shown ? this.crate.path(slot.x, slot.y, 0.8, 4.2) : FxPrism.EMPTY);
    });
  }

  _drawMover(pose, asPost) {
    const key = pose ? `${pose.map((v) => Math.round(v * 100)).join("|")}|${asPost}` : "";
    if (key === this.moverKey) return;
    this.moverKey = key;
    if (!pose) {
      HL.put(this.mover, FxPrism.EMPTY);
      FxParts.show(this.moverLed, false);
      return;
    }
    const [x, y, z] = pose;
    const grow      = pose.length > 3 ? pose[3] : 1;
    if (grow < 0.05) {
      HL.put(this.mover, FxPrism.EMPTY);
      FxParts.show(this.moverLed, false);
      return;
    }
    const h         = (asPost ? 4.6 : 3.4) * grow;
    (asPost ? this.postShape : this.crate).put(this.mover, x, y, z, z + h);
    FxParts.show(this.moverLed, asPost);
    if (asPost) HL.place(this.moverLed, this.P(x, y, z + h));
    this.depth.move(this.moverItem, x + y + 0.2);
  }

  _drawRoute(jog) {
    const [a, b, y] = FxInsertFigure.ROAD;
    const g         = this.gap;
    const points    = jog ? [[a + 1, y], [g - 2.4, y], [g - 2.4, FxInsertFigure.POST_Y - 1.8], [g + 2.4, FxInsertFigure.POST_Y - 1.8], [g + 2.4, y], [b - 1, y]] : [[a + 1, y], [b - 1, y]];
    const d         = FxParts.line(this.P, points, 0.5);
    if (d !== this.route.getAttribute("d")) this.route.setAttribute("d", d);
  }

  _drawBar(gate) {
    if (Math.abs(gate - this.barDrawn) < 0.002) return;
    this.barDrawn = gate;
    const z       = HL.lerp(9.5, 3.4, gate);
    this.barShape.put(this.bar, 0, 0, z, z + 1.2);
  }

  _drawVan(still) {
    const [a, b, y] = FxInsertFigure.ROAD;
    const t         = still ? 0.2 : (this.clock % (2 * FxInsertFigure.PASS_S)) / FxInsertFigure.PASS_S;
    const out       = t < 1;
    const s         = FxRank.smooth(out ? t : 2 - t);
    const x         = HL.lerp(a + 6, b - 9, s);
    this.vanKit.pose(this.van, out ? "x+" : "x-", x, y, 0.5);
    this.depth.move(this.vanItem, x + y);
  }

  _items() {
    const items = this.posts.filter((post) => post.shown).map((post) => ({ el: post.solid.sil, at: this.P(post.x, FxInsertFigure.POST_Y, 2) }));
    for (const slot of this.slots) if (slot.k < this.crates) items.push({ el: slot.solid.sil, at: this.P(slot.x, slot.y, 2) });
    return items;
  }

  _hiTarget() {
    if (this.chosen !== null) return this.chosen;
    if (this.moverKey) return this.mover.sil;
    return this.van.body.sil;
  }

  _move(p) {
    let best = null;
    let gap  = Infinity;
    for (const item of this._items()) {
      const d = Math.hypot(item.at[0] - p[0], item.at[1] - p[1]);
      if (d >= gap) continue;
      gap  = d;
      best = item.el;
    }
    this._choose(gap < 60 ? best : null);
  }

  _retarget() {
    this.light.set(this._hiTarget());
    this.loop.wake();
  }
}

class FxDivergeFigure extends HairlineFigureBase {
  static NAME    = "diverge";
  static RANGE   = [1.5, 3, 5];
  static SCALE   = 4.1;
  static PLINTH  = [-40, -17, 40, 17];
  static X0      = -35;
  static X1      = 35;
  static HALF    = 3.2;
  static LANE    = 2.2;
  static BEND    = 7;
  static DRIVE_S = 6;
  static REST_S  = 1.5;
  static FADE_S  = 0.5;
  static LEDS    = 8;
  static VAN     = 1.15;
  static FORK    = 0.3;
  static DEFAULT = { gap: 0.45, wins: 0.7, baseline: true };

  constructor({ stage, svg }, value) {
    super(svg, value, FxDivergeFigure.SCALE);
    this.light = new FxLight();
    this.clock = 0;
    const [x0, y0, x1, y1] = FxDivergeFigure.PLINTH;
    this._camera(this._extent(), 170);
    this._plinth(x0, y0, x1, y1, 6, 3);
    this.vanKit = new FxVan(this.P, this.front, FxDivergeFigure.VAN);
    FxParts.depot(this.P, this.front, this.g, -39, -6, -35.5, 6, 6);
    this.road   = HL.mk("g", {}, this.g);
    this.leds   = Array.from({ length: FxDivergeFigure.LEDS }, (_, k) => FxParts.led(this.g, this.P, HL.lerp(-30, 30, k / (FxDivergeFigure.LEDS - 1)), 14.5, 0, "dot off"));
    this.depth  = new FxDepth(this.g);
    this.lanes  = ["baseline", "model"].map((key, k) => {
      const postItem = this.depth.add(0);
      const vanItem  = this.depth.add(0);
      const lane     = { key, side: k === 0 ? -1 : 1, postItem, vanItem, post: HL.solid(postItem.group), led: HL.mk("circle", { r: 1.3, class: "dot off", display: "none" }, postItem.group), van: this.vanKit.make(vanItem.group), lift: HL.tween(0), path: null };
      if (key === "baseline") {
        lane.post.sil.classList.add("dash");
        this.vanKit.dash(lane.van, true);
      }
      return lane;
    });
    this.postShape = FxParts.shape(this.P, this.front, -1.4, -1.4, 1.4, 1.4, 0.6, 0.4);
    this._apply(FxDivergeFigure.DEFAULT);
    this._start(stage, svg);
    this._retarget(performance.now());
  }

  _extent() {
    const [x0, y0, x1, y1] = FxDivergeFigure.PLINTH;
    return [[x0, y0, -3], [x1, y0, -3], [x0, y1, -3], [x1, y1, -3], [FxDivergeFigure.X1 - 2, -12, 13], [FxDivergeFigure.X1 - 2, 12, 13]];
  }

  _slab(points, cls) {
    const solid = HL.solid(this.road);
    HL.put(solid, HL.prism(this.P, this.front, HairlineGeometry.samples(points), null, 0, 0.5));
    if (cls) solid.sil.classList.add(cls);
    return solid;
  }

  setState(state) {
    const name = FxDivergeFigure.NAME;
    FxCheck.object(name, "state", state, ["gap", "wins", "baseline"]);
    const next = { gap: FxCheck.number(name, "gap", state.gap, -1, 1), wins: state.wins === null ? null : FxCheck.number(name, "wins", state.wins, 0, 1), baseline: FxCheck.boolean(name, "baseline", state.baseline) };
    const now  = performance.now();
    this._apply(next);
    this._retarget(now);
    this._tick(0, now);
  }

  _apply(state) {
    this.data  = state;
    const X0   = FxDivergeFigure.X0;
    const X1   = FxDivergeFigure.X1;
    const xs   = state.baseline ? X0 + FxDivergeFigure.FORK * (X1 - X0) : X0;
    const w    = state.baseline ? 4 + 8 * Math.abs(state.gap) : 0;
    const bend = Math.min(FxDivergeFigure.BEND, (X1 - xs) * 0.4);
    const L    = FxDivergeFigure.LANE;
    this.road.replaceChildren();
    if (xs > X0 + 0.5) {
      const [ring, inner] = HL.rings(X0, -FxDivergeFigure.HALF, xs + 0.5, FxDivergeFigure.HALF, 1.2, 0.7);
      HL.put(HL.solid(this.road), HL.prism(this.P, this.front, ring, inner, 0, 0.5));
    }
    const shown = state.baseline ? this.lanes : this.lanes.filter((lane) => lane.key === "model");
    for (const lane of this.lanes) {
      const on  = shown.includes(lane);
      const y   = lane.side * w;
      const y0  = xs > X0 + 0.5 ? 0 : y;
      lane.on   = on;
      lane.y    = y;
      lane.path = new FxPolyline([[X0 + 2, y0], [xs, y0], [xs + bend, y], [X1 - 5, y]]);
      if (!on) continue;
      const cls = lane.key === "baseline" ? "dash" : "";
      if (bend > 0.5 && xs > X0 + 0.5) this._slab([[xs, y0 - L], [xs + bend, y - L], [xs + bend, y + L], [xs, y0 + L]], cls);
      const from          = xs > X0 + 0.5 ? xs + bend - 0.4 : X0;
      const [ring, inner] = HL.rings(from, y - L, X1, y + L, 0.8, 0.5);
      const solid         = HL.solid(this.road);
      HL.put(solid, HL.prism(this.P, this.front, ring, inner, 0, 0.5));
      if (cls) solid.sil.classList.add(cls);
    }
    const better = state.gap >= 0 ? "model" : "baseline";
    for (const lane of this.lanes) {
      const share = lane.key === "model" ? 0.5 + 0.5 * state.gap : 0.5 - 0.5 * state.gap;
      lane.h      = 2 + 10 * share;
      FxParts.show(lane.post.g, lane.on);
      FxParts.show(lane.led, lane.on);
      FxParts.show(lane.van.g, lane.on);
      if (!lane.on) continue;
      this.postShape.put(lane.post, X1 - 2, lane.y, 0.5, 0.5 + lane.h);
      HL.place(lane.led, this.P(X1 - 2, lane.y, 0.5 + lane.h));
      FxParts.set(lane.led, lane.key === better || !state.baseline ? "dot" : "dot m");
      this.depth.move(lane.postItem, X1 - 2 + lane.y);
    }
    const lit  = state.wins === null ? 0 : Math.round(FxDivergeFigure.LEDS * state.wins);
    this.leds.forEach((led, k) => FxParts.set(led, k < lit ? "dot" : "dot off"));
  }

  _tick(dt, now) {
    const still  = HL.reducedMotion();
    if (!still) this.clock += dt;
    const period = FxDivergeFigure.DRIVE_S + FxDivergeFigure.REST_S + FxDivergeFigure.FADE_S;
    const t      = still ? FxDivergeFigure.DRIVE_S : this.clock % period;
    const s      = FxRank.smooth(HL.clamp(t / FxDivergeFigure.DRIVE_S, 0, 1));
    const fadeIn = still ? 1 : HL.clamp(t / 0.3, 0, 1);
    const fade   = still ? 1 : t > FxDivergeFigure.DRIVE_S + FxDivergeFigure.REST_S ? 1 - (t - FxDivergeFigure.DRIVE_S - FxDivergeFigure.REST_S) / FxDivergeFigure.FADE_S : fadeIn;
    let moving   = false;
    for (const lane of this.lanes) {
      if (!lane.on) continue;
      const [x, y] = lane.path.at(s);
      const lift   = HL.tval(lane.lift, now);
      if (!HL.tdone(lane.lift, now)) moving = true;
      this.vanKit.pose(lane.van, "x+", x, y, 0.5 + lift, Math.max(0, Math.min(1, fade)));
      this.depth.move(lane.vanItem, x + y + 0.3);
    }
    this.depth.sort();
    return still ? moving : true;
  }

  _move(p) {
    const [, y] = HL.unproj(this.C, p[0], p[1], 0);
    const on    = this.lanes.filter((lane) => lane.on);
    if (!on.length) return;
    this._choose(on.reduce((best, lane) => (Math.abs(lane.y - y) < Math.abs(best.y - y) ? lane : best)).key);
  }

  _retarget(now) {
    const key = this.chosen === null ? "model" : this.chosen;
    for (const lane of this.lanes) HL.tset(lane.lift, lane.key !== key ? 0 : this.chosen === null ? this.amount * 0.5 : this.amount, now, 0);
    const lane = this.lanes.find((entry) => entry.key === key);
    this.light.set(lane.van.body.sil);
    this.loop.wake();
  }
}

class FxCheckpointFigure extends HairlineFigureBase {
  static NAME    = "checkpoint";
  static RANGE   = [2, 4, 7];
  static SCALE   = 4.75;
  static PLINTH  = [-29, -14, 29, 14];
  static BAYS    = 4;
  static PITCH   = 12;
  static LEVELS  = [0.9, 11.2];
  static SHELF   = 0.9;
  static DEPTH   = 6.2;
  static CART    = [3.6, 4.6];
  static HEIGHT  = [3.6, 7];
  static SCAN_S  = 1.1;
  static REST_S  = 4.6;
  static BUMP    = 0.6;
  static BREATH  = 0.45;
  static BREATH_S = 2.4;
  static STATES  = ["loadable", "incompatible", "none"];
  static DEFAULT = { slots: [{ state: "loadable", report: true, progress: 1 }, { state: "loadable", report: true, progress: 1 }, { state: "loadable", report: false, progress: 0.4 }, { state: "incompatible", report: false, progress: 1 }, { state: "none", report: false, progress: 0 }, { state: "loadable", report: false, progress: 0.1 }], selected: 0 };

  constructor({ stage, svg }, value) {
    super(svg, value, FxCheckpointFigure.SCALE);
    this.stage = stage;
    this.light = new FxLight();
    this.clock = 0;
    const [x0, y0, x1, y1] = FxCheckpointFigure.PLINTH;
    this._camera(this._extent(), 168);
    this._plinth(x0, y0, x1, y1, 6, 3);
    this.shift = new FxShift(this.P);
    this._buildRack();
    this._apply(FxCheckpointFigure.DEFAULT);
    this._start(stage, svg);
    this.bag.on(stage, "click", (e) => this._pick(e));
    this._retarget(performance.now());
  }

  _extent() {
    const [x0, y0, x1, y1] = FxCheckpointFigure.PLINTH;
    const top = FxCheckpointFigure.LEVELS[1] + FxCheckpointFigure.SHELF + FxCheckpointFigure.HEIGHT[1] + 2;
    return [[x0, y0, -3], [x1, y0, -3], [x0, y1, -3], [x1, y1, -3], [x0 + 3, -FxCheckpointFigure.DEPTH, top], [x1 - 3, -FxCheckpointFigure.DEPTH, top]];
  }

  _bayX(b) {
    return (b - (FxCheckpointFigure.BAYS - 1) / 2) * FxCheckpointFigure.PITCH;
  }

  _buildRack() {
    const half  = (FxCheckpointFigure.BAYS * FxCheckpointFigure.PITCH) / 2 + 1;
    const d     = FxCheckpointFigure.DEPTH;
    const [lo, hi] = FxCheckpointFigure.LEVELS;
    const s     = FxCheckpointFigure.SHELF;
    FxParts.box(this.P, this.front, this.g, -half - 1.6, -d, -half, d, 0, hi + s + 9, 0.6, 0.4);
    const [cx, cy] = FxCheckpointFigure.CART;
    this.cart   = FxParts.shape(this.P, this.front, -cx, -cy, cx, cy, 0.8, 0.5);
    this.slots  = [];
    for (const [level, z] of [[0, lo], [1, hi]]) {
      FxParts.box(this.P, this.front, this.g, -half, -d, half, d, z - s, z, 0.6, 0.4);
      for (let b = 0; b < FxCheckpointFigure.BAYS; b++) {
        const x      = this._bayX(b);
        const socket = HL.mk("path", { class: "nf lo", d: FxParts.flat(this.P, [[x - cx, -cy], [x + cx, -cy], [x + cx, cy], [x - cx, cy]], z) }, this.g);
        const g      = HL.mk("g", {}, this.g);
        const solid  = HL.solid(g);
        const led    = HL.mk("circle", { r: 1.25, class: "dot off" }, g);
        this.slots.push({ index: level * FxCheckpointFigure.BAYS + b, level, b, x, z, socket, g, solid, led, lw: HL.tween(0), at: "", state: "none", rest: this.P(x, 0, z + 3) });
      }
    }
    FxParts.box(this.P, this.front, this.g, half, -d, half + 1.6, d, 0, hi + s + 9, 0.6, 0.4);
    this.scanner = HL.mk("path", { class: "nf dash", d: "" }, this.g);
  }

  setState(state) {
    const name  = FxCheckpointFigure.NAME;
    FxCheck.object(name, "state", state, ["slots", "selected"]);
    if (!Array.isArray(state.slots) || state.slots.length > 8) throw new Error(`${name}: slots must be an array of at most 8 slots, got ${state.slots}`);
    const slots = state.slots.map((slot, k) => {
      FxCheck.object(name, `slots[${k}]`, slot, ["state", "report", "progress"]);
      if (!FxCheckpointFigure.STATES.includes(slot.state)) throw new Error(`${name}: slots[${k}].state must be one of ${FxCheckpointFigure.STATES.join(", ")}, got ${slot.state}`);
      return { state: slot.state, report: FxCheck.boolean(name, `slots[${k}].report`, slot.report), progress: FxCheck.number(name, `slots[${k}].progress`, slot.progress, 0, 1) };
    });
    const next  = { slots, selected: state.selected === null ? null : FxCheck.integer(name, "selected", state.selected, 0, Math.max(0, slots.length - 1)) };
    const now   = performance.now();
    this._apply(next);
    this._retarget(now);
    this._tick(0, now);
  }

  _apply(state) {
    this.data = state;
    for (const slot of this.slots) {
      const src   = state.slots[slot.index] || null;
      slot.state  = src ? src.state : "none";
      const full  = slot.state !== "none";
      FxParts.show(slot.g, full);
      FxParts.set(slot.socket, src ? "nf lo" : "nf lo dash");
      if (!full) continue;
      const [lo, hi] = FxCheckpointFigure.HEIGHT;
      const h        = lo + (hi - lo) * src.progress;
      this.cart.put(slot.solid, slot.x, 0, slot.z, slot.z + h);
      slot.solid.sil.classList.toggle("dash", slot.state === "incompatible");
      HL.place(slot.led, this.P(slot.x, FxCheckpointFigure.CART[1], slot.z + h - 1.4));
      FxParts.set(slot.led, slot.state === "incompatible" ? "dot off" : src.report ? "dot" : "dot m");
    }
    this.rest = state.selected === null ? 0 : state.selected;
  }

  _tick(dt, now) {
    const still  = HL.reducedMotion();
    if (!still) this.clock += dt;
    const B      = FxCheckpointFigure.BAYS;
    const period = B * FxCheckpointFigure.SCAN_S + FxCheckpointFigure.REST_S;
    const t      = this.clock % period;
    const pos    = still || t > B * FxCheckpointFigure.SCAN_S ? -1 : t / FxCheckpointFigure.SCAN_S - 0.5;
    const lit    = this.chosen === null ? this.rest : this.chosen;
    const breath = still ? 0 : FxCheckpointFigure.BREATH * (0.5 - 0.5 * Math.cos((2 * Math.PI * this.clock) / FxCheckpointFigure.BREATH_S));
    let moving   = false;
    for (const slot of this.slots) {
      if (!HL.tdone(slot.lw, now)) moving = true;
      const bump = (pos < -0.9 ? 0 : FxCheckpointFigure.BUMP * Math.max(0, 1 - Math.abs(pos - slot.b))) + (slot.index === lit ? breath : 0);
      const at   = this.shift.of(0, HL.tval(slot.lw, now), bump);
      if (at === slot.at) continue;
      slot.at    = at;
      slot.g.setAttribute("transform", at);
    }
    const x      = pos < -0.9 ? null : this._bayX(0) + pos * FxCheckpointFigure.PITCH;
    const d      = x === null ? "" : HL.seg(this.P(x, FxCheckpointFigure.DEPTH + 1.5, 0), this.P(x, FxCheckpointFigure.DEPTH + 1.5, FxCheckpointFigure.LEVELS[1] + 9));
    if (d !== this.scanner.getAttribute("d")) this.scanner.setAttribute("d", d);
    return still ? moving : true;
  }

  _nearest(p) {
    let best = 0;
    let gap  = Infinity;
    for (const slot of this.slots) {
      const d = Math.hypot(slot.rest[0] - p[0], slot.rest[1] - p[1]);
      if (d >= gap) continue;
      gap  = d;
      best = slot.index;
    }
    return best;
  }

  _move(p) {
    this._choose(this._nearest(p));
  }

  _pick(e) {
    if (!e.isTrusted) return;
    const box  = this.stage.getBoundingClientRect();
    const slot = this._nearest([((e.clientX - box.left) / box.width) * 400, ((e.clientY - box.top) / box.height) * 320]);
    this._choose(slot);
    if (slot >= this.data.slots.length) return;
    this.stage.dispatchEvent(new CustomEvent("figure-pick", { bubbles: true, detail: { slot } }));
  }

  _retarget(now) {
    const lit  = this.chosen === null ? this.rest : this.chosen;
    for (const slot of this.slots) HL.tset(slot.lw, slot.index !== lit ? 0 : this.chosen === null ? this.amount : this.amount * 1.15, now, 0);
    const slot = this.slots[lit];
    this.light.set(slot.state === "none" ? slot.socket : slot.solid.sil);
    this.loop.wake();
  }
}

class FxTrainingFigure extends HairlineFigureBase {
  static NAME    = "training";
  static RANGE   = [1.5, 3, 5];
  static SCALE   = 5.5;
  static PLINTH  = [-31, -12, 31, 12];
  static N       = 24;
  static PITCH   = 2.45;
  static SLAT    = [0.9, 5.5];
  static H       = [1.2, 15];
  static NULL_H  = 0.6;
  static STEP_S  = 0.22;
  static REST_S  = 2.2;
  static PUCK    = [1.3, 1];
  static LIVE_S  = 1.2;
  static DEFAULT = { values: Array.from({ length: 24 }, (_, i) => 0.15 + 0.75 * (1 - Math.exp(-i / 7)) + 0.05 * Math.sin(i * 1.7)), best: 21, live: false };

  constructor({ stage, svg }, value) {
    super(svg, value, FxTrainingFigure.SCALE);
    this.light = new FxLight();
    this.clock = 0;
    const [x0, y0, x1, y1] = FxTrainingFigure.PLINTH;
    this._camera(this._extent(), 176);
    this._plinth(x0, y0, x1, y1, 6, 3);
    const [a, b] = FxTrainingFigure.SLAT;
    this.shape = FxParts.shape(this.P, this.front, -a, -b, a, b, 0.4, 0.25);
    this.puckShape = new FxPrism(this.P, this.front, HL.circ(FxTrainingFigure.PUCK[0], 24), HL.circ(FxTrainingFigure.PUCK[0] - 0.4, 24));
    this.slats = Array.from({ length: FxTrainingFigure.N }, (_, i) => {
      const x     = (i - (FxTrainingFigure.N - 1) / 2) * FxTrainingFigure.PITCH;
      const solid = HL.solid(this.g);
      return { i, x, solid, hw: HL.tween(FxTrainingFigure.H[0]), lw: HL.tween(0), drawn: NaN, value: null, rest: this.P(x, 0, 0)[0] };
    });
    this.dot   = HL.flatDot(this.g, this.C, 0.9, "dot");
    this.puck  = { el: HL.solid(this.g), drawn: "" };
    this._apply(FxTrainingFigure.DEFAULT, performance.now());
    this._start(stage, svg);
    this._retarget(performance.now());
  }

  _extent() {
    const [x0, y0, x1, y1] = FxTrainingFigure.PLINTH;
    const top = FxTrainingFigure.H[1] + FxTrainingFigure.RANGE[2] + 2;
    return [[x0, y0, -3], [x1, y0, -3], [x0, y1, -3], [x1, y1, -3], [x0 + 3, 0, top], [x1 - 3, 0, top]];
  }

  setState(state) {
    const name   = FxTrainingFigure.NAME;
    FxCheck.object(name, "state", state, ["values", "best", "live"]);
    FxCheck.list(name, "values", state.values, FxTrainingFigure.N);
    const values = Array.from(state.values, (v, k) => (v === null ? null : FxCheck.number(name, `values[${k}]`, v, 0, 1)));
    const now    = performance.now();
    this._apply({ values, best: state.best === null ? null : FxCheck.integer(name, "best", state.best, 0, FxTrainingFigure.N - 1), live: FxCheck.boolean(name, "live", state.live) }, now);
    this._retarget(now);
    this._tick(0, now);
  }

  _apply(state, now) {
    this.data = state;
    const [h0, h1] = FxTrainingFigure.H;
    for (const slat of this.slats) {
      const v    = state.values[slat.i];
      slat.value = v;
      HL.tset(slat.hw, v === null ? FxTrainingFigure.NULL_H : h0 + (h1 - h0) * v, now, slat.i * 18);
      FxParts.set(slat.solid.sil, v === null ? "lo dash" : "sil");
      slat.drawn = NaN;
    }
    const best = state.best;
    this.best  = best;
    FxParts.show(this.dot, best !== null);
    if (best !== null) this.slats[best].solid.g.appendChild(this.dot);
    this.last  = this.slats.reduce((last, slat) => (slat.value !== null ? slat.i : last), FxTrainingFigure.N - 1);
  }

  _top(slat, now, breath) {
    return HL.tval(slat.hw, now) * (slat.i === this.last ? breath : 1) + HL.tval(slat.lw, now);
  }

  _tick(dt, now) {
    const still  = HL.reducedMotion();
    if (!still) this.clock += dt;
    const breath = this.data.live && !still ? 1 + 0.08 * (0.5 - 0.5 * Math.cos((2 * Math.PI * this.clock) / FxTrainingFigure.LIVE_S)) : 1;
    let moving   = false;
    for (const slat of this.slats) {
      if (!HL.tdone(slat.hw, now) || !HL.tdone(slat.lw, now)) moving = true;
      const top  = this._top(slat, now, breath);
      if (Math.abs(top - slat.drawn) < 0.004) continue;
      slat.drawn = top;
      this.shape.put(slat.solid, slat.x, 0, 0, top);
      if (slat.i === this.best) HL.place(this.dot, this.P(slat.x, 0, top));
    }
    this._drawPuck(now, still, breath);
    return still ? moving : true;
  }

  _drawPuck(now, still, breath) {
    const n      = FxTrainingFigure.N;
    const period = n * FxTrainingFigure.STEP_S + FxTrainingFigure.REST_S;
    const t      = still ? period - 0.01 : this.clock % period;
    const u      = Math.min(n - 1, t / FxTrainingFigure.STEP_S);
    const i      = Math.floor(u);
    const j      = Math.min(n - 1, i + 1);
    const s      = u - i;
    const a      = this.slats[i];
    const b      = this.slats[j];
    const za     = this._top(a, now, breath);
    const zb     = this._top(b, now, breath);
    const pose   = [HL.lerp(a.x, b.x, s), 0, HL.lerp(za, zb, FxRank.smooth(s)) + 0.6 * Math.sin(Math.PI * s)];
    this.under   = s < 0.5 ? a : b;
    const key    = pose.map((v) => Math.round(v * 100)).join("|");
    if (key === this.puck.drawn) return;
    this.puck.drawn = key;
    this.puckShape.put(this.puck.el, pose[0], pose[1], pose[2], pose[2] + FxTrainingFigure.PUCK[1]);
    if (this.chosen === null) this.light.set(this.under.solid.sil);
  }

  _move(p) {
    this._choose(HairlineFigureBase.nearest(this.slats.map((slat) => slat.rest), p[0]));
  }

  _retarget(now) {
    const lit = this.chosen;
    for (const slat of this.slats) HL.tset(slat.lw, slat.i === lit ? this.amount : 0, now, 0);
    this.light.set(lit === null ? (this.under || this.slats[0]).solid.sil : this.slats[lit].solid.sil);
    this.loop.wake();
  }
}

class FxQueueFigure extends HairlineFigureBase {
  static NAME    = "queue";
  static RANGE   = [1.5, 3, 5];
  static SCALE   = 5.05;
  static PLINTH  = [-34, -13, 34, 13];
  static BELT    = [-30, 8, -3.6, 3.6, 1.4];
  static GATE_X  = 12;
  static PALLET  = [19, 31, -8, 8];
  static CRATE   = 1.6;
  static CRATE_H = 2.8;
  static PITCH   = 5.2;
  static MARKS   = 3.6;
  static SPEED   = 6;
  static LAMP_S  = 0.8;
  static STANDBY_S = 1.4;
  static CREEP   = 0.9;
  static BREATH_S = 5;
  static INCH    = 0.6;
  static DEFAULT = { running: 1, queued: 2, finished: 5, failed: 1 };

  constructor({ stage, svg }, value) {
    super(svg, value, FxQueueFigure.SCALE);
    this.light = new FxLight();
    this.clock = 0;
    const [x0, y0, x1, y1] = FxQueueFigure.PLINTH;
    this._camera(this._extent(), 168);
    this._plinth(x0, y0, x1, y1, 6, 3);
    const c    = FxQueueFigure.CRATE;
    this.crate = FxParts.shape(this.P, this.front, -c, -c, c, c, 0.5, 0.4);
    const [b0, b1, w0, w1, bh] = FxQueueFigure.BELT;
    FxParts.box(this.P, this.front, this.g, b0, w0, b1, w1, 0, bh, 1, 0.6);
    this.marks = HL.mk("path", { class: "nf lo", d: "" }, this.g);
    const [p0, p1, q0, q1] = FxQueueFigure.PALLET;
    this.depth = new FxDepth(this.g);
    const pallet = this.depth.add(p0 + q0 - 2);
    FxParts.box(this.P, this.front, pallet.group, p0, q0, p1, q1, 0, 1, 1, 0.6);
    this._buildGate();
    this.queued = Array.from({ length: 6 }, (_, k) => {
      const item = this.depth.add(0);
      return { k, item, solid: HL.solid(item.group), drawn: "" };
    });
    this.runner = { item: this.depth.add(FxQueueFigure.GATE_X), solid: null, drawn: "" };
    this.runner.solid = HL.solid(this.runner.item.group);
    this.stacks = [[24, -3.5, "sil", 8], [26.5, 4, "sil dash", 4]].map(([x, y, cls, max], k) => {
      const item  = this.depth.add(x + y);
      const crates = Array.from({ length: max }, () => {
        const solid = HL.solid(item.group);
        solid.sil.setAttribute("class", cls);
        return solid;
      });
      return { k, x, y, crates, count: -1, drawn: "" };
    });
    this._apply(FxQueueFigure.DEFAULT);
    this._start(stage, svg);
    this._retarget(performance.now());
  }

  _extent() {
    const [x0, y0, x1, y1] = FxQueueFigure.PLINTH;
    return [[x0, y0, -3], [x1, y0, -3], [x0, y1, -3], [x1, y1, -3], [FxQueueFigure.GATE_X, -7, 13], [24, -3.5, 2 + 4 * 3.1]];
  }

  _buildGate() {
    const x    = FxQueueFigure.GATE_X;
    const far  = this.depth.add(x - 8);
    FxParts.box(this.P, this.front, far.group, x - 0.9, -7.4, x + 0.9, -5.6, 0, 10.5, 0.5, 0.3);
    const near = this.depth.add(x + 8);
    FxParts.box(this.P, this.front, near.group, x - 0.9, 5.6, x + 0.9, 7.4, 0, 10.5, 0.5, 0.3);
    this.beam  = FxParts.box(this.P, this.front, near.group, x - 0.9, -7.4, x + 0.9, 7.4, 10.5, 12, 0.5, 0.3);
    this.lamp  = FxParts.led(near.group, this.P, x, 0, 12, "dot off");
  }

  setState(state) {
    const name = FxQueueFigure.NAME;
    FxCheck.object(name, "state", state, ["running", "queued", "finished", "failed"]);
    const next = {};
    for (const key of ["running", "queued", "finished", "failed"]) next[key] = FxCheck.integer(name, key, state[key], 0, Infinity);
    const now  = performance.now();
    this._apply(next);
    this._retarget(now);
    this._tick(0, now);
  }

  _apply(state) {
    this.data  = state;
    this.nQ    = Math.min(6, state.queued);
    const counts = [Math.min(8, state.finished), Math.min(4, state.failed)];
    for (const stack of this.stacks) {
      const count = counts[stack.k];
      if (count === stack.count) continue;
      stack.count = count;
      const pitch = FxQueueFigure.CRATE_H + 0.35;
      stack.crates.forEach((solid, i) => HL.put(solid, i < count ? this.crate.path(stack.x, stack.y, 1 + i * pitch, 1 + i * pitch + FxQueueFigure.CRATE_H) : FxPrism.EMPTY));
    }
    this.stacks.forEach((stack) => (stack.drawn = ""));
    this.rest = state.running > 0 ? this.runner.solid.sil : this.stacks[0].count > 0 ? this.stacks[0].crates[this.stacks[0].count - 1].sil : this.nQ > 0 ? this.queued[0].solid.sil : this.beam.sil;
  }

  _tick(dt, now) {
    const still   = HL.reducedMotion();
    if (!still) this.clock += dt;
    const running = this.data.running > 0;
    const bh      = FxQueueFigure.BELT[4];
    const travel  = still ? 0 : (this.clock * (running ? FxQueueFigure.SPEED : FxQueueFigure.CREEP)) % FxQueueFigure.MARKS;
    let marks     = "";
    for (let x = FxQueueFigure.BELT[0] + 1 + travel; x < FxQueueFigure.BELT[1] - 0.5; x += FxQueueFigure.MARKS) marks += HL.seg(this.P(x, -2.8, bh), this.P(x, 2.8, bh));
    if (marks !== this.marks.getAttribute("d")) this.marks.setAttribute("d", marks);
    const inch    = running && !still ? FxQueueFigure.INCH * (0.5 - 0.5 * Math.cos((2 * Math.PI * this.clock) / 1.1)) : 0;
    const breath  = !running && !still ? 0.05 * (0.5 - 0.5 * Math.cos((2 * Math.PI * this.clock) / FxQueueFigure.BREATH_S)) : 0;
    this.queued.forEach((crate) => {
      const shown = crate.k < this.nQ;
      const x     = FxQueueFigure.BELT[1] - 3 - crate.k * FxQueueFigure.PITCH + inch;
      const h     = FxQueueFigure.CRATE_H * (crate.k === 0 && !running ? 1 + breath * 3 : 1);
      const key   = shown ? `${Math.round(x * 100)}|${Math.round(h * 100)}` : "";
      if (key === crate.drawn) return;
      crate.drawn = key;
      HL.put(crate.solid, shown ? this.crate.path(x, 0, bh, bh + h) : FxPrism.EMPTY);
      this.depth.move(crate.item, x);
    });
    const rKey    = running ? "on" : "";
    if (rKey !== this.runner.drawn) {
      this.runner.drawn = rKey;
      HL.put(this.runner.solid, running ? this.crate.path(FxQueueFigure.GATE_X, 0, 0, FxQueueFigure.CRATE_H * 1.2) : FxPrism.EMPTY);
    }
    const lamp    = running ? (still || (this.clock / FxQueueFigure.LAMP_S) % 2 < 1 ? "dot" : "dot m") : !still && (this.clock / FxQueueFigure.STANDBY_S) % 2 < 1 ? "dot m" : "dot off";
    FxParts.set(this.lamp, lamp);
    this.light.set(this.chosen === null ? this.rest : this.chosen);
    this.depth.sort();
    return still ? false : true;
  }

  _items() {
    const items = [];
    if (this.data.running > 0) items.push({ el: this.runner.solid.sil, at: this.P(FxQueueFigure.GATE_X, 0, 2) });
    this.queued.forEach((crate) => {
      if (crate.k < this.nQ) items.push({ el: crate.solid.sil, at: this.P(FxQueueFigure.BELT[1] - 3 - crate.k * FxQueueFigure.PITCH, 0, 3) });
    });
    for (const stack of this.stacks) if (stack.count > 0) items.push({ el: stack.crates[stack.count - 1].sil, at: this.P(stack.x, stack.y, 2 + stack.count * 1.6) });
    return items;
  }

  _move(p) {
    let best = null;
    let gap  = Infinity;
    for (const item of this._items()) {
      const d = Math.hypot(item.at[0] - p[0], item.at[1] - p[1]);
      if (d >= gap) continue;
      gap  = d;
      best = item.el;
    }
    this._choose(gap < 60 ? best : null);
  }

  _retarget() {
    this.light.set(this.chosen === null ? this.rest : this.chosen);
    this.loop.wake();
  }
}

class FxServicesFigure extends HairlineFigureBase {
  static NAME    = "services";
  static RANGE   = [0.5, 1.5, 3];
  static SCALE   = 5.1;
  static PLINTH  = [-27, -18, 27, 18];
  static CONSOLE = [3, 7, 11, 13, 2.4];
  static TOWERS  = [{ key: "osrm", x: -14, y: -8 }, { key: "vroom", x: 9, y: -11 }];
  static TOWER   = 4;
  static PACKET  = 1.8;
  static BLINK_S = 1.5;
  static DEFAULT = { osrm: true, vroom: true, reachable: true };

  constructor({ stage, svg }, value) {
    super(svg, value, FxServicesFigure.SCALE);
    this.light = new FxLight();
    this.clock = 0;
    const [x0, y0, x1, y1] = FxServicesFigure.PLINTH;
    this._camera(this._extent(), 166);
    this._plinth(x0, y0, x1, y1, 6, 3);
    this.shift  = new FxShift(this.P);
    this.cables = HL.mk("g", {}, this.g);
    this.towers = FxServicesFigure.TOWERS.map((spec, k) => this._buildTower(spec, k));
    const [c0, d0, c1, d1, h] = FxServicesFigure.CONSOLE;
    this.console = FxParts.box(this.P, this.front, this.g, c0, d0, c1, d1, 0, h, 0.9, 0.6);
    this.consoleLed = FxParts.led(this.g, this.P, (c0 + c1) / 2, (d0 + d1) / 2, h, "dot");
    this.packets = this.towers.map(() => HL.flatDot(this.g, this.C, 0.9, "dot"));
    this._apply(FxServicesFigure.DEFAULT);
    this._start(stage, svg);
    this._retarget(performance.now());
  }

  _extent() {
    const [x0, y0, x1, y1] = FxServicesFigure.PLINTH;
    return [[x0, y0, -3], [x1, y0, -3], [x0, y1, -3], [x1, y1, -3], [-14, -8, 21], [9, -11, 21]];
  }

  _buildTower(spec, k) {
    const t     = FxServicesFigure.TOWER;
    const g     = HL.mk("g", {}, this.g);
    const parts = [];
    if (spec.key === "osrm") {
      parts.push(FxParts.box(this.P, this.front, g, spec.x - t, spec.y - t, spec.x + t, spec.y + t, 0, 16, 0.9, 0.6));
      let grid = "";
      for (const f of [-1 / 3, 1 / 3]) {
        grid += HL.seg(this.P(spec.x + f * 2 * t, spec.y - t + 0.8, 16), this.P(spec.x + f * 2 * t, spec.y + t - 0.8, 16));
        grid += HL.seg(this.P(spec.x - t + 0.8, spec.y + f * 2 * t, 16), this.P(spec.x + t - 0.8, spec.y + f * 2 * t, 16));
      }
      HL.mk("path", { class: "nf dash", d: grid }, g);
    } else {
      for (let s = 0; s < 3; s++) parts.push(FxParts.box(this.P, this.front, g, spec.x - t, spec.y - t, spec.x + t, spec.y + t, s * 5.4, s * 5.4 + 4.4, 0.9, 0.6));
    }
    const led   = FxParts.led(g, this.P, spec.x + t, spec.y, 13, "dot");
    const [c0, d0, c1, d1] = FxServicesFigure.CONSOLE;
    const start = [k === 0 ? c0 + 1 : c1 - 1, d0];
    const path  = [start, [start[0], spec.y + t + 5], [spec.x, spec.y + t + 5], [spec.x, spec.y + t]];
    const cable = HL.mk("path", { class: "nf", d: FxParts.line(this.P, path, 0) }, this.cables);
    const short = new FxPolyline(path);
    const cut   = short.at(1 - 4 / short.total);
    const plug  = HL.solid(this.cables);
    HL.put(plug, HL.prism(this.P, this.front, ...HL.rings(cut[0] - 1, cut[1] - 0.8, cut[0] + 1, cut[1] + 0.8, 0.4, 0.25), 0, 1.2));
    return { ...spec, k, g, parts, led, path, line: short, cable, plug, cut, up: true, lw: HL.tween(0), at: "", rest: this.P(spec.x, spec.y, 10) };
  }

  setState(state) {
    const name = FxServicesFigure.NAME;
    FxCheck.object(name, "state", state, ["osrm", "vroom", "reachable"]);
    const next = { osrm: FxCheck.boolean(name, "osrm", state.osrm), vroom: FxCheck.boolean(name, "vroom", state.vroom), reachable: FxCheck.boolean(name, "reachable", state.reachable) };
    const now  = performance.now();
    this._apply(next);
    this._retarget(now);
    this._tick(0, now);
  }

  _apply(state) {
    this.data = state;
    for (const tower of this.towers) {
      tower.up    = state.reachable && state[tower.key];
      const cut   = tower.line.total - 4;
      const pts   = tower.up || !state.reachable ? tower.path : this._prefix(tower.line, cut);
      tower.cable.setAttribute("d", FxParts.line(this.P, pts, 0));
      FxParts.set(tower.cable, tower.up ? "nf" : "nf dash");
      FxParts.show(tower.plug.g, !tower.up && state.reachable);
      for (const part of tower.parts) part.sil.classList.toggle("lo", !tower.up);
      FxParts.set(tower.led, tower.up ? "dot" : "dot off");
    }
    this.console.sil.classList.toggle("dash", !state.reachable);
    const down = this.towers.find((tower) => !tower.up);
    this.rest  = down ? down.k : 0;
  }

  _prefix(line, length) {
    const out = [line.points[0]];
    for (let k = 1; k < line.points.length; k++) {
      if (line.lengths[k] >= length) {
        out.push(line.at(length / line.total));
        return out;
      }
      out.push(line.points[k]);
    }
    return out;
  }

  _tick(dt, now) {
    const still = HL.reducedMotion();
    if (!still) this.clock += dt;
    const P2    = 2 * FxServicesFigure.PACKET;
    this.towers.forEach((tower, k) => {
      const dot = this.packets[k];
      if (!tower.up || still) {
        FxParts.show(dot, false);
        return;
      }
      const t   = (this.clock + k * FxServicesFigure.PACKET) % P2;
      const s   = t < FxServicesFigure.PACKET ? t / FxServicesFigure.PACKET : 2 - t / FxServicesFigure.PACKET;
      const [x, y] = tower.line.at(FxRank.smooth(s));
      HL.place(dot, this.P(x, y, 0.3));
      FxParts.show(dot, true);
    });
    const blink = !this.data.reachable && !still ? ((this.clock / FxServicesFigure.BLINK_S) % 2 < 1 ? "dot m" : "dot off") : this.data.reachable ? "dot" : "dot off";
    FxParts.set(this.consoleLed, blink);
    let moving  = false;
    for (const tower of this.towers) {
      if (!HL.tdone(tower.lw, now)) moving = true;
      const at = this.shift.of(0, 0, HL.tval(tower.lw, now));
      if (at === tower.at) continue;
      tower.at = at;
      tower.g.setAttribute("transform", at);
    }
    return still ? moving : true;
  }

  _move(p) {
    this._choose(HairlineFigureBase.nearest(this.towers.map((tower) => tower.rest[0]), p[0]));
  }

  _retarget(now) {
    const lit   = this.chosen === null ? this.rest : this.chosen;
    for (const tower of this.towers) HL.tset(tower.lw, tower.k !== lit ? 0 : this.chosen === null ? this.amount * 0.5 : this.amount, now, 0);
    const tower = this.towers[lit];
    this.light.set(tower.parts[tower.parts.length - 1].sil);
    this.loop.wake();
  }
}

class FxDispatchFigure extends HairlineFigureBase {
  static NAME     = "dispatch";
  static RANGE    = [0.3, 0.45, 0.65];
  static SCALE    = 5.5;
  static PLINTH   = [-23, -15, 25, 15];
  static WALL     = [-19, 17, -12, -9.5, 15];
  static DOOR     = [0, 5.6, 1.4, 10.5];
  static APRON    = [-19, 17, -9.5, -1, 1.4];
  static VAN_Y    = 3.5;
  static STACK    = [10.5, -5.5];
  static MAST     = [-15, 3];
  static VAN      = 1.35;
  static CHASE_S  = 0.5;
  static PUFF_S   = 1.6;
  static PUFF_L   = 2.2;
  static BREATHE  = 5;
  static LEAVE_MS = 900;
  static BACK_MS  = 900;
  static SHUTTLE  = [1.4, 1.1, 1.2, 1.1];
  static REACH    = [5.5, 2.2];
  static DEFAULT  = { armed: true, loads: 3, queued: false, fired: 0 };

  constructor({ stage, svg }, value) {
    super(svg, value, FxDispatchFigure.SCALE);
    this.light = new FxLight();
    this.clock = 0;
    this.fired = null;
    this.shot  = null;
    const [x0, y0, x1, y1] = FxDispatchFigure.PLINTH;
    this._camera(this._extent(), 166);
    this._plinth(x0, y0, x1, y1, 6, 3);
    const [w0, w1, wy0, wy1, wh] = FxDispatchFigure.WALL;
    FxParts.box(this.P, this.front, this.g, w0, wy0, w1, wy1, 0, wh, 0.8, 0.6);
    const [a0, a1, ay0, ay1, ah] = FxDispatchFigure.APRON;
    FxParts.box(this.P, this.front, this.g, a0, ay0, a1, ay1, 0, ah, 1, 0.7);
    const [dx, half, dz, dh] = FxDispatchFigure.DOOR;
    this.door   = new FxDoor(this.P, this.front, this.g, "y", wy1, dx, half, dz, dh);
    this.crate  = FxParts.shape(this.P, this.front, -1.5, -1.5, 1.5, 1.5, 0.5, 0.4);
    this.vanKit = new FxVan(this.P, this.front, FxDispatchFigure.VAN);
    this.depth  = new FxDepth(this.g);
    const [sx, sy] = FxDispatchFigure.STACK;
    const stack = this.depth.add(sx + sy);
    this.crates = Array.from({ length: 6 }, (_, i) => ({ i, solid: HL.solid(stack.group), x: sx + (i % 2 === 0 ? -1.7 : 1.7), z: ah + Math.floor(i / 2) * 2.9 }));
    this._buildMast();
    const waitItem = this.depth.add(dx + FxDispatchFigure.VAN_Y + 11);
    this.waiting = this.vanKit.make(waitItem.group);
    this.vanKit.dash(this.waiting, true);
    this.vanItem = this.depth.add(dx + FxDispatchFigure.VAN_Y);
    this.van    = this.vanKit.make(this.vanItem.group);
    this.puffs  = [0, 1].map(() => ({ el: HL.mk("circle", { r: 0, class: "dot", display: "none" }, this.g), born: -1e9, at: [0, 0, 0] }));
    this.puffNext = 0.4;
    this._apply(FxDispatchFigure.DEFAULT);
    this._start(stage, svg);
    this._retarget(performance.now());
  }

  _extent() {
    const [x0, y0, x1, y1] = FxDispatchFigure.PLINTH;
    return [[x0, y0, -3], [x1, y0, -3], [x0, y1, -3], [x1, y1, -3], [-19, -12, FxDispatchFigure.WALL[4] + 1], [17, -12, FxDispatchFigure.WALL[4] + 1], [...FxDispatchFigure.MAST, 15]];
  }

  _buildMast() {
    const [x, y] = FxDispatchFigure.MAST;
    const item   = this.depth.add(x + y);
    FxParts.box(this.P, this.front, item.group, x - 0.8, y - 0.8, x + 0.8, y + 0.8, 0, 13.5, 0.4, 0.25);
    FxParts.box(this.P, this.front, item.group, x - 1.4, y - 1.4, x + 1.4, y + 1.4, 0, 1, 0.5, 0.3);
    this.lamps   = [5.5, 8.8, 12.1].map((z) => FxParts.led(item.group, this.P, x + 0.8, y + 0.8, z, "dot off"));
  }

  setState(state) {
    const name = FxDispatchFigure.NAME;
    FxCheck.object(name, "state", state, ["armed", "loads", "queued", "fired"]);
    const next = { armed: FxCheck.boolean(name, "armed", state.armed), loads: FxCheck.integer(name, "loads", state.loads, 0, 6), queued: FxCheck.boolean(name, "queued", state.queued), fired: FxCheck.integer(name, "fired", state.fired, 0, Infinity) };
    const now  = performance.now();
    if (this.fired !== null && next.fired > this.fired && !HL.reducedMotion()) this.shot = { t0: now };
    this.fired = next.fired;
    this._apply(next);
    this._retarget(now);
    this._tick(0, now);
  }

  _apply(state) {
    this.data = state;
    this.crates.forEach((crate) => HL.put(crate.solid, crate.i < state.loads ? this.crate.path(crate.x, FxDispatchFigure.STACK[1], crate.z, crate.z + 2.6) : FxPrism.EMPTY));
    this.vanKit.pose(this.waiting, state.queued ? "y-" : "", FxDispatchFigure.DOOR[0], FxDispatchFigure.VAN_Y + 11, 0);
  }

  _tick(dt, now) {
    const still = HL.reducedMotion();
    if (!still) this.clock += dt;
    const armed = this.data.armed;
    const swell = still ? 0 : 0.08 * (0.5 - 0.5 * Math.cos((2 * Math.PI * this.clock) / FxDispatchFigure.BREATHE));
    this.door.draw(armed ? 0.7 : swell);
    const step  = armed && !still ? Math.floor(this.clock / FxDispatchFigure.CHASE_S) % 3 : -1;
    this.lamps.forEach((lamp, k) => FxParts.set(lamp, !armed ? "dot off" : still ? "dot m" : k === step ? "dot" : "dot off"));
    let x       = FxDispatchFigure.DOOR[0];
    let y       = FxDispatchFigure.VAN_Y;
    let heading = "y-";
    let grow    = 1;
    let busy    = false;
    if (this.shot) {
      const age = now - this.shot.t0;
      if (age < FxDispatchFigure.LEAVE_MS) {
        const s = FxRank.smooth(age / FxDispatchFigure.LEAVE_MS);
        heading = "x+";
        x      += 30 * s;
        grow    = 1 - s;
      } else if (age < FxDispatchFigure.LEAVE_MS + FxDispatchFigure.BACK_MS) {
        const s = FxRank.smooth((age - FxDispatchFigure.LEAVE_MS) / FxDispatchFigure.BACK_MS);
        y      += 9 * (1 - s);
        grow    = s;
      } else this.shot = null;
      busy      = true;
    }
    if (!this.shot && !still) y += this._shuttle();
    this.vanKit.pose(this.van, heading, x, y, 0, grow);
    this.depth.move(this.vanItem, x + y);
    if (armed && !still && !this.shot) this._puff(x, y);
    else for (const puff of this.puffs) FxParts.show(puff.el, false);
    this.light.set(this.chosen === null ? this.van.body.sil : this.chosen);
    this.depth.sort();
    return still ? busy : true;
  }

  _shuttle() {
    const [dock, out, wait, back] = FxDispatchFigure.SHUTTLE;
    const reach = FxDispatchFigure.REACH[this.data.queued ? 1 : 0];
    let t       = this.clock % (dock + out + wait + back);
    if (t < dock) return 0;
    t          -= dock;
    if (t < out) return reach * FxRank.smooth(t / out);
    t          -= out;
    if (t < wait) return reach;
    return reach * (1 - FxRank.smooth((t - wait) / back));
  }

  _puff(x, y) {
    if (this.clock >= this.puffNext) {
      this.puffNext += FxDispatchFigure.PUFF_S;
      const puff     = this.puffs[0].born <= this.puffs[1].born ? this.puffs[0] : this.puffs[1];
      puff.born      = this.clock;
      puff.at        = [x + 1.6, y + 4.6 * FxDispatchFigure.VAN, 1.2];
    }
    for (const puff of this.puffs) {
      const a = (this.clock - puff.born) / FxDispatchFigure.PUFF_L;
      if (a < 0 || a >= 1) {
        FxParts.show(puff.el, false);
        continue;
      }
      FxParts.show(puff.el, true);
      const [px, py, pz] = puff.at;
      HL.place(puff.el, this.P(px + 0.8 * a, py + 2.4 * a, pz + 4 * a));
      puff.el.setAttribute("r", String(HL.r2((0.4 + 0.55 * a) * this.C.S)));
      puff.el.setAttribute("class", a < 0.33 ? "dot" : a < 0.66 ? "dot m" : "dot off");
    }
  }

  _move(p) {
    const items = [{ el: this.van.body.sil, at: this.P(FxDispatchFigure.DOOR[0], FxDispatchFigure.VAN_Y, 3) }];
    this.crates.forEach((crate) => {
      if (crate.i < this.data.loads) items.push({ el: crate.solid.sil, at: this.P(crate.x, FxDispatchFigure.STACK[1], crate.z + 1.3) });
    });
    let best = null;
    let gap  = Infinity;
    for (const item of items) {
      const d = Math.hypot(item.at[0] - p[0], item.at[1] - p[1]);
      if (d >= gap) continue;
      gap  = d;
      best = item.el;
    }
    this._choose(gap < 70 ? best : null);
  }

  _retarget() {
    this.light.set(this.chosen === null ? this.van.body.sil : this.chosen);
    this.loop.wake();
  }
}

class FxBreakdownFigure extends HairlineFigureBase {
  static NAME    = "breakdown";
  static RANGE   = [1, 2, 3.5];
  static SCALE   = 6.3;
  static PLINTH  = [-24, -14, 24, 14];
  static ROAD    = [-22, 22, -5, 5];
  static VAN_AT  = [7, 3.2];
  static VAN     = 1.45;
  static TRI     = [-3, -11];
  static BLINK_S = 0.6;
  static KINDS   = ["backend", "missing", "failed"];
  static DEFAULT = { kind: "failed" };

  constructor({ stage, svg }, value) {
    super(svg, value, FxBreakdownFigure.SCALE);
    this.light = new FxLight();
    this.clock = 0;
    const [x0, y0, x1, y1] = FxBreakdownFigure.PLINTH;
    this._camera(this._extent(), 168);
    this._plinth(x0, y0, x1, y1, 6, 3);
    this.ground = HL.mk("g", {}, this.g);
    this.vanKit = new FxVan(this.P, this.front, FxBreakdownFigure.VAN);
    this.triangles = FxBreakdownFigure.TRI.map((x) => HL.mk("path", { class: "nf", d: this._triangle(x, 5.4) }, this.g));
    this.van    = this.vanKit.make(this.g);
    const [vx, vy] = FxBreakdownFigure.VAN_AT;
    this.vanKit.pose(this.van, "x+", vx, vy, 0.4);
    const k     = FxBreakdownFigure.VAN;
    this.bonnet = HL.solid(this.g);
    this._drawBonnet(vx + 3.2 * k, vy, k);
    this.hazards = [[-3.2, -1.5], [-3.2, 1.5], [3.2, -1.4], [3.2, 1.4]].map(([dx, dy]) => FxParts.led(this.g, this.P, vx + dx * k, vy + dy * k, 0.4 + (dx > 0 ? 3.2 : 4) * k, "dot"));
    this.rimFlat = HL.mk("ellipse", { class: "nf", rx: 0, ry: 0 }, this.g);
    this._apply(FxBreakdownFigure.DEFAULT);
    this._start(stage, svg);
    this._retarget(performance.now());
  }

  _extent() {
    const [x0, y0, x1, y1] = FxBreakdownFigure.PLINTH;
    return [[x0, y0, -3], [x1, y0, -3], [x0, y1, -3], [x1, y1, -3], [7, 3, 9], [-14, -9, 10]];
  }

  _triangle(x, y) {
    const a = this.P(x, y, 0.2);
    const b = this.P(x, y + 4.4, 0.2);
    const c = this.P(x, y + 2.2, 4);
    return HL.seg(a, b) + HL.seg(b, c) + HL.seg(c, a);
  }

  _drawBonnet(x, y, k) {
    const a     = HL.rad(35);
    const len   = 2.2 * k;
    const z0    = (FxVan.CAB_Z + FxVan.CAB[3]) * k;
    const tip   = [x + len * Math.cos(a), y, z0 + len * Math.sin(a)];
    const half  = 1.3 * k;
    const quad  = [this.P(x, y - half, z0), this.P(tip[0], y - half, tip[2]), this.P(tip[0], y + half, tip[2]), this.P(x, y + half, z0)];
    HL.put(this.bonnet, { sil: HL.poly(quad), crease: "" });
  }

  setState(state) {
    const name = FxBreakdownFigure.NAME;
    FxCheck.object(name, "state", state, ["kind"]);
    if (!FxBreakdownFigure.KINDS.includes(state.kind)) throw new Error(`${name}: kind must be one of ${FxBreakdownFigure.KINDS.join(", ")}, got ${state.kind}`);
    const now = performance.now();
    this._apply({ kind: state.kind });
    this._retarget(now);
    this._tick(0, now);
  }

  _apply(state) {
    this.data = state;
    this.ground.replaceChildren();
    const [r0, r1, w0, w1] = FxBreakdownFigure.ROAD;
    const end = state.kind === "backend" ? 12 : r1;
    FxParts.box(this.P, this.front, this.ground, r0, w0, end, w1, 0, 0.4, 1, 0.6);
    if (state.kind === "backend") HL.mk("path", { class: "nf dash", d: FxParts.flat(this.P, [[end, w0], [r1, w0], [r1, w1], [end, w1]], 0.4) }, this.ground);
    if (state.kind === "missing") {
      FxParts.box(this.P, this.front, this.ground, 15.5, -9.5, 16.5, -8.5, 0, 9, 0.3, 0.2);
      HL.mk("path", { class: "nf dash", d: HL.poly([this.P(16, -12.5, 9.2), this.P(16, -5.5, 9.2), this.P(16, -5.5, 13.4), this.P(16, -12.5, 13.4)]) }, this.ground);
    }
    const [vx, vy] = FxBreakdownFigure.VAN_AT;
    if (state.kind === "failed") {
      const c = this.P(vx - 1, vy + 4.6 * FxBreakdownFigure.VAN, 0.2);
      HL.place(this.rimFlat, c);
      this.rimFlat.setAttribute("rx", String(HL.r2(0.9 * FxBreakdownFigure.VAN * this.C.S)));
      this.rimFlat.setAttribute("ry", String(HL.r2(0.9 * FxBreakdownFigure.VAN * this.C.S * this.C.k)));
    } else {
      this.rimFlat.setAttribute("rx", "0");
      this.rimFlat.setAttribute("ry", "0");
    }
  }

  _tick(dt, now) {
    const still = HL.reducedMotion();
    if (!still) this.clock += dt;
    const phase = still ? 0 : Math.floor(this.clock / FxBreakdownFigure.BLINK_S) % 2;
    this.hazards.forEach((led, k) => FxParts.set(led, still ? "dot m" : (k < 2) === (phase === 0) ? "dot" : "dot off"));
    this.light.set(this.chosen === null ? this.van.body.sil : this.chosen);
    return !still;
  }

  _move(p) {
    const [vx, vy] = FxBreakdownFigure.VAN_AT;
    const items = [{ el: this.van.body.sil, at: this.P(vx, vy, 3) }, ...FxBreakdownFigure.TRI.map((x, k) => ({ el: this.triangles[k], at: this.P(x, 7.7, 1.4) }))];
    let best = null;
    let gap  = Infinity;
    for (const item of items) {
      const d = Math.hypot(item.at[0] - p[0], item.at[1] - p[1]);
      if (d >= gap) continue;
      gap  = d;
      best = item.el;
    }
    this._choose(best);
  }

  _retarget() {
    this.light.set(this.chosen === null ? this.van.body.sil : this.chosen);
    this.loop.wake();
  }
}

class RoutingFigures {
  static entry(Figure) {
    return { mount: (els, value) => new Figure(els, value), range: Figure.RANGE };
  }

  static CATALOG = {
    fleet:      RoutingFigures.entry(FxFleetFigure),
    recording:  RoutingFigures.entry(FxRecordingFigure),
    insert:     RoutingFigures.entry(FxInsertFigure),
    diverge:    RoutingFigures.entry(FxDivergeFigure),
    plans:      RoutingFigures.entry(FxPlansFigure),
    checkpoint: RoutingFigures.entry(FxCheckpointFigure),
    training:   RoutingFigures.entry(FxTrainingFigure),
    queue:      RoutingFigures.entry(FxQueueFigure),
    services:   RoutingFigures.entry(FxServicesFigure),
    dispatch:   RoutingFigures.entry(FxDispatchFigure),
    breakdown:  RoutingFigures.entry(FxBreakdownFigure),
  };

  static LABELS = {
    fleet:      "Vehicles lapping their routes around the depot, with the unassigned jobs waiting beside it.",
    recording:  "One film strip per agent lane, filling frame by frame as the episode records.",
    insert:     "A job moving between the unassigned tray and a vehicle route.",
    diverge:    "The model and greedy insertion leaving the same depot and ending at posts as tall as their returns, with one lamp lit per eighth of the scenarios the model wins.",
    plans:      "Two depots, the model plan on the left and the greedy insertion plan on the right, each with a van lapping its route and stopping at as many jobs as its return earns.",
    checkpoint: "Checkpoints on a rack, as tall as their training got, lit when they load and carry a report.",
    training:   "A training curve as a row of slats.",
    queue:      "Jobs on a belt through the running gate to the finished stack.",
    services:   "The console wired to the OSRM and VROOM towers.",
    dispatch:   "A van at the depot door, waiting for the launch.",
    breakdown:  "A van stopped on the shoulder with its hazard lights on.",
    terminal:   "A terminal printing a log.",
    cabinet:    "A filing cabinet of run files.",
    riffle:     "A stack of figures.",
    elevator:   "A lift carrying a sequence of launches floor by floor.",
  };
}

window.RoutingFigures = RoutingFigures;
