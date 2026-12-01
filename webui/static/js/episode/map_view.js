import { el, esc, fmtDur, fmtMin, icon, Store } from "../format.js";
import { tooltip, Tooltip } from "../ui/tooltip.js";
import { BuildingsLayer } from "./buildings_layer.js";
import { Vehicles } from "./encoding.js";
import { Polyline } from "./trace_model.js";

const PANES  = { reference: 440, routes: 450, stops: 600, vehicles: 620, depot: 630, labels: 640 };
const CENTER = [-23.55, -46.63];

export class MapView {
  static CONTROLS = {
    fit: { label: "Fit the scenario", iconName: "fit", key: "F", detail: "Zoom to the depot, the vehicles and every job." },
    follow: { label: "Follow", iconName: "follow", detail: "Pan to the current job when it is off screen. Never zooms. Paused during playback." },
    buildings: { label: "Buildings", iconName: "buildings", key: "B", detail: "" },
    reference: { label: "Reference plan", iconName: "ghost", key: "G", detail: "The VROOM joint plan of the same scenario, as thin dashed lines under the routes." },
    legend: { label: "Legend", iconName: "legend", key: "L", detail: "What each line and marker on the map stands for." },
  };

  constructor(container, { onSelect, onIsolate, onMapClick, onDrag, onToggle, controls } = {}) {
    this.onSelect       = onSelect || (() => {});
    this.onIsolate      = onIsolate || (() => {});
    this.onMapClick     = onMapClick || null;
    this.onDrag         = onDrag || null;
    this.onToggle       = onToggle || (() => {});
    this.scene          = null;
    this.isolated       = null;
    this.playing        = false;
    this.fitted         = false;
    this.cover          = 0;
    this.editable       = false;
    this.byVehicle      = new Map();
    this.jobMarkers     = new Map();
    this.vehicleMarkers = new Map();
    this.toggles        = { follow: Store.read("map.follow", true), reference: Store.read("map.reference", false) };
    this.available      = { reference: false };

    this.root = el(`
      <div class="map">
        <div class="map__canvas"></div>
        <div class="map__controls" role="toolbar" aria-label="Map controls" aria-orientation="vertical"></div>
        <div class="map__legend glass" hidden></div>
      </div>`);
    container.appendChild(this.root);
    this.controlsNode = this.root.querySelector(".map__controls");
    this.legendNode   = this.root.querySelector(".map__legend");
    this.controlSet   = [...(controls || ["fit", "follow", "buildings", "reference"]), "legend"];

    this.map = L.map(this.root.querySelector(".map__canvas"), { zoomControl: false, attributionControl: true, zoomSnap: 1, maxZoom: 19 }).setView(CENTER, 11);
    this.map.attributionControl.setPrefix(false);
    L.control.zoom({ position: "bottomright" }).addTo(this.map);
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", { maxZoom: 19, attribution: "(c) OpenStreetMap contributors" }).addTo(this.map);

    for (const [name, zIndex] of Object.entries(PANES)) this.map.createPane(name).style.zIndex = zIndex;
    this.map.getPane("labels").style.pointerEvents = "none";

    this.groups = {};
    for (const name of ["reference", "routes", "chevrons", "stops", "vehicles", "depot", "labels"]) this.groups[name] = L.layerGroup().addTo(this.map);

    this.buildings  = new BuildingsLayer(this.map, () => this.renderControls());
    this.legendOpen = Store.read("map.legend", false);

    this.map.on("zoomend", () => {
      this.root.classList.toggle("is-near", this.buildings.near);
      this.drawChevrons();
    });
    this.map.on("click", (event) => {
      if (this.onMapClick) this.onMapClick([Number(event.latlng.lng.toFixed(6)), Number(event.latlng.lat.toFixed(6))]);
    });
    this.controlsNode.addEventListener("click", (event) => this.onControl(event));

    this.observer = new ResizeObserver(() => {
      if (this.root.clientWidth && this.root.clientHeight) this.map.invalidateSize({ animate: false });
    });
    this.observer.observe(this.root);
    this.renderControls();
    this.renderLegend();
  }

  destroy() {
    this.observer.disconnect();
    this.map.remove();
  }

  setEditable(editable) {
    this.editable = editable;
  }

  setCursor(mode) {
    this.root.dataset.cursor = mode || "";
  }

  renderControls() {
    if (!this.buildings) return;
    this.controlsNode.innerHTML = this.controlSet.map((name) => {
      const def      = MapView.CONTROLS[name];
      const label    = name === "buildings" ? this.buildings.label : def.label;
      const detail   = name === "buildings" ? this.buildings.detail : name === "reference" && !this.available.reference ? "Needs a recorded VROOM joint plan of this scenario." : def.detail;
      const pressed  = name === "follow" ? this.toggles.follow : name === "reference" ? this.toggles.reference && this.available.reference : name === "buildings" ? this.buildings.enabled : name === "legend" ? this.legendOpen : undefined;
      const disabled = name === "reference" && !this.available.reference;
      const hint     = `${detail}${def.key ? ` Key ${def.key}.` : ""}`;
      return `<button type="button" class="tbtn map__tool" data-control="${name}"${pressed === undefined ? "" : ` aria-pressed="${pressed}"`}${disabled ? ' aria-disabled="true"' : ""} aria-label="${esc(label)}" data-hint-title="${esc(label)}" data-hint="${esc(hint)}">${icon(def.iconName)}</button>`;
    }).join("");
  }

  setAvailable(available) {
    Object.assign(this.available, available);
    this.renderControls();
  }

  renderLegend() {
    const stop = (classes, text) => `<span class="mk-stop ${classes}">${text}</span>`;
    const rows = [
      [`<span class="lg-line veh-1"></span>`, "route on roads, colour by vehicle"],
      [`<span class="lg-line lg-line--dashed veh-1"></span>`, "vehicles 4 to 7, same hues, dashed"],
      [`<span class="mk-vehicle veh-1"><svg viewBox="0 0 26 26"><path d="M13 2l10 7.5-3.8 12H6.8L3 9.5z"/><text x="13" y="17.5" text-anchor="middle">0</text></svg></span>`, "vehicle start, numbered by id"],
      [`<span class="mk-depot"></span>`, "depot, where every route ends"],
      [`<span class="mk-drop veh-1"></span>`, "bikes a route delivers to the depot"],
      [stop("veh-1", "3"), "assigned job, numbered by job id"],
      [stop("is-current veh-1", "4"), "current job of the step"],
      [stop("is-pending", "5"), "job not yet presented"],
      [stop("is-unassigned", "6"), "job that did not fit"],
      [`<span class="lg-line lg-line--reference"></span>`, "reference plan, VROOM joint"],
    ];
    this.legendNode.hidden    = !this.legendOpen;
    this.legendNode.innerHTML = this.legendOpen ? rows.map(([mark, text]) => `<div class="lg-row"><span class="lg-mark">${mark}</span><span>${text}</span></div>`).join("") : "";
  }

  toggleLegend() {
    this.legendOpen = !this.legendOpen;
    Store.write("map.legend", this.legendOpen);
    this.renderLegend();
    this.renderControls();
  }

  latLng(lonLat) {
    return [lonLat[1], lonLat[0]];
  }

  marker(lonLat, html, size, pane, options = {}) {
    return L.marker(this.latLng(lonLat), {
      icon: L.divIcon({ className: "mk", html, iconSize: [size, size], iconAnchor: [size / 2, size / 2] }),
      pane,
      interactive: options.interactive !== false,
      draggable: Boolean(options.draggable),
      keyboard: false,
      zIndexOffset: options.z || 0,
    });
  }

  bindTip(marker, describe) {
    marker.on("mouseover", (event) => tooltip.show(describe(), event.originalEvent.clientX, event.originalEvent.clientY));
    marker.on("mousemove", (event) => tooltip.move(event.originalEvent.clientX, event.originalEvent.clientY));
    marker.on("mouseout", () => tooltip.hide());
  }

  bindDrag(marker, kind, id) {
    marker.on("dragstart", () => {
      tooltip.hide();
      HairlineFigureBase.busy(true);
    });
    marker.on("dragend", () => {
      HairlineFigureBase.busy(false);
      const position = marker.getLatLng();
      this.onDrag(kind, id, [Number(position.lng.toFixed(6)), Number(position.lat.toFixed(6))]);
    });
  }

  track(vehicleId) {
    if (!this.byVehicle.has(vehicleId)) this.byVehicle.set(vehicleId, { lines: [], markers: [], chevrons: [], line: null });
    return this.byVehicle.get(vehicleId);
  }

  drawRoutes() {
    for (const route of this.scene.routes) {
      const id   = route.vehicle_id;
      const path = Polyline.path(route);
      if (path.length < 2) continue;
      const casing = L.polyline(path, { pane: "routes", className: "route-casing", weight: 7, interactive: true, bubblingMouseEvents: false });
      const line   = L.polyline(path, { pane: "routes", className: `route-line veh-${Vehicles.slot(id)}${Vehicles.dashed(id) ? " is-dashed" : ""}`, weight: 3, interactive: false });
      casing.on("click", () => this.onIsolate(id));
      casing.addTo(this.groups.routes);
      line.addTo(this.groups.routes);
      this.track(id).lines.push(casing, line);
      this.track(id).line = line;
    }
  }

  visits() {
    const visits = new Map();
    for (const route of this.scene.routes) {
      let order = 0;
      for (const stop of route.stops) {
        if (stop.kind !== "pickup") continue;
        order += 1;
        visits.set(stop.job_id, { route, stop, order });
      }
    }
    return visits;
  }

  jobTip(job, visit, status) {
    const rows = [["state", visit ? "assigned" : status], ["service", `${fmtMin(job.service)} min`]];
    if (visit) rows.push(["vehicle", visit.route.vehicle_id], ["visit order", visit.order], ["arrival", `${fmtDur(visit.stop.arrival)} h:mm`], ["load after pickup", `${visit.stop.load} bikes`]);
    return Tooltip.rows(`Job ${job.id}`, rows);
  }

  drawDrops(route) {
    const deliveries = route.stops.filter((stop) => stop.kind === "delivery").length;
    if (!deliveries) return;
    const angle  = (route.vehicle_id % 8) * (Math.PI / 4) - Math.PI / 2;
    const marker = L.marker(this.latLng(this.scene.depot), {
      icon: L.divIcon({ className: "mk", html: `<span class="mk-drop veh-${Vehicles.slot(route.vehicle_id)}"></span>`, iconSize: [10, 10], iconAnchor: [5 - Math.cos(angle) * 15, 5 - Math.sin(angle) * 15] }),
      pane: "stops",
      keyboard: false,
    });
    this.bindTip(marker, () => Tooltip.rows(`Vehicle ${route.vehicle_id}`, [["bikes delivered to the depot", deliveries]]));
    marker.addTo(this.groups.stops);
    this.track(route.vehicle_id).markers.push(marker);
  }

  drawJobs() {
    const visits = this.visits();
    for (const job of this.scene.jobs) {
      const visit   = visits.get(job.id) || null;
      const status  = this.scene.status(job.id);
      const classes = visit ? `veh-${Vehicles.slot(visit.route.vehicle_id)}${Vehicles.dashed(visit.route.vehicle_id) ? " is-hollow" : ""}` : status === "unassigned" ? "is-unassigned" : "is-pending";
      const html    = `<span class="mk-stop ${classes}" data-job="${job.id}">${job.id}</span>`;
      const marker  = this.marker(job.location, html, 26, "stops", { draggable: this.editable, z: visit ? 0 : 100 });
      this.bindTip(marker, () => this.jobTip(job, visit, status));
      marker.on("click", () => this.onSelect({ kind: "job", id: job.id }));
      if (this.editable) this.bindDrag(marker, "job", job.id);
      marker.addTo(this.groups.stops);
      if (visit) this.track(visit.route.vehicle_id).markers.push(marker);
      this.jobMarkers.set(job.id, marker);
    }
    for (const route of this.scene.routes) this.drawDrops(route);
  }

  drawVehicles() {
    for (const vehicle of this.scene.vehicles) {
      const id      = vehicle.id;
      const route   = this.scene.routes.find((entry) => entry.vehicle_id === id) || null;
      const idle    = this.scene.routes.length > 0 && !route;
      const classes = `mk-vehicle veh-${Vehicles.slot(id)}${idle ? " is-idle" : ""}${Vehicles.dashed(id) ? " is-hollow" : ""}`;
      const html    = `<span class="${classes}" data-vehicle="${id}"><svg viewBox="0 0 26 26"><path d="M13 2l10 7.5-3.8 12H6.8L3 9.5z"/><text x="13" y="17.5" text-anchor="middle">${id}</text></svg></span>`;
      const marker  = this.marker(vehicle.start, html, 26, "vehicles", { draggable: this.editable });
      this.bindTip(marker, () => Tooltip.rows(`Vehicle ${id}`, [
        ["capacity", `${vehicle.capacity} bikes`],
        ["jobs", route ? route.stops.filter((stop) => stop.kind === "pickup").length : 0],
        route ? ["travel", `${fmtDur(route.cost)} h:mm`] : null,
        route ? ["back at the depot", `${fmtDur(route.finish)} h:mm`] : null,
      ]));
      marker.on("click", () => {
        this.onSelect({ kind: "vehicle", id });
        this.onIsolate(id);
      });
      if (this.editable) this.bindDrag(marker, "vehicle", id);
      marker.addTo(this.groups.vehicles);
      this.track(id).markers.push(marker);
      this.vehicleMarkers.set(id, marker);
    }
  }

  drawDepot() {
    const marker = this.marker(this.scene.depot, `<span class="mk-depot"></span>`, 16, "depot", { draggable: this.editable });
    this.bindTip(marker, () => Tooltip.rows("Depot", [["role", "every bike is delivered here and every route ends here"]]));
    if (this.editable) this.bindDrag(marker, "depot", null);
    marker.addTo(this.groups.depot);
  }

  drawReference() {
    this.groups.reference.clearLayers();
    if (!this.scene || !this.scene.reference || !this.toggles.reference || !this.available.reference) return;
    for (const route of this.scene.reference) {
      const path = Polyline.path(route);
      if (path.length > 1) L.polyline(path, { pane: "reference", className: "route-reference", weight: 3, interactive: false }).addTo(this.groups.reference);
    }
  }

  label(lonLat, text, tone) {
    L.marker(this.latLng(lonLat), {
      icon: L.divIcon({ className: "mk", html: `<span class="mk-label${tone ? ` mk-label--${tone}` : ""}">${esc(text)}</span>`, iconSize: [0, 0], iconAnchor: [0, 0] }),
      pane: "labels",
      interactive: false,
      keyboard: false,
    }).addTo(this.groups.labels);
  }

  pulse(marker) {
    const node = marker.getElement();
    if (!node) return;
    const inner = node.firstElementChild;
    inner.classList.remove("is-pulse");
    void inner.offsetWidth;
    inner.classList.add("is-pulse");
  }

  follow(latLng) {
    if (!this.toggles.follow || this.playing || !this.controlSet.includes("follow")) return;
    if (this.map.getBounds().pad(-0.08).contains(latLng)) return;
    this.buildings.suspend();
    this.map.panTo(latLng, { animate: true, duration: 0.3 });
  }

  drawCurrent() {
    const current = this.scene.current;
    if (!current) return;
    const marker = this.jobMarkers.get(current.jobId);
    const job    = this.scene.jobs[current.jobId];
    if (!marker || !job) return;
    const node = marker.getElement();
    if (node) node.firstElementChild.classList.add("is-current");
    marker.setZIndexOffset(400);
    this.label(job.location, current.fitted ? `job ${current.jobId} to vehicle ${current.vehicleId}` : `job ${current.jobId} does not fit vehicle ${current.vehicleId}`, current.fitted ? null : "unfit");
    if (current.track) {
      const track = this.byVehicle.get(current.vehicleId);
      if (track && track.line) track.line.setStyle({ weight: 5 });
    }
    if (current.animate) {
      this.pulse(marker);
      this.follow(marker.getLatLng());
    }
  }

  applyIsolation() {
    for (const [id, track] of this.byVehicle) {
      const dim = this.isolated !== null && id !== this.isolated;
      for (const line of track.lines) {
        const node = line.getElement();
        if (node) node.classList.toggle("is-dim", dim);
      }
      for (const marker of [...track.markers, ...track.chevrons]) {
        const node = marker.getElement();
        if (node) node.classList.toggle("is-dim", dim);
      }
    }
  }

  drawChevrons() {
    this.groups.chevrons.clearLayers();
    for (const track of this.byVehicle.values()) track.chevrons = [];
    if (!this.scene) return;
    const spacing = 120;
    for (const route of this.scene.routes) {
      const path = Polyline.path(route);
      if (path.length < 2) continue;
      const slot    = Vehicles.slot(route.vehicle_id);
      let travelled = spacing / 2;
      let previous  = this.map.latLngToLayerPoint(path[0]);
      let placed    = 0;
      for (let index = 1; index < path.length && placed < 60; index += 1) {
        const point  = this.map.latLngToLayerPoint(path[index]);
        const length = previous.distanceTo(point);
        while (travelled <= length && length > 0 && placed < 60) {
          const share   = travelled / length;
          const at      = this.map.layerPointToLatLng([previous.x + (point.x - previous.x) * share, previous.y + (point.y - previous.y) * share]);
          const angle   = (Math.atan2(point.y - previous.y, point.x - previous.x) * 180) / Math.PI;
          const chevron = L.marker(at, {
            icon: L.divIcon({ className: "mk", html: `<svg class="mk-chevron veh-${slot}" viewBox="0 0 12 12" style="transform:rotate(${angle.toFixed(0)}deg)"><path d="M2.5 1.5L10 6l-7.5 4.5z"/></svg>`, iconSize: [12, 12], iconAnchor: [6, 6] }),
            pane: "routes",
            interactive: false,
            keyboard: false,
          });
          chevron.addTo(this.groups.chevrons);
          this.track(route.vehicle_id).chevrons.push(chevron);
          travelled += spacing;
          placed += 1;
        }
        travelled -= length;
        previous = point;
      }
    }
    this.applyIsolation();
  }

  isolate(vehicleId) {
    this.isolated = vehicleId;
    this.applyIsolation();
  }

  highlight(target) {
    for (const node of this.root.querySelectorAll(".is-hot")) node.classList.remove("is-hot");
    if (!target) return;
    if (target.jobId !== undefined && target.jobId !== null && this.jobMarkers.has(target.jobId)) {
      const node = this.jobMarkers.get(target.jobId).getElement();
      if (node) node.firstElementChild.classList.add("is-hot");
    }
    if (target.vehicleId !== undefined && target.vehicleId !== null) {
      const track = this.byVehicle.get(target.vehicleId);
      if (track && track.line && track.line.getElement()) track.line.getElement().classList.add("is-hot");
      const marker = this.vehicleMarkers.get(target.vehicleId);
      if (marker && marker.getElement()) marker.getElement().firstElementChild.classList.add("is-hot");
    }
  }

  bounds() {
    if (!this.scene) return null;
    const points = [this.latLng(this.scene.depot)];
    for (const vehicle of this.scene.vehicles) points.push(this.latLng(vehicle.start));
    for (const job of this.scene.jobs) points.push(this.latLng(job.location));
    for (const route of this.scene.routes) {
      const path   = Polyline.path(route);
      const stride = Math.max(1, Math.floor(path.length / 60));
      for (let index = 0; index < path.length; index += stride) points.push(path[index]);
    }
    return L.latLngBounds(points);
  }

  fit(animate) {
    const bounds = this.bounds();
    if (!bounds) return;
    this.map.invalidateSize({ animate: false });
    if (this.map.getSize().y < 50) return;
    this.buildings.suspend();
    const size  = this.map.getSize();
    const right = 64 + (this.legendOpen && size.x > 900 ? this.legendNode.offsetWidth + 8 : 0);
    this.map.fitBounds(bounds, { paddingTopLeft: [40, 56], paddingBottomRight: [right, this.cover ? this.cover + 12 : 40], maxZoom: 16, animate: Boolean(animate) });
    this.fitted = true;
  }

  control(name) {
    if (!this.controlSet.includes(name)) return;
    if (name === "legend") {
      this.toggleLegend();
      return;
    }
    if (name === "fit") this.fit(true);
    else if (name === "buildings") this.buildings.toggle();
    else {
      if (name === "reference" && !this.available.reference) return;
      this.toggles[name] = !this.toggles[name];
      Store.write(`map.${name}`, this.toggles[name]);
      if (name === "reference") this.drawReference();
      this.onToggle(name, this.toggles[name]);
    }
    this.renderControls();
  }

  onControl(event) {
    const button = event.target.closest("button[data-control]");
    if (!button || button.getAttribute("aria-disabled") === "true") return;
    this.control(button.dataset.control);
  }

  setScene(scene) {
    this.scene = scene;
    for (const group of Object.values(this.groups)) group.clearLayers();
    this.byVehicle.clear();
    this.jobMarkers.clear();
    this.vehicleMarkers.clear();
    tooltip.hide();
    if (!scene) return;

    this.drawRoutes();
    this.drawJobs();
    this.drawVehicles();
    this.drawDepot();
    this.drawChevrons();
    this.drawReference();
    this.drawCurrent();
    this.applyIsolation();
    if (!this.fitted) this.fit(false);
  }

  setCover(bottom) {
    if (bottom === this.cover) return;
    this.cover = bottom;
    if (this.fitted) this.fit(false);
  }

  resetFit() {
    this.fitted = false;
  }

  view() {
    return { center: this.map.getCenter(), zoom: this.map.getZoom() };
  }

  setView(view) {
    this.fitted = true;
    this.map.setView(view.center, view.zoom, { animate: false });
  }
}
