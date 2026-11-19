import { esc } from "../format.js";

export class Vehicles {
  static slot(vehicleId) {
    return (Number(vehicleId) % 4) + 1;
  }

  static dashed(vehicleId) {
    return Math.floor(Number(vehicleId) / 4) % 2 === 1;
  }

  static swatch(vehicleId, idle) {
    const variant = idle ? " swatch--idle" : Vehicles.dashed(vehicleId) ? " swatch--hollow" : "";
    return `<span class="swatch veh-${Vehicles.slot(vehicleId)}${variant}" title="Vehicle ${esc(vehicleId)}">${esc(vehicleId)}</span>`;
  }
}

export class Agents {
  static NAMES = ["model", "random", "nearest", "greedy_insertion", "vroom_joint"];

  static LABELS = { model: "model", random: "random", nearest: "nearest", greedy_insertion: "greedy insertion", vroom_joint: "VROOM joint" };

  static parse(agentKey) {
    const parts = agentKey.split("~");
    if (parts[0] === "model" && parts.length === 3) return { agent: "model", run: parts[1], sampled: parts[2] === "sampled" };
    return { agent: agentKey, run: null, sampled: false };
  }

  static key(spec) {
    return spec.agent === "model" ? `model~${spec.run_name}~${spec.greedy ? "greedy" : "sampled"}` : spec.agent;
  }

  static label(agentKey) {
    const parsed = Agents.parse(agentKey);
    if (parsed.agent === "model") return `model${parsed.run ? " " + parsed.run : ""}${parsed.sampled ? " (sampled)" : ""}`;
    return Agents.LABELS[parsed.agent] || agentKey;
  }

  static style(agentKey) {
    return Agents.parse(agentKey).agent;
  }

  static sequential(agentKey) {
    return Agents.parse(agentKey).agent !== "vroom_joint";
  }

  static order(agentKey) {
    return Agents.NAMES.indexOf(Agents.parse(agentKey).agent);
  }

  static sort(keys) {
    return [...keys].sort((a, b) => Agents.order(a) - Agents.order(b) || a.localeCompare(b));
  }

  static chip(agentKey) {
    return `<span class="lanekey lanekey--${Agents.style(agentKey)}"><i></i>${esc(Agents.label(agentKey))}</span>`;
  }
}

export class Sources {
  static text(source) {
    if (source.kind === "seed") return `Scenario sampled from seed ${source.seed}`;
    if (source.kind === "evaluation") return `Scenario ${source.index} of the ${source.run} report at seed ${source.report_seed}`;
    return source.name ? `Lab scenario ${source.name}` : "Lab scenario";
  }

  static short(source, withRun = false) {
    if (source.kind === "seed") return `seed ${source.seed}`;
    if (source.kind === "evaluation") return withRun ? `${source.run}, scenario ${source.index}` : `report ${source.report_seed}, scenario ${source.index}`;
    return source.name ? `Lab, ${source.name}` : "Lab scenario";
  }
}
