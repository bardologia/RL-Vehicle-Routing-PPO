import { Router } from "../router.js";

export class Links {
  static PANELS = { model_vs_random: "agents", model_vs_greedy: "agents", unassigned: "agents", sample_size: "scenarios", critic: "decisions", confidence: "decisions", collapse: "decisions" };

  static diagnose(run, seed, panel) {
    return Router.build(["diagnose", run, seed], panel ? { panel } : {});
  }

  static episode(run, seed, index, laneKey) {
    return Router.build(["episode", "report", run, seed, index, laneKey]);
  }

  static runs(run, section) {
    return Router.build(["runs", run, section || "summary"]);
  }

  static evaluate(run) {
    return Router.build(["launch", "evaluate"], { "io.run_name": run });
  }

  static infer(run) {
    return Router.build(["launch", "infer"], { "io.run_name": run });
  }

  static evidence(entry, findingId) {
    const panel = Links.PANELS[findingId];
    if (!panel || !entry.hash.startsWith("#/diagnose/") || entry.hash.includes("?")) return entry.hash;
    return `${entry.hash}?panel=${panel}`;
  }
}
