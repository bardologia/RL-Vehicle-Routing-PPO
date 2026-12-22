"""Declarative layout of the web UI launch forms, and its expansion into panels.

Holds the single source of truth for how each script's resolved configuration is
presented: which fields are essentials, how they group into sections and panels,
which widget renders each one, and which configuration sections an entry point
does not read. Every routing entry reads the one shared configuration, so a
layout names the sections it hides instead of showing all of them. Validation
refuses any layout that names an unknown field, claims one twice, or leaves a
field of a shown section unclaimed, so a new configuration field fails loudly
until a layout places it.
"""

from __future__ import annotations

import copy
from collections     import Counter
from collections.abc import Mapping, MutableMapping, Sequence, Set as AbstractSet
from dataclasses     import dataclass, field


class LayoutError(Exception):
    """Raised when a launch layout does not match the script's resolved config."""


@dataclass(frozen=True)
class WidgetSpecs:
    """Reusable input widget definitions attached to launch form fields.

    Attributes:
        num_updates  : Numeric widget spec for `training.num_updates`.
        num_episodes : Numeric widget spec for `training.episodes_per_update`.
        num_batch    : Numeric widget spec for `training.minibatch_size`.
        num_epochs   : Numeric widget spec for `training.num_epochs`.
        num_eval     : Numeric widget spec for `evaluation.episodes`.
        num_seed     : Numeric widget spec for random seeds.
        num_workers  : Numeric widget spec for parallel worker counts.
        num_lr       : Logarithmic numeric widget spec for learning rates.
        ch_device    : Choice widget spec for compute device selection.
        pick_run     : Optional run-picker widget spec.
        need_run     : Required run-picker widget spec.
    """

    num_updates  : dict[str, object] = field(default_factory=lambda: {"kind": "number", "int": True, "min": 1, "max": 10000, "presets": [10, 30, 80, 160]})
    num_episodes : dict[str, object] = field(default_factory=lambda: {"kind": "number", "int": True, "min": 1, "max": 100000, "presets": [16, 32, 64, 128]})
    num_batch    : dict[str, object] = field(default_factory=lambda: {"kind": "number", "int": True, "min": 1, "max": 4096, "presets": [32, 64, 128, 256]})
    num_epochs   : dict[str, object] = field(default_factory=lambda: {"kind": "number", "int": True, "min": 1, "max": 100, "presets": [1, 4, 10, 20]})
    num_eval     : dict[str, object] = field(default_factory=lambda: {"kind": "number", "int": True, "min": 2, "max": 100000, "presets": [30, 100, 200, 1000]})
    num_seed     : dict[str, object] = field(default_factory=lambda: {"kind": "number", "int": True, "min": 0, "max": 2147483647, "presets": [0, 42, 1000000, 2000000]})
    num_workers  : dict[str, object] = field(default_factory=lambda: {"kind": "number", "int": True, "min": 1, "max": 64, "presets": [1, 4, 8, 12]})
    num_lr       : dict[str, object] = field(default_factory=lambda: {"kind": "number", "log": True, "min": 1e-7, "max": 1e-1, "presets": [1e-4, 3e-4, 6e-4, 1e-3]})
    ch_device    : dict[str, object] = field(default_factory=lambda: {"kind": "choice", "options": ["cuda", "cpu"]})
    pick_run     : dict[str, object] = field(default_factory=lambda: {"kind": "run"})
    need_run     : dict[str, object] = field(default_factory=lambda: {"kind": "run", "required": True})


def _build_field_groups(widgets: WidgetSpecs) -> dict[str, object]:
    """Constructs the shared field groups and reusable section templates."""
    group_run      = {"title": "Run", "fields": ["io.runs_dir", "io.logdir", "io.checkpoint_filename"]}
    group_services = {"title": "Services", "fields": ["service.vroom_url", "service.osrm_url", "service.solve_cache_limit"]}
    group_area     = {"title": "Area and shift", "fields": ["env.center", "env.radius", "env.depot_radius", "env.depot_service", "env.shift_seconds"]}
    group_fleet    = {"title": "Fleet", "fields": ["env.vehicles_min", "env.vehicles_max", "env.capacity_min", "env.capacity_max"]}
    group_jobs     = {"title": "Jobs", "fields": ["env.jobs_min", "env.jobs_max", "env.service_min", "env.service_max"]}
    group_sampler  = {"title": "Sampler", "fields": [{"path": "env.scenario_seed", "widget": widgets.num_seed}]}
    group_reward   = {"title": "Reward", "fields": ["reward.cost_scale_seconds", "reward.unassigned_penalty"]}
    group_arch     = {"title": "Architecture", "fields": ["model.gnn_num_layers", "model.policy_gnn_hidden_channels", "model.policy_embedding_dim", "model.context_embedding_dim", "model.policy_actor_hidden_1", "model.policy_actor_hidden_2", "model.value_critic_hidden_1", "model.value_critic_hidden_2"]}
    group_monitor  = {"title": "Resource monitor", "fields": ["monitor.enabled", "monitor.poll_interval_sec", "monitor.log_to_tensorboard", "monitor.warn_ram_pct", "monitor.warn_vram_pct", "monitor.warn_swap_pct", "monitor.warn_shm_pct", "monitor.warn_cooldown_sec"]}
    group_lr       = {"title": "Learning rates", "fields": [{"path": "lr.lr_vehicle_actor", "widget": widgets.num_lr}, {"path": "lr.lr_critic", "widget": widgets.num_lr}, {"path": "lr.lr_embedding", "widget": widgets.num_lr}, {"path": "lr.lr_min", "widget": widgets.num_lr}, "lr.lr_warmup_fraction"]}
    group_entropy  = {"title": "Entropy", "fields": ["entropy.entropy_start", "entropy.entropy_end", "entropy.entropy_anneal_fraction"]}
    group_ppo      = {"title": "PPO", "fields": ["ppo.gamma", "ppo.gae_lambda", "ppo.clip_ratio", "ppo.value_loss_coef", "ppo.gradient_clip_max_norm", "ppo.kl_divergence_threshold"]}

    return {
        "group_run"        : group_run,
        "group_area"       : group_area,
        "group_fleet"      : group_fleet,
        "group_jobs"       : group_jobs,
        "group_arch"       : group_arch,
        "group_monitor"    : group_monitor,
        "group_lr"         : group_lr,
        "group_entropy"    : group_entropy,
        "group_ppo"        : group_ppo,
        "ppo_unused"       : ["ppo.gae_lambda", "ppo.clip_ratio", "ppo.value_loss_coef", "ppo.gradient_clip_max_norm", "ppo.kl_divergence_threshold"],
        "training_unused"  : ["training.device", "training.minibatch_size", "training.num_epochs", "training.workers"],
        "scenario_section" : {"key": "scenarios", "title": "Scenarios", "panels": [{"kind": "fields", "groups": [group_area, group_fleet, group_jobs, group_sampler]}]},
        "reward_section"   : {"key": "reward", "title": "Reward", "panels": [{"kind": "fields", "groups": [group_reward]}]},
        "services_section" : {"key": "services", "title": "Services", "panels": [{"kind": "fields", "groups": [group_services]}]},
        "loaded_run"       : {"key": "run", "title": "Run", "panels": [{"kind": "fields", "groups": [group_run]}, {"kind": "hidden", "fields": ["io.resume_from_run"]}]},
    }


def _build_train_layout(widgets: WidgetSpecs, g: Mapping[str, object]) -> dict[str, object]:
    """Builds the declared launch form layout for the train entry point."""
    return {
        "essentials"      : ["io.run_name", {"path": "training.num_updates", "widget": widgets.num_updates}, {"path": "io.resume_from_run", "widget": widgets.pick_run}],
        "sections"        : [
            {"key": "run", "title": "Run", "panels": [{"kind": "fields", "groups": [g["group_run"]]}]},
            {"key": "training", "title": "Training", "panels": [{"kind": "fields", "groups": [
                {"title": "Loop", "fields": [{"path": "training.episodes_per_update", "widget": widgets.num_episodes}, {"path": "training.minibatch_size", "widget": widgets.num_batch}, {"path": "training.num_epochs", "widget": widgets.num_epochs}]},
                {"title": "Compute", "fields": [{"path": "training.device", "widget": widgets.ch_device}, {"path": "training.workers", "widget": widgets.num_workers}]},
            ]}]},
            {"key": "optimisation", "title": "Optimisation", "panels": [{"kind": "fields", "groups": [g["group_lr"], g["group_entropy"], g["group_ppo"]]}]},
            g["scenario_section"],
            g["reward_section"],
            {"key": "model", "title": "Model", "panels": [{"kind": "fields", "groups": [g["group_arch"]]}]},
            {"key": "monitoring", "title": "Monitoring", "panels": [{"kind": "fields", "groups": [g["group_monitor"]]}]},
            g["services_section"],
        ],
        "hidden_sections" : ["evaluation", "inference"],
    }


def _build_layouts(widgets: WidgetSpecs) -> dict[str, dict[str, object]]:
    """Constructs the per-script launch form layout dictionary from shared widgets."""
    g = _build_field_groups(widgets)

    return {
        "train"    : _build_train_layout(widgets, g),
        "evaluate" : {
            "essentials"      : [{"path": "io.run_name", "widget": widgets.need_run}, {"path": "evaluation.episodes", "widget": widgets.num_eval}],
            "sections"        : [
                g["loaded_run"],
                {"key": "evaluation", "title": "Evaluation", "panels": [{"kind": "fields", "groups": [
                    {"title": "Held-out set", "fields": [{"path": "evaluation.seed", "widget": widgets.num_seed}, "evaluation.greedy", {"path": "evaluation.workers", "widget": widgets.num_workers}]},
                    {"title": "Training band", "fields": [{"path": "training.num_updates", "widget": widgets.num_updates}, {"path": "training.episodes_per_update", "widget": widgets.num_episodes}]},
                    {"title": "Critic", "fields": ["ppo.gamma"]},
                ]}, {"kind": "hidden", "fields": g["training_unused"] + g["ppo_unused"]}]},
                g["scenario_section"],
                g["reward_section"],
                g["services_section"],
            ],
            "hidden_sections" : ["lr", "entropy", "model", "inference", "monitor"],
        },
        "infer"    : {
            "essentials"      : [{"path": "io.run_name", "widget": widgets.need_run}, {"path": "inference.seed", "widget": widgets.num_seed}],
            "sections"        : [
                g["loaded_run"],
                {"key": "inference", "title": "Inference", "panels": [{"kind": "fields", "groups": [{"title": "Policy", "fields": ["inference.greedy"]}]}]},
                {"key": "scenarios", "title": "Scenarios", "panels": [{"kind": "fields", "groups": [g["group_area"], g["group_fleet"], g["group_jobs"]]}, {"kind": "hidden", "fields": ["env.scenario_seed"]}]},
                g["reward_section"],
                g["services_section"],
            ],
            "hidden_sections" : ["lr", "entropy", "model", "training", "ppo", "evaluation", "monitor"],
        },
    }


@dataclass(frozen=True)
class LaunchLayoutSpec:
    """Declarative launch form layouts for every routing entry point.

    Attributes:
        widgets : Shared widget definitions used across sections.
        layouts : Declared layout per script key: essentials, sections and hidden sections.
    """

    widgets : WidgetSpecs                    = field(default_factory=WidgetSpecs)
    layouts : dict[str, dict[str, object]]   = field(default_factory=lambda: _build_layouts(WidgetSpecs()))


launch_layout_spec = LaunchLayoutSpec()


class LaunchLayout:
    """Expands and validates the launch form layout of each routing entry point.

    Attributes:
        spec : Declared launch layouts and widget definitions.
    """

    def __init__(self, spec: LaunchLayoutSpec = launch_layout_spec) -> None:
        """Stores the launch layout specification."""
        self.spec = spec

    def _field_entry(self, item: str | Mapping[str, object], widgets: MutableMapping[str, object]) -> dict[str, object]:
        """Expands one declared field into an entry, registering its widget.

        Args:
            item    : Declared field: a dotted path, a gate wrapper, or a dict with `path` and an optional `widget`.
            widgets : Widget registry, extended in place with path to widget spec.

        Returns:
            The expanded entry dict.
        """
        if isinstance(item, str):
            return {"path": item}

        if "gate" in item:
            return {"gate": item["gate"], "fields": [self._field_entry(sub, widgets) for sub in item["fields"]]}

        if "widget" in item:
            widgets[str(item["path"])] = item["widget"]
        return {"path": item["path"]}

    def _expand_groups(self, groups: Sequence[Mapping[str, object]], widgets: MutableMapping[str, object]) -> list[dict[str, object]]:
        """Expands every field of every group, preserving declaration order."""
        return [{"title": group.get("title"), "fields": [self._field_entry(item, widgets) for item in group["fields"]]} for group in groups]

    def _expand_panel(self, panel: Mapping[str, object], widgets: MutableMapping[str, object]) -> dict[str, object]:
        """Expands one panel: hidden panels pass their field list through, field panels expand their groups."""
        if panel["kind"] == "hidden":
            return {"kind": "hidden", "fields": list(panel["fields"])}

        return {"kind": "fields", "title": panel.get("title"), "note": panel.get("note"), "groups": self._expand_groups(panel["groups"], widgets)}

    def _expand(self, key: str) -> dict[str, object]:
        """Expands a declared layout into essentials, sections, the hidden sections and a widget map.

        Args:
            key : Script key whose layout is expanded.

        Returns:
            Layout dict with `essentials`, `sections`, `hidden_sections` and `widgets`.
        """
        spec                            = self.spec.layouts[key]
        widgets: dict[str, object]        = {}
        essentials                      = [self._field_entry(item, widgets) for item in spec.get("essentials", [])]
        sections: list[dict[str, object]] = []

        for section in spec["sections"]:
            expanded = {"key": section["key"], "title": section["title"], "panels": [self._expand_panel(panel, widgets) for panel in section["panels"]]}
            if "when" in section:
                expanded["when"] = copy.deepcopy(section["when"])
            sections.append(expanded)

        return {"essentials": essentials, "sections": sections, "hidden_sections": list(spec.get("hidden_sections", [])), "widgets": widgets}

    def _entry_claims(self, entry: Mapping[str, object], out: list[str]) -> None:
        """Collects the config paths an expanded entry exposes, gates included."""
        if "gate" in entry:
            out.append(str(entry["gate"]))
            for sub in entry["fields"]:
                self._entry_claims(sub, out)
            return
        out.append(str(entry["path"]))

    def _when_conditions(self, when: Mapping[str, object] | Sequence[Mapping[str, object]] | None) -> list[Mapping[str, object]]:
        """Returns a `when` clause as a list, accepting a single condition or none."""
        if when is None:
            return []
        return list(when) if isinstance(when, list) else [when]

    def _claims(self, layout: Mapping[str, object]) -> list[str]:
        """Returns every config path the layout claims, duplicates kept, hidden panels included."""
        claimed: list[str] = []

        for entry in layout["essentials"]:
            self._entry_claims(entry, claimed)

        for section in layout["sections"]:
            for panel in section["panels"]:
                if panel["kind"] == "hidden":
                    claimed.extend(panel["fields"])
                    continue

                for group in panel["groups"]:
                    for entry in group["fields"]:
                        self._entry_claims(entry, claimed)

        return claimed

    def _validate_gates_and_widgets(self, layout: Mapping[str, object], known: AbstractSet[str]) -> list[str]:
        """Validates section `when` gates and number widget min/max bounds."""
        problems: list[str] = []

        for section in layout["sections"]:
            for condition in self._when_conditions(section.get("when")):
                if condition["field"] not in known:
                    problems.append(f"section {section['key']} gates on unknown field {condition['field']}")
                if "in" not in condition:
                    problems.append(f"section {section['key']} has a when condition without an 'in' list")

        for path, widget in layout["widgets"].items():
            if widget.get("kind") == "number" and not ("min" in widget and "max" in widget):
                problems.append(f"number widget for {path} lacks min/max bounds")

        return problems

    def _validate(self, key: str, layout: Mapping[str, object], leaves: Sequence[Mapping[str, str]]) -> None:
        """Checks an expanded layout against the resolved config leaves.

        Every leaf outside the hidden sections must be claimed exactly once,
        no leaf of a hidden section may be claimed, every claimed path and
        hidden section must exist, section gates must reference known fields
        through an `in` list, and number widgets must carry bounds.

        Args:
            key    : Script key being validated, used in the error message.
            layout : Expanded layout dict.
            leaves : Resolved config leaves, each carrying a dotted `path` and its `section`.

        Raises:
            LayoutError : With every problem found, one per line.
        """
        paths      = [leaf["path"] for leaf in leaves]
        known      = set(paths)
        sections   = {leaf["section"] for leaf in leaves}
        hidden     = set(layout["hidden_sections"])
        claimed    = self._claims(layout)
        counts     = Counter(claimed)
        claim_set  = set(counts)
        duplicates = sorted(path for path, count in counts.items() if count > 1)
        unknown    = sorted(claim_set - known)
        concealed  = sorted(leaf["path"] for leaf in leaves if leaf["section"] in hidden and leaf["path"] in claim_set)
        unclaimed  = [leaf["path"] for leaf in leaves if leaf["section"] not in hidden and leaf["path"] not in claim_set]
        missing    = sorted(hidden - sections)

        problems: list[str] = []
        if unknown:
            problems.append(f"layout for {key} names unknown fields: {', '.join(unknown)}")
        if duplicates:
            problems.append(f"layout for {key} claims fields twice: {', '.join(duplicates)}")
        if concealed:
            problems.append(f"layout for {key} claims fields of hidden sections: {', '.join(concealed)}")
        if unclaimed:
            problems.append(f"layout for {key} leaves fields unclaimed: {', '.join(unclaimed)}")
        if missing:
            problems.append(f"layout for {key} hides unknown sections: {', '.join(missing)}")

        problems.extend(self._validate_gates_and_widgets(layout, known))

        if problems:
            raise LayoutError("\n".join(problems))

    def build(self, key: str, leaves: Sequence[Mapping[str, str]]) -> dict[str, object]:
        """Builds and validates the launch form layout for a script.

        Args:
            key    : Script key to lay out.
            leaves : Resolved config leaves, each carrying a dotted `path` and its `section`.

        Returns:
            The expanded layout with a `mode` of `single` when it holds one section and no essentials, otherwise `sections`.

        Raises:
            LayoutError : If no layout is declared for the key, or the declared layout does not match the resolved config.
        """
        if key not in self.spec.layouts:
            raise LayoutError(f"no launch layout declared for {key}")

        layout = self._expand(key)
        self._validate(key, layout, leaves)

        layout["mode"] = "single" if len(layout["sections"]) == 1 and not layout["essentials"] else "sections"
        return layout
