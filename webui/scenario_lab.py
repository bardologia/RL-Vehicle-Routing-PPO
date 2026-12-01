"""Scenario Lab backend: the health of the routing services, the scenario templates and scenarios sampled by seed.

Running agents on a Lab scenario goes through the episode service with a scenario source, so the Lab and the Episode view share one recording path.
"""

from dataclasses import dataclass

import requests

from configuration      import Config
from core.shared        import ScenarioSampler
from scenario_templates import ScenarioTemplates


@dataclass(frozen=True)
class LabProbeConfig:
    """Timeout, endpoint paths and probe delta for checking OSRM and VROOM reachability.

    Attributes:
        timeout_s    : HTTP timeout in seconds for each service probe.
        probe_offset : Degree offset added to the area centre for the OSRM route probe.
        osrm_route   : OSRM driving route prefix path.
        osrm_query   : Query string appended to the OSRM route probe.
        vroom_health : VROOM health endpoint path.
        ok_status    : HTTP status code indicating a healthy service.
    """

    timeout_s    : int   = 2
    probe_offset : float = 0.01
    osrm_route   : str   = "/route/v1/driving/"
    osrm_query   : str   = "?overview=false"
    vroom_health : str   = "/health"
    ok_status    : int   = 200


class ScenarioLab:
    """Serves what the Lab needs besides recordings.

    Attributes:
        config    : Base Config of the console; its service section names the probed endpoints and its env section the sampled distribution.
        probe     : LabProbeConfig holding probe timeouts and endpoint paths.
        templates : ScenarioTemplates catalog.
        sampler   : ScenarioSampler over the console's env section.
    """

    def __init__(self, config: Config, probe: LabProbeConfig | None = None) -> None:
        """Keep the base config and build the template catalog and the sampler."""
        self.config    = config
        self.probe     = probe or LabProbeConfig()
        self.templates = ScenarioTemplates(config.env)
        self.sampler   = ScenarioSampler(config.env)

    def health(self) -> dict[str, object]:
        """Return {"osrm_url", "vroom_url", "osrm": bool, "vroom": bool} from a short probe of each service."""
        service = self.config.service
        status  : dict[str, object] = {"osrm_url": service.osrm_url, "vroom_url": service.vroom_url}
        center  = self.config.env.center
        delta   = self.probe.probe_offset

        try:
            probe          = f"{service.osrm_url}{self.probe.osrm_route}{center[0]},{center[1]};{center[0] + delta},{center[1] + delta}{self.probe.osrm_query}"
            status["osrm"] = requests.get(probe, timeout=self.probe.timeout_s).status_code == self.probe.ok_status
        except requests.RequestException:
            status["osrm"] = False

        try:
            status["vroom"] = requests.get(f"{service.vroom_url}{self.probe.vroom_health}", timeout=self.probe.timeout_s).status_code == self.probe.ok_status
        except requests.RequestException:
            status["vroom"] = False

        return status

    def list_templates(self) -> list[dict[str, object]]:
        """Return the scenario templates as {"key", "title", "description", "expected", "scenario"}."""
        return self.templates.catalog()

    def blank(self) -> dict[str, object]:
        """Return the empty scenario a hand-built Lab scenario starts from."""
        return self.templates.blank()

    def sample(self, seed: int) -> dict[str, object]:
        """Return {"seed", "scenario"}: the assignment-v1 scenario the console's sampler draws for a seed, the same one a seed recording plays."""
        return {"seed": int(seed), "scenario": self.sampler.sample(seed).to_dict()}
