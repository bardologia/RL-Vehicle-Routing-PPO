"""Scenario Lab backend: the health of the routing services, the scenario templates and scenarios sampled by seed.

Running agents on a Lab scenario goes through the episode service with a scenario source, so the Lab and the Episode view share one recording path.
"""

import requests

from core.shared        import ScenarioSampler
from scenario_templates import ScenarioTemplates


class ScenarioLab:
    """Serves what the Lab needs besides recordings.

    Attributes:
        config    : Base Config of the console; its service section names the probed endpoints and its env section the sampled distribution.
        templates : ScenarioTemplates catalog.
        sampler   : ScenarioSampler over the console's env section.
    """

    PROBE_TIMEOUT = 2

    def __init__(self, config):
        """Keep the base config and build the template catalog and the sampler."""
        self.config    = config
        self.templates = ScenarioTemplates(config.env)
        self.sampler   = ScenarioSampler(config.env)

    def health(self):
        """Return {"osrm_url", "vroom_url", "osrm": bool, "vroom": bool} from a short probe of each service."""
        service = self.config.service
        status  = {"osrm_url": service.osrm_url, "vroom_url": service.vroom_url}
        center  = self.config.env.center

        try:
            probe          = f"{service.osrm_url}/route/v1/driving/{center[0]},{center[1]};{center[0] + 0.01},{center[1] + 0.01}?overview=false"
            status["osrm"] = requests.get(probe, timeout=self.PROBE_TIMEOUT).status_code == 200
        except requests.RequestException:
            status["osrm"] = False

        try:
            status["vroom"] = requests.get(f"{service.vroom_url}/health", timeout=self.PROBE_TIMEOUT).status_code == 200
        except requests.RequestException:
            status["vroom"] = False

        return status

    def list_templates(self):
        """Return the scenario templates as {"key", "title", "description", "expected", "scenario"}."""
        return self.templates.catalog()

    def blank(self):
        """Return the empty scenario a hand-built Lab scenario starts from."""
        return self.templates.blank()

    def sample(self, seed):
        """Return {"seed", "scenario"}: the assignment-v1 scenario the console's sampler draws for a seed, the same one a seed recording plays."""
        return {"seed": int(seed), "scenario": self.sampler.sample(seed).to_dict()}
