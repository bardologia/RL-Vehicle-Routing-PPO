from __future__ import annotations

import time

import pytest

from politeness        import JobPoliteness
from proc_stats        import CpuCounters, MemInfo, ProcSweep
from resource_watchdog import ResourceWatchdog, watchdog_thresholds
from web_logger        import WebLogger

from tests.webui.conftest import StubPaths


class StubProcesses:

    def __init__(self, running: int = 2) -> None:
        self.running = running
        self.calls   = 0

    def stop_all(self) -> int:
        self.calls  += 1
        stopped      = self.running
        self.running = 0
        return stopped


class StubThrottle:

    NICE = 19

    def __init__(self) -> None:
        self.calls = 0

    def apply(self) -> dict:
        self.calls += 1
        return {"ok": True, "processes": 2, "renice": 0, "ionice": 0, "error": ""}


class StubNuke:

    def __init__(self) -> None:
        self.calls = 0

    def nuke(self) -> dict:
        self.calls += 1
        return {"ok": True, "cancelled": 1, "signalled": 3, "killed": 1}


class SharedWatchdog(ResourceWatchdog):

    share = 0.9

    def mine_memory_share(self) -> float | None:
        return self.share


@pytest.fixture
def watchdog(tmp_path):
    paths = StubPaths(tmp_path)
    return SharedWatchdog(StubProcesses(), JobPoliteness(paths, WebLogger()), StubThrottle(), StubNuke(), WebLogger(), paths)


def _alert(watchdog: ResourceWatchdog, kind: str) -> dict | None:
    return next((entry for entry in watchdog.state()["active"] if entry["kind"] == kind), None)


def _breach(watchdog: ResourceWatchdog, kind: str, times: int, level: str = "warn", mine: bool = False) -> None:
    for _ in range(times):
        watchdog._track(kind, level, True, False, mine, f"{kind} is over the line")


def test_an_alert_needs_a_sustained_breach(watchdog):
    _breach(watchdog, "cpu", watchdog_thresholds.sustain["cpu"] - 1)
    assert _alert(watchdog, "cpu") is None

    _breach(watchdog, "cpu", 1)
    assert _alert(watchdog, "cpu")["message"] == "cpu is over the line"


def test_a_single_calm_sample_resets_the_streak(watchdog):
    _breach(watchdog, "cpu", watchdog_thresholds.sustain["cpu"] - 1)
    watchdog._track("cpu", "warn", False, False, False, "calm")
    _breach(watchdog, "cpu", watchdog_thresholds.sustain["cpu"] - 1)

    assert _alert(watchdog, "cpu") is None


def test_an_active_alert_is_updated_in_place(watchdog):
    _breach(watchdog, "ram", watchdog_thresholds.sustain["ram"])
    since = _alert(watchdog, "ram")["since"]

    watchdog._track("ram", "danger", True, False, False, "ram is critical")
    updated = _alert(watchdog, "ram")

    assert len(watchdog.state()["active"]) == 1
    assert updated["level"]   == "danger"
    assert updated["message"] == "ram is critical"
    assert updated["since"]   == since


def test_an_alert_survives_until_the_clear_margin_is_crossed(watchdog):
    _breach(watchdog, "ram", watchdog_thresholds.sustain["ram"])

    watchdog._track("ram", "warn", False, False, False, "still elevated")
    assert _alert(watchdog, "ram") is not None

    watchdog._track("ram", "warn", False, True, False, "back to normal")
    assert _alert(watchdog, "ram") is None


def test_the_ram_kill_needs_the_sustain_before_it_fires(watchdog):
    watchdog._check_kill(watchdog_thresholds.ram_kill + 1.0)

    assert watchdog.processes.calls == 0
    assert watchdog.state()["events"] == []

    watchdog._check_kill(watchdog_thresholds.ram_kill + 1.0)
    events = watchdog.state()["events"]

    assert watchdog.processes.calls == 1
    assert len(events)       == 1
    assert events[0]["kind"] == "ram_kill"
    assert "terminated 2 running job(s)" in events[0]["message"]


def test_ram_dropping_below_the_kill_line_resets_the_streak(watchdog):
    watchdog._check_kill(watchdog_thresholds.ram_kill + 1.0)
    watchdog._check_kill(watchdog_thresholds.ram_kill - 10.0)
    watchdog._check_kill(watchdog_thresholds.ram_kill + 1.0)

    assert watchdog.processes.calls == 0


def test_a_second_kill_waits_for_the_cooldown(watchdog):
    for _ in range(watchdog_thresholds.sustain["ram_kill"] + 4):
        watchdog._check_kill(watchdog_thresholds.ram_kill + 1.0)

    assert watchdog.processes.calls == 1

    watchdog.last_kill = time.monotonic() - watchdog_thresholds.kill_cooldown - 1.0
    watchdog._check_kill(watchdog_thresholds.ram_kill + 1.0)

    assert watchdog.processes.calls == 2


def test_a_kill_with_nothing_running_still_records_the_event(watchdog):
    watchdog.processes.running = 0

    for _ in range(watchdog_thresholds.sustain["ram_kill"]):
        watchdog._check_kill(watchdog_thresholds.ram_kill + 1.0)

    assert "no console jobs were running" in watchdog.state()["events"][0]["message"]


def test_a_neighbours_ram_never_kills_this_users_jobs(watchdog):
    watchdog.share = watchdog_thresholds.mine_share - 0.2

    for _ in range(watchdog_thresholds.sustain["ram_kill"] + 3):
        watchdog._check_kill(watchdog_thresholds.ram_kill + 5.0)

    assert watchdog.processes.calls == 0
    assert watchdog.state()["events"] == []
    assert "attributed to this user" in _alert(watchdog, "ram_foreign")["message"]


def test_the_kill_fires_once_this_user_owns_the_memory(watchdog):
    watchdog.share = watchdog_thresholds.mine_share - 0.2
    for _ in range(watchdog_thresholds.sustain["ram_kill"]):
        watchdog._check_kill(watchdog_thresholds.ram_kill + 5.0)

    watchdog.share = watchdog_thresholds.mine_share + 0.1
    watchdog._check_kill(watchdog_thresholds.ram_kill + 5.0)

    assert watchdog.processes.calls == 1
    assert _alert(watchdog, "ram_foreign") is None
    assert "attributed to this user" in watchdog.state()["events"][0]["message"]


def test_an_unsampled_attribution_holds_the_kill_back(watchdog):
    watchdog.share = None

    for _ in range(watchdog_thresholds.sustain["ram_kill"] + 1):
        watchdog._check_kill(watchdog_thresholds.ram_kill + 5.0)

    assert watchdog.processes.calls == 0
    assert "no attribution sample" in _alert(watchdog, "ram_foreign")["message"]


def test_calm_ram_clears_the_foreign_memory_alert(watchdog):
    watchdog.share = watchdog_thresholds.mine_share - 0.2
    for _ in range(watchdog_thresholds.sustain["ram_kill"]):
        watchdog._check_kill(watchdog_thresholds.ram_kill + 5.0)

    watchdog._check_kill(watchdog_thresholds.ram_kill - 10.0)

    assert _alert(watchdog, "ram_foreign") is None


def test_cpu_percent_is_a_delta_between_two_samples(watchdog, monkeypatch):
    samples = [{"cpu": (100, 200)}, {"cpu": (150, 300)}]
    monkeypatch.setattr(CpuCounters, "read", staticmethod(lambda: samples.pop(0)))

    assert watchdog._cpu_percent() is None
    assert watchdog._cpu_percent() == pytest.approx(50.0)


def test_cpu_percent_ignores_a_stalled_counter(watchdog, monkeypatch):
    monkeypatch.setattr(CpuCounters, "read", staticmethod(lambda: {"cpu": (100, 200)}))

    assert watchdog._cpu_percent() is None
    assert watchdog._cpu_percent() is None


def test_evaluate_escalates_the_ram_alert_and_kills(watchdog, monkeypatch):
    monkeypatch.setattr(ResourceWatchdog, "_cpu_percent", lambda self: 10.0)
    monkeypatch.setattr(ResourceWatchdog, "_ram_percent", lambda self: watchdog_thresholds.ram_warn + 1.0)

    for _ in range(watchdog_thresholds.sustain["ram"]):
        watchdog._evaluate()

    assert _alert(watchdog, "ram")["level"] == "warn"
    assert _alert(watchdog, "cpu") is None
    assert watchdog.processes.calls == 0

    monkeypatch.setattr(ResourceWatchdog, "_ram_percent", lambda self: watchdog_thresholds.ram_kill + 1.0)
    for _ in range(watchdog_thresholds.sustain["ram_kill"]):
        watchdog._evaluate()

    assert _alert(watchdog, "ram")["level"] == "danger"
    assert watchdog.processes.calls == 1


def test_state_reports_the_limits_it_enforces(watchdog):
    limits = watchdog.state()["limits"]

    assert watchdog.state()["armed"] is False
    assert limits["ram_kill"]  == watchdog_thresholds.ram_kill
    assert limits["ram_warn"]  == watchdog_thresholds.ram_warn
    assert limits["cpu_alert"]  == watchdog_thresholds.cpu_alert
    assert limits["cooldown"]   == watchdog_thresholds.kill_cooldown
    assert limits["mine_share"] == watchdog_thresholds.mine_share


def test_the_event_log_is_bounded(watchdog):
    for _ in range(60):
        watchdog.last_kill           = 0.0
        watchdog.streaks["ram_kill"] = watchdog_thresholds.sustain["ram_kill"] - 1
        watchdog._check_kill(watchdog_thresholds.ram_kill + 1.0)

    assert len(watchdog.state()["events"]) == 20


def test_a_raised_cpu_alert_throttles_the_jobs_once_when_auto_throttle_is_on(watchdog):
    watchdog.politeness.configure({"auto_throttle": True})
    _breach(watchdog, "cpu", watchdog_thresholds.sustain["cpu"] + 2)

    assert watchdog.throttle.calls == 1
    assert "auto-throttle on the cpu alert: 2 job process(es)" in watchdog.state()["events"][0]["message"]


def test_auto_throttle_off_leaves_the_jobs_alone(watchdog):
    _breach(watchdog, "cpu", watchdog_thresholds.sustain["cpu"])
    _breach(watchdog, "load", watchdog_thresholds.sustain["load"])

    assert watchdog.throttle.calls == 0
    assert watchdog.state()["events"] == []


def test_a_ram_alert_never_throttles(watchdog):
    watchdog.politeness.configure({"auto_throttle": True})
    _breach(watchdog, "ram", watchdog_thresholds.sustain["ram"])

    assert watchdog.throttle.calls == 0


def test_the_attributed_share_divides_this_users_memory_by_the_used_memory(tmp_path, monkeypatch):
    paths    = StubPaths(tmp_path)
    watchdog = ResourceWatchdog(StubProcesses(), JobPoliteness(paths, WebLogger()), StubThrottle(), StubNuke(), WebLogger(), paths)
    rows     = [{"uid": watchdog.uid, "attributed": 300}, {"uid": watchdog.uid, "attributed": None}, {"uid": watchdog.uid + 1, "attributed": 500}]

    monkeypatch.setattr(MemInfo, "fields", staticmethod(lambda: {"MemTotal": 2000, "MemAvailable": 1000}))
    monkeypatch.setattr(ProcSweep, "rows", staticmethod(lambda: rows))

    assert watchdog.mine_memory_share() == pytest.approx(0.3)


def test_low_disk_space_raises_a_sustained_alert(watchdog, monkeypatch):
    monkeypatch.setattr(watchdog, "_disk_free", lambda: (watchdog_thresholds.disk_warn - 2.0, 40.0))
    monkeypatch.setattr(watchdog, "_cpu_percent", lambda: 0.0)
    monkeypatch.setattr(watchdog, "_ram_percent", lambda: 0.0)

    for _ in range(watchdog_thresholds.sustain["disk"]):
        watchdog._evaluate()

    alert = _alert(watchdog, "disk")
    assert alert is not None
    assert alert["level"] == "warn"
    assert "disk almost full" in alert["message"]


def test_critically_low_disk_space_is_a_danger_alert(watchdog, monkeypatch):
    monkeypatch.setattr(watchdog, "_disk_free", lambda: (watchdog_thresholds.disk_danger - 1.0, 8.0))
    monkeypatch.setattr(watchdog, "_cpu_percent", lambda: 0.0)
    monkeypatch.setattr(watchdog, "_ram_percent", lambda: 0.0)

    for _ in range(watchdog_thresholds.sustain["disk"]):
        watchdog._evaluate()

    assert _alert(watchdog, "disk")["level"] == "danger"


def test_ample_disk_space_raises_nothing(watchdog, monkeypatch):
    monkeypatch.setattr(watchdog, "_disk_free", lambda: (50.0, 800.0))
    monkeypatch.setattr(watchdog, "_cpu_percent", lambda: 0.0)
    monkeypatch.setattr(watchdog, "_ram_percent", lambda: 0.0)

    for _ in range(4):
        watchdog._evaluate()

    assert _alert(watchdog, "disk") is None


def _sample_nuke(watchdog: ResourceWatchdog, times: int) -> None:
    for _ in range(times):
        watchdog._check_nuke()


def test_arming_auto_nuke_is_reported_in_the_state(watchdog):
    assert watchdog.state()["auto_nuke"] is False

    assert watchdog.arm(True)["auto_nuke"] is True
    watchdog.nuke_streak = 3

    assert watchdog.arm(False)["auto_nuke"] is False
    assert watchdog.nuke_streak == 0


def test_an_armed_auto_nuke_fires_after_the_sustain_on_a_danger_alert_of_this_user(watchdog):
    watchdog.arm(True)
    _breach(watchdog, "ram", watchdog_thresholds.sustain["ram"], "danger", True)

    _sample_nuke(watchdog, watchdog_thresholds.nuke_sustain - 1)
    assert watchdog.nuke.calls == 0

    _sample_nuke(watchdog, 1)
    events = watchdog.state()["events"]

    assert watchdog.nuke.calls == 1
    assert events[-1]["kind"]  == "auto_nuke"
    assert events[-1]["level"] == "danger"
    assert "cancelled 1 queued, terminated 3, force-killed 1" in events[-1]["message"]


def test_a_disarmed_auto_nuke_never_fires(watchdog):
    _breach(watchdog, "ram", watchdog_thresholds.sustain["ram"], "danger", True)
    _sample_nuke(watchdog, watchdog_thresholds.nuke_sustain * 3)

    assert watchdog.nuke.calls == 0
    assert watchdog.nuke_streak == 0


def test_a_danger_alert_this_user_does_not_cause_never_fires_auto_nuke(watchdog):
    watchdog.arm(True)
    _breach(watchdog, "disk", watchdog_thresholds.sustain["disk"], "danger", False)
    _sample_nuke(watchdog, watchdog_thresholds.nuke_sustain * 2)

    assert watchdog.nuke.calls == 0


def test_a_warn_alert_of_this_user_never_fires_auto_nuke(watchdog):
    watchdog.arm(True)
    _breach(watchdog, "ram", watchdog_thresholds.sustain["ram"], "warn", True)
    _sample_nuke(watchdog, watchdog_thresholds.nuke_sustain * 2)

    assert watchdog.nuke.calls == 0


def test_a_cleared_alert_resets_the_auto_nuke_streak(watchdog):
    watchdog.arm(True)
    _breach(watchdog, "ram", watchdog_thresholds.sustain["ram"], "danger", True)
    _sample_nuke(watchdog, watchdog_thresholds.nuke_sustain - 1)

    watchdog._track("ram", "warn", False, True, False, "back to normal")
    _sample_nuke(watchdog, 1)
    _breach(watchdog, "ram", watchdog_thresholds.sustain["ram"], "danger", True)
    _sample_nuke(watchdog, watchdog_thresholds.nuke_sustain - 1)

    assert watchdog.nuke.calls == 0


def test_a_second_auto_nuke_waits_for_its_cooldown(watchdog):
    watchdog.arm(True)
    _breach(watchdog, "ram", watchdog_thresholds.sustain["ram"], "danger", True)
    _sample_nuke(watchdog, watchdog_thresholds.nuke_sustain * 3)

    assert watchdog.nuke.calls == 1

    watchdog.last_nuke = time.monotonic() - watchdog_thresholds.nuke_cooldown - 1.0
    _sample_nuke(watchdog, watchdog_thresholds.nuke_sustain)

    assert watchdog.nuke.calls == 2


def test_evaluate_attributes_the_ram_danger_alert_and_fires_an_armed_auto_nuke(watchdog, monkeypatch):
    monkeypatch.setattr(watchdog, "_cpu_percent", lambda: 0.0)
    monkeypatch.setattr(watchdog, "_ram_percent", lambda: watchdog_thresholds.ram_kill + 2.0)
    monkeypatch.setattr(watchdog, "_disk_free", lambda: (50.0, 800.0))
    watchdog.arm(True)

    for _ in range(watchdog_thresholds.sustain["ram"] + watchdog_thresholds.nuke_sustain - 1):
        watchdog._evaluate()

    assert _alert(watchdog, "ram")["mine"] is True
    assert watchdog.nuke.calls == 1


def test_evaluate_leaves_a_neighbours_ram_alert_unattributed(watchdog, monkeypatch):
    monkeypatch.setattr(watchdog, "_cpu_percent", lambda: 0.0)
    monkeypatch.setattr(watchdog, "_ram_percent", lambda: watchdog_thresholds.ram_kill + 2.0)
    monkeypatch.setattr(watchdog, "_disk_free", lambda: (50.0, 800.0))
    watchdog.share = watchdog_thresholds.mine_share - 0.2
    watchdog.arm(True)

    for _ in range(watchdog_thresholds.sustain["ram"] + watchdog_thresholds.nuke_sustain * 2):
        watchdog._evaluate()

    assert _alert(watchdog, "ram")["mine"] is False
    assert watchdog.nuke.calls == 0
