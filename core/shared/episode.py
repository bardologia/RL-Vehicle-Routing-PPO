"""Episode driver of the assignment-v1 task: one step per job, each committed with the vehicle an agent picks."""

from typing import Iterator, List, Tuple

from .environment import AssignmentEnvironment


class EpisodeStep:
    """One decision: the job waiting for a vehicle, its observation and the commit of the chosen vehicle.

    Attributes:
        environment : Environment the step belongs to.
        index       : Position of the job in the presentation order.
        job         : Job waiting for a vehicle.
        graph       : Observation graph of the job, built before any commit.
        reward      : Reward of the committed pick, None until `commit`.
        info        : Info dict of the committed pick, None until `commit`.
    """

    def __init__(self, environment: AssignmentEnvironment):
        """Capture the current job and observe it."""
        self.environment = environment
        self.index       = environment.cursor
        self.job         = environment.current_job
        self.graph       = environment.observe()
        self.reward      = None
        self.info        = None

    def commit(self, vehicle_index: int) -> Tuple[float, dict]:
        """Assign the job to the vehicle and return the step reward and info.

        Raises:
            RuntimeError : When the step was already committed.
        """
        if self.info is not None:
            raise RuntimeError(f"Step {self.index} was already committed to vehicle {self.info['vehicle_id']}")

        self.reward, self.info = self.environment.step(vehicle_index)
        return self.reward, self.info


class EpisodeDriver:
    """Iterates the steps of an episode and keeps the info dict of every committed step.

    Attributes:
        environment : Environment the episodes run on.
        records     : Info dicts of the committed steps of the last episode, in order.
    """

    def __init__(self, environment: AssignmentEnvironment):
        """Bind the driver to an environment."""
        self.environment = environment
        self.records     : List[dict] = []

    @property
    def episode_return(self) -> float:
        """Return the summed reward of the steps committed so far in the episode."""
        return float(sum(record["reward"] for record in self.records))

    def steps(self) -> Iterator[EpisodeStep]:
        """Yield one EpisodeStep per job of the episode the environment holds, until every job is presented.

        Raises:
            RuntimeError : When the caller resumes the iteration without committing the yielded step.
        """
        self.records = []

        while not self.environment.done:
            step = EpisodeStep(self.environment)
            yield step

            if step.info is None:
                raise RuntimeError(f"Step {step.index} was not committed before the driver resumed")
            self.records.append(step.info)

    def episode(self, seed: int) -> Iterator[EpisodeStep]:
        """Sample the scenario of `seed` and yield its steps."""
        self.environment.sample_episode(seed)
        yield from self.steps()
