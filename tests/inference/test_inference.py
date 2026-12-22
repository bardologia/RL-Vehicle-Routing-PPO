import os

import pytest
import torch

from configuration.io import IOConfig
from core.inference   import InferencePipeline, ModelAgent, ModelInference, RunLocator, TraceFile
from tools.logger     import NullLogger


def test_run_locator_resolves_a_relative_runs_directory_against_the_repository(tmp_path):
    (tmp_path / "runs" / "alpha").mkdir(parents=True)

    assert RunLocator(IOConfig(runs_dir="runs", run_name="alpha"), tmp_path).resolve() == os.path.join(str(tmp_path), "runs", "alpha")


def test_run_locator_refuses_a_missing_name_or_directory(tmp_path):
    with pytest.raises(ValueError, match="io.run_name"):
        RunLocator(IOConfig(runs_dir=str(tmp_path)), tmp_path).resolve()
    with pytest.raises(FileNotFoundError):
        RunLocator(IOConfig(runs_dir=str(tmp_path), run_name="ghost"), tmp_path).resolve()


def test_model_inference_restores_the_policy_on_the_cpu(cpu_config, trained_run):
    inference = ModelInference(str(trained_run), cpu_config.io.checkpoint_filename)
    agent     = inference.agent(greedy=False)

    assert inference.policy.device == torch.device("cpu")
    assert inference.policy.training is False
    assert inference.training_state["task"] == "assignment-v1"
    assert isinstance(agent, ModelAgent) and agent.greedy is False


def test_inference_pipeline_writes_the_model_trace(cpu_config, tmp_path, trained_run):
    trace = InferencePipeline(cpu_config, repo_root=tmp_path, logger=NullLogger()).run()
    path  = trained_run / f"inference_seed{cpu_config.inference.seed}.json"

    assert TraceFile().read(str(path))["summary"] == pytest.approx(trace["summary"])
    assert (trace["agent"], trace["seed"]) == ("model", cpu_config.inference.seed)
    assert len(trace["steps"]) == len(trace["scenario"]["jobs"])
    assert all(len(frame["probabilities"]) == len(trace["scenario"]["vehicles"]) for frame in trace["steps"])
