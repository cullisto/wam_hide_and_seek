"""Run the world model and Dyna scripts end to end on a tiny game."""

import csv
import dataclasses
import json
import runpy
import sys
from pathlib import Path

import pytest
import torch

from wam_hide_and_seek.envs import EnvConfig, MapPool, VecHideAndSeek
from wam_hide_and_seek.evaluation import load_run
from wam_hide_and_seek.ppo import ActorCritic, PPOConfig, save_checkpoint

SCRIPTS = Path(__file__).parents[1] / "scripts"
CFG = EnvConfig(n_seekers=2, n_hiders=2, n_boxes=2, max_steps=8, prep_steps=3, view_radius=3)
SMALL = "--num-envs 8 --n-maps 5 --num-minibatches 2 --eval-episodes 4 --eval-steps 128"


def run(monkeypatch: pytest.MonkeyPatch, script: str, args: str) -> None:
    monkeypatch.setattr(sys, "argv", [script, *args.split(), "--device", "cpu"])
    runpy.run_path(str(SCRIPTS / script), run_name="__main__")


@pytest.fixture
def opponent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """An untrained run, like those of train_ppo.py, in an empty working directory."""
    monkeypatch.chdir(tmp_path)
    torch.manual_seed(0)
    env = VecHideAndSeek(CFG, 1, map_pool=MapPool.generate(CFG, 1, seed=0))
    cfg = PPOConfig(num_envs=8)
    policies = {
        role: ActorCritic(env.grid_shape, env.vector_size, env.n_actions, 128).state_dict()
        for role in ("seeker", "hider")
    }
    state = {
        "iteration": 1,
        "policies": policies,
        "pools": {"seeker": [], "hider": []},
        "cfg": dataclasses.asdict(cfg),
        "env_cfg": dataclasses.asdict(CFG),
    }
    save_checkpoint("output/opponent/checkpoint.pt", state)
    return policies


def test_scripts(opponent: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    run(
        monkeypatch,
        "train_world_model.py",
        "output/opponent --num-envs 8 --recordings 2 --updates 4 --batch-size 16 --eval-envs 4"
        " --channels 8 --blocks 1 --view-hidden 16",
    )
    report = json.loads(Path("output/world_model/report.json").read_text())
    assert report["real_steps"] == 2 * 8 * CFG.max_steps

    # Two imagined batches of 64 steps, then three batches with 6 real and 2 imagined games.
    args = (
        f"output/opponent --run-name mixed_seed0 {SMALL} --warm-steps 128 --real-steps 144"
        " --imagined-fraction 0.25 --world-model output/world_model/world_model.pt"
    )
    run(monkeypatch, "train_dyna.py", args)
    with open("output/mixed_seed0/evals.csv", encoding="utf-8") as f:
        counts = [(int(r["real_steps"]), int(r["imagined_steps"])) for r in csv.DictReader(f)]
    assert counts == [(0, 0), (0, 128), (96, 160), (144, 176)]

    # The opponent stays as it was, and the result can be read like any other run.
    saved = torch.load("output/mixed_seed0/checkpoint.pt", weights_only=True)
    for name, weight in opponent["seeker"].items():
        assert torch.equal(saved["policies"]["seeker"][name], weight)
    assert any(
        not torch.equal(saved["policies"]["hider"][name], weight)
        for name, weight in opponent["hider"].items()
    )
    load_run("output/mixed_seed0")

    # A finished run is left alone by --resume, and nothing is overwritten without it.
    run(monkeypatch, "train_dyna.py", args + " --resume")
    again = torch.load("output/mixed_seed0/checkpoint.pt", weights_only=True)
    assert again["evals"] == saved["evals"]
    with pytest.raises(SystemExit):
        run(monkeypatch, "train_dyna.py", args)

    run(monkeypatch, "train_dyna.py", f"output/opponent --run-name ppo_seed0 {SMALL}"
        " --role seeker --real-steps 64")  # fmt: skip
    monkeypatch.setattr(
        sys,
        "argv",
        ["compare_dyna.py", "output/mixed_seed0", "output/ppo_seed0", "--at", "0", "60"],
    )
    runpy.run_path(str(SCRIPTS / "compare_dyna.py"), run_name="__main__")
    assert Path("output/dyna_comparison.png").exists()
