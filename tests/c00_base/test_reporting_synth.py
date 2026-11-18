import json
import subprocess
from pathlib import Path

import numpy as np

from d3p.common.config import load_config
from d3p.common.reporting import git_info, write_report
from d3p.common.synth import trajectory

CFG = Path(__file__).resolve().parents[2] / "configs" / "pipeline.yaml"


def test_report_contains_commit_config_and_results(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "f.txt").write_text("x")
    cfg = load_config(CFG)
    jp, mp = write_report("c00", {"tests": 3}, cfg, repo, tmp_path / "out")
    rec = json.loads(jp.read_text(encoding="utf-8"))
    assert rec["component"] == "c00" and rec["results"] == {"tests": 3}
    assert rec["git"]["commit"] == "no-commit" and rec["git"]["dirty"] is True      # no commit yet -> flagged
    assert len(rec["config_hash"]) == 16 and rec["env"]["numpy"]
    assert "c00" in mp.read_text(encoding="utf-8")
    assert "dirty" in jp.name


def test_clean_commit_is_reported_as_clean(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    run = lambda *a: subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True, capture_output=True)
    run("init", "-q")
    (repo / "f.txt").write_text("x")
    run("add", "f.txt")
    run("commit", "-q", "-m", "init")
    g = git_info(repo)
    assert len(g["commit"]) == 12 and g["dirty"] is False
    (repo / "reports").mkdir()
    (repo / "reports" / "r.json").write_text("{}")
    assert git_info(repo)["dirty"] is False            # a report file does not make the tree dirty
    (repo / "f.txt").write_text("changed")
    assert git_info(repo)["dirty"] is True


def test_synthetic_trajectories_are_deterministic_and_seeded():
    for kind in ("line", "spin", "stop_go", "loop"):
        a, b = trajectory(kind, 60, seed=3, noise=0.01), trajectory(kind, 60, seed=3, noise=0.01)
        assert np.array_equal(a, b)
        assert not np.array_equal(a, trajectory(kind, 60, seed=4, noise=0.01))


def test_synthetic_trajectories_have_the_stated_shape():
    line = trajectory("line", 21, step=0.1)
    assert np.isclose(line[-1, 0], 2.0) and np.allclose(line[:, 1:], 0)
    spin = trajectory("spin", 30)
    assert np.allclose(spin[:, :2], 0) and spin[-1, 2] > spin[0, 2]
    stop = trajectory("stop_go", 40, step=0.05)
    assert np.isclose(stop[-1, 0], 0.05 * 20)           # moves in half of the steps
    loop = trajectory("loop", 120)
    assert np.hypot(*(loop[0, :2] - loop[-1, :2])) < 0.2  # closes up to one step
