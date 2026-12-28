import json
import sys
from pathlib import Path

import pytest

from conslaw.simulate import simulate

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import run_search  # noqa: E402


@pytest.mark.parametrize("dataset", ["a", "b", "C", "", "AB"])
def test_make_rejects_unknown_dataset(dataset):
    with pytest.raises(ValueError, match="unknown dataset"):
        run_search.make(dataset, 0.0, 0)


def test_make_dispatches_known_datasets(monkeypatch):
    monkeypatch.setattr(run_search, "simulate", lambda n, samples, noise, seed: ("A", n, samples, noise, seed))
    monkeypatch.setattr(run_search, "fixed_L_orbits", lambda noise, seed: ("B", noise, seed))

    assert run_search.make("A", 0.01, 3) == ("A", run_search.N_ORBITS, run_search.SAMPLES, 0.01, 3)
    assert run_search.make("B", 0.01, 3) == ("B", 0.01, 3)


@pytest.mark.parametrize("old_inputs", [None, "x y vx vy mu", "x y vx vy mu r"])
def test_resume_distinguishes_input_configurations(tmp_path, monkeypatch, capsys, old_inputs):
    path = tmp_path / "runs.json"
    existing = {"dataset": "B", "noise": 0.01, "seed": 0}
    if old_inputs is not None:
        existing["inputs"] = old_inputs
    path.write_text(json.dumps([existing]))

    calls = []

    class Equations:
        def iterrows(self):
            yield 0, {"equation": "x * vy - y * vx", "complexity": 7, "loss": 0.1}

    def fake_pysr(X, orbit, seed, niterations, max_size=20, add_r=False):
        calls.append(add_r)
        return Equations()

    monkeypatch.setattr(run_search, "run_pysr", fake_pysr)
    monkeypatch.setattr(run_search, "make",
                        lambda dataset, noise, seed: simulate(5, 8, noise, seed))
    monkeypatch.setattr(run_search, "classify", lambda equation: "angular momentum")

    def run(add_r):
        args = ["run_search.py", "--datasets", "B", "--noise", "0.01",
                "--stability-seeds", "--out", str(path)]
        monkeypatch.setattr(sys, "argv", args + (["--add-r"] if add_r else []))
        run_search.main()
        return capsys.readouterr().out

    existing_has_r = old_inputs == "x y vx vy mu r"
    before = path.read_bytes()
    output = run(existing_has_r)
    assert calls == []
    assert path.read_bytes() == before

    run(not existing_has_r)
    assert calls == [not existing_has_r]
    saved = json.loads(path.read_text())
    assert len(saved) == 2
    assert saved[0] == existing
    assert saved[1]["inputs"] == ("x y vx vy mu" if existing_has_r else "x y vx vy mu r")
    assert "skip" in output.lower()
    assert "B" in output and "noise=0.01" in output and "seed=0" in output

    before = path.read_bytes()
    for add_r in (False, True):
        assert "skip" in run(add_r).lower()
    assert calls == [not existing_has_r]
    assert path.read_bytes() == before


@pytest.mark.parametrize("value", ["0", "-2", "1.5"])
def test_invalid_max_size(monkeypatch, value):
    monkeypatch.setattr(sys, "argv", ["run_search.py", "--max-size", value])
    with pytest.raises(SystemExit) as exc:
        run_search.main()
    assert exc.value.code == 2


def test_max_size_is_saved_and_used_for_resume(tmp_path, monkeypatch):
    path = tmp_path / "runs.json"
    legacy = {"dataset": "B", "noise": 0.0, "seed": 0}
    path.write_text(json.dumps([legacy]))
    calls = []

    class Equations:
        def iterrows(self):
            yield 0, {"equation": "x * vy - y * vx", "complexity": 7, "loss": 0.1}

    def fake_pysr(X, orbit, seed, niterations, max_size, add_r=False):
        calls.append(max_size)
        return Equations()

    monkeypatch.setattr(run_search, "run_pysr", fake_pysr)
    monkeypatch.setattr(run_search, "make",
                        lambda dataset, noise, seed: simulate(5, 8, noise, seed))
    monkeypatch.setattr(run_search, "classify", lambda equation: "angular momentum")

    def run(*size_args):
        monkeypatch.setattr(sys, "argv", [
            "run_search.py", "--datasets", "B", "--noise", "0",
            "--stability-seeds", "--out", str(path), *size_args,
        ])
        run_search.main()

    before = path.read_bytes()
    run()
    run("--max-size", "20")
    assert calls == []
    assert path.read_bytes() == before

    run("--max-size", "32")
    saved = json.loads(path.read_text())
    assert calls == [32]
    assert saved[0] == legacy
    assert saved[1]["max_size"] == 32
    before = path.read_bytes()
    run("--max-size", "32")
    assert calls == [32]
    assert path.read_bytes() == before

    # A new result file persists the default too, even without an explicit flag.
    path.unlink()
    run()
    assert calls == [32, 20]
    assert json.loads(path.read_text())[0]["max_size"] == 20
