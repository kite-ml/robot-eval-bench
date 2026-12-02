"""End to end: reference runs through the gate, then submissions onto the board, all through `frb`."""

import json

from fair_robot_benchmark.cli import main

VERSION = {"id": "2027", "picking_rule": "One task per partner cell.", "tasks": [
    {"id": "cell", "robot": "single arm", "instruction": "Put the brick in the box.", "scorer": "task_stage@1.2.0", "public": False}]}


def write(tmp_path, name, data):
    path = tmp_path / name
    path.write_text(json.dumps(data))
    return str(path)


def setup(tmp_path):
    types = ["real", "sim", "mixed"] * 3
    models = [{"id": f"p{i}", "maker": "Kite", "model_type": types[i], "adapter": "so101", "hardware_profile": "thor"}
              for i in range(9)]
    models += [{"id": "lab-a", "maker": "Lab A", "model_type": "real", "adapter": "a", "hardware_profile": "thor"},
               {"id": "lab-b", "maker": "Lab B", "model_type": "sim", "adapter": "b", "hardware_profile": "thor"}]
    runs = []
    for i in range(9):
        rate = (i + 1) / 10
        runs += [{"task": "cell", "model": f"p{i}", "source": "real", "successes": round(rate * 30), "episodes": 30},
                 {"task": "cell", "model": f"p{i}", "source": "twin", "successes": round(rate * 1000) + 5, "episodes": 1000}]
    runs += [{"task": "cell", "model": "lab-a", "source": "twin", "successes": 910, "episodes": 1000, "submission": "s1"},
             {"task": "cell", "model": "lab-b", "source": "twin", "successes": 400, "episodes": 1000, "submission": "s2"}]
    subs = [{"id": "s1", "model": "lab-a", "version": "2027", "track": "as_shipped"},
            {"id": "s2", "model": "lab-b", "version": "2027", "track": "fine_tuned"}]
    return {k: write(tmp_path, f"{k}.json", v) for k, v in
            {"version": VERSION, "models": models, "runs": runs, "submissions": subs}.items()}


def test_gate_then_board(tmp_path, capsys):
    f = setup(tmp_path)
    assert main(["gate", "--version", f["version"], "--models", f["models"], "--runs", f["runs"], "--json"]) == 0
    trust = json.loads(capsys.readouterr().out)
    assert trust["trusted"] == {"cell": ["mixed", "real", "sim"]}
    trust_path = write(tmp_path, "trust.json", trust)

    assert main(["board", "--version", f["version"], "--models", f["models"], "--runs", f["runs"],
                 "--submissions", f["submissions"], "--trust", trust_path]) == 0
    out = capsys.readouterr().out
    assert "| lab-a | as_shipped | 1 | 0.910 |" in out and "awaiting real check" in out
    assert "| 2 | lab-b | fine_tuned |" in out


def test_gate_markdown_shows_every_policy(tmp_path, capsys):
    f = setup(tmp_path)
    assert main(["gate", "--version", f["version"], "--models", f["models"], "--runs", f["runs"]]) == 0
    out = capsys.readouterr().out
    assert "## cell" in out and "| real | pass | 3 |" in out
    assert sum(line.startswith("| p") for line in out.splitlines()) == 9


def test_steer_and_compare(tmp_path, capsys):
    f = setup(tmp_path)
    assert main(["steer", "--version", f["version"], "--models", f["models"], "--runs", f["runs"],
                 "--submissions", f["submissions"]]) == 0
    out = capsys.readouterr().out
    assert "| yes | real check | lab-a |" in out
    assert main(["compare", "--seeds", "1"]) == 0
    out = capsys.readouterr().out
    assert out.count("## ") == 4 and "Trust gate + steering, same budget" in out


def test_demo_runs_end_to_end_and_finds_the_true_best_model(tmp_path, capsys):
    d = tmp_path / "demo"
    assert main(["demo", "--out", str(d)]) == 0
    capsys.readouterr()
    files = {k: str(d / f"{k}.json") for k in ("version", "models", "runs", "submissions")}
    base = ["--version", files["version"], "--models", files["models"], "--runs", files["runs"]]
    assert main(["gate", *base, "--json"]) == 0
    (d / "trust.json").write_text(capsys.readouterr().out)
    assert main(["board", *base, "--submissions", files["submissions"], "--trust", str(d / "trust.json"), "--json"]) == 0
    board = json.loads(capsys.readouterr().out)
    best = next(iter(json.loads((d / "truth.json").read_text())))
    assert board["entries"][0]["model"] == best and board["entries"][0]["status"] == "awaiting_real_check"
    assert main(["steer", *base, "--submissions", files["submissions"]]) == 0
    assert "| yes | real check | " + best + " |" in capsys.readouterr().out


def test_compare_with_your_own_assumptions(capsys):
    assert main(["compare", "--seeds", "1", "--sim-bias", "0.5", "--bad-twins", "0.1"]) == 0
    out = capsys.readouterr().out
    assert out.count("## ") == 1 and "## your assumptions" in out


def test_run_needs_an_api_key(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("KITE_API_KEY", raising=False)
    jobs = write(tmp_path, "jobs.json", [])
    assert main(["run", "--version", "2027", "--jobs", jobs, "--out", str(tmp_path / "runs.json")]) == 2
    assert "KITE_API_KEY" in capsys.readouterr().err


def test_judge_and_seed(tmp_path, capsys, monkeypatch):
    path = write(tmp_path, "labels.json", [{"label": False, "verdict": False}] * 40 + [{"label": True, "verdict": True}] * 40)
    assert main(["judge", path]) == 0
    assert "Usable for real video: yes" in capsys.readouterr().out
    assert main(["seed", "--version", "2027", "--task", "cell", "--split", "practice"]) == 0
    assert capsys.readouterr().out.startswith("seed_base ")
    monkeypatch.setenv("FRB_SECRET", "s3cret")
    assert main(["seed", "--version", "2027", "--task", "cell", "--split", "test"]) == 0
    assert "commitment " in capsys.readouterr().out


def test_errors_are_reported_not_raised(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("FRB_SECRET", raising=False)
    assert main(["seed", "--version", "2027", "--task", "cell", "--split", "test"]) == 2
    assert "secret" in capsys.readouterr().err
