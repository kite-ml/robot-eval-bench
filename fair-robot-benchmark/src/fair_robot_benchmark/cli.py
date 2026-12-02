"""frb: run the trust gate, build the board, steer, compare designs, run jobs, check a judge, print seeds.

  frb gate    --version v.json --models m.json --runs runs.json [--trials trials.csv] [--json]
  frb board   --version v.json --models m.json --submissions s.json --runs runs.json --trust trust.json
              [--checks checks.json] [--trials trials.csv] [--json]
  frb steer   --version v.json --models m.json --runs runs.json [--submissions s.json --checks checks.json]
              [--trials trials.csv] [--real-trials N] [--episodes N] [--focus trust=1,ranking=1,freshness=1] [--json]
  frb compare [--seeds N] [--sim-bias X --bad-twins X --models N --tasks N] [--json]
  frb demo    --out DIR [--scenario NAME] [--seed N]     (a full simulated benchmark plus truth.json)
  frb run     --version V --jobs jobs.json --out runs.json     (KITE_API_KEY; test jobs read FRB_SECRET)
  frb judge   labels.json [--json]
  frb seed    --version V --task T --split practice|test     (test reads the secret from FRB_SECRET)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict

from .board import Board, RealCheck, build_board
from .draws import commitment, seed_base
from .gate import GateConfig, TaskTrust, gate
from .importers import runs_from_trials_csv
from .judge import JudgeReport, check_judge
from .runner import API, Job, KiteEvaluations, run_jobs
from .simulate import SCENARIOS, Scenario, compare, write_demo
from .spec import SpecError, load_models, load_runs, load_submissions, load_version
from .steer import Action, Budget, steer


def _load(path: str):
    with open(path) as f:
        return json.load(f)


def _runs(a) -> list:
    return load_runs(_load(a.runs)) + (runs_from_trials_csv(a.trials) if a.trials else [])


def _pct(x: float) -> str:
    return f"{x:+.2f}"


def _gate_md(trust: dict[str, TaskTrust]) -> str:
    out = []
    for t in trust.values():
        p = f" (p {t.consistency_p:.3f})" if t.consistency_p is not None else ""
        out += [f"## {t.task}", "", f"Consistency over {len(t.policies)} reference policies: {t.consistency}{p}. "
                f"Rank agreement, for the record: tau {t.tau}." +
                (f" Episode agreement (kappa): {t.kappa:.2f}." if t.kappa is not None else ""), "",
                "| Model type | Verdict | Policies | Gap, twin minus real | 90% interval |", "|---|---|---|---|---|"]
        for v in t.types.values():
            ci = f"{_pct(v.ci90[0])} to {_pct(v.ci90[1])}" if v.ci90 else ""
            out.append(f"| {v.model_type} | {v.verdict} | {v.policies} | {_pct(v.gap) if v.gap is not None else ''} | {ci} |")
        out += ["", "| Policy | Type | Real | Twin | Gap | 95% interval | Verdict |", "|---|---|---|---|---|---|---|"]
        out += [f"| {g.model} | {g.model_type} | {g.real[0]}/{g.real[1]} | {g.twin[0]}/{g.twin[1]} | {_pct(g.gap)} "
                f"| {_pct(g.ci95[0])} to {_pct(g.ci95[1])} | {g.verdict} |" for g in t.policies]
        out.append("")
    return "\n".join(out)


def _board_md(b: Board) -> str:
    out = [f"# Board, version {b.version}", "", "Twin trusted for: " +
           "; ".join(f"{t} ({', '.join(types) or 'no type'})" for t, types in b.trusted.items()) + ".", "",
           "| Tier | Model | Track | Try | Score | 95% interval | Real-robot tasks | Drop by condition | vs human | Status |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for e in b.entries:
        drops = ", ".join(f"{c} {d:+.2f}" for c, d in e.drops.items())
        human = f"{e.vs_human:.2f}" if e.vs_human is not None else ""
        out.append(f"| {e.tier or ''} | {e.model} | {e.track} | {e.try_number} | {e.score:.3f} "
                   f"| {e.ci95[0]:.3f} to {e.ci95[1]:.3f} | {len(e.real_tasks)} | {drops} | {human} "
                   f"| {e.status.replace('_', ' ')} |")
    return "\n".join(out)


def _steer_md(actions: list[Action]) -> str:
    out = ["| Do | Action | Target | Why | Real trials | Episodes | Benefit per cost |", "|---|---|---|---|---|---|---|"]
    out += [f"| {'yes' if a.funded else 'later'} | {a.kind.replace('_', ' ')} | {a.target} | {a.reason} "
            f"| {a.real_trials} | {a.episodes} | {a.ratio:.1f} |" for a in actions]
    return "\n".join(out) if actions else "Nothing to do: every gate is settled and the board needs nothing."


def _compare_md(rows: list[dict]) -> str:
    out = []
    for scenario in dict.fromkeys(r["scenario"] for r in rows):
        out += [f"## {scenario}", "", "| Design | Rank match (tau) | Best model found | Clear pairs out of order "
                "| Render-trained models moved up | Real trials | Real trials per extra model | From the twin |",
                "|---|---|---|---|---|---|---|---|"]
        out += [f"| {r['design']} | {r['tau']:.2f} ± {r['tau_sd']:.2f} | {r['top1']:.0%} | {r['order_errors']:.1%} "
                f"| {r['sim_overrated_by']:+.1f} places | {r['real_trials']:,.0f} | {r['per_extra_model']:,.0f} "
                f"| {r['twin_share']:.0%} |" for r in rows if r["scenario"] == scenario]
        out.append("")
    return "\n".join(out)


def _judge_md(r: JudgeReport) -> str:
    rows = [("Accuracy", r.accuracy), ("Failures caught", r.failures_caught), ("Successes kept", r.successes_kept)]
    out = ["| | Right | Of | 95% interval |", "|---|---|---|---|"]
    out += [f"| {name} | {x.hits} | {x.total} | {x.ci95[0]:.3f} to {x.ci95[1]:.3f} |" for name, x in rows]
    return "\n".join(out + ["", f"No answer: {r.abstained}. Usable for real video: {'yes' if r.usable else 'no'}."])


def _cmd_gate(a) -> str:
    version = load_version(_load(a.version))
    models = load_models(_load(a.models))
    trust = gate(_runs(a), {m.id: m.model_type for m in models.values()}, GateConfig(**version.gate))
    if a.json:
        return json.dumps({"trusted": {k: t.trusted_types() for k, t in trust.items()},
                           "tasks": {k: asdict(t) for k, t in trust.items()}}, indent=2)
    return _gate_md(trust)


def _cmd_board(a) -> str:
    version = load_version(_load(a.version))
    models = load_models(_load(a.models))
    subs = load_submissions(_load(a.submissions), version, models)
    checks = [RealCheck(**c) for c in _load(a.checks)] if a.checks else []
    board = build_board(version, models, subs, _runs(a), _load(a.trust)["trusted"], checks)
    return json.dumps(asdict(board), indent=2) if a.json else _board_md(board)


def _cmd_steer(a) -> str:
    version = load_version(_load(a.version))
    models = load_models(_load(a.models))
    cfg, runs = GateConfig(**version.gate), _runs(a)
    trust = gate(runs, {m.id: m.model_type for m in models.values()}, cfg)
    board = None
    if a.submissions:
        subs = load_submissions(_load(a.submissions), version, models)
        checks = [RealCheck(**c) for c in _load(a.checks)] if a.checks else []
        board = build_board(version, models, subs, runs, {k: t.trusted_types() for k, t in trust.items()}, checks)
    focus = {k: float(v) for k, v in (p.split("=") for p in a.focus.split(","))} if a.focus else None
    actions = steer(trust, board, runs, cfg, Budget(a.real_trials, a.episodes, a.models_per_type), focus)
    return json.dumps([asdict(x) for x in actions], indent=2) if a.json else _steer_md(actions)


def _cmd_compare(a) -> str:
    custom = {k: v for k, v in (("sim_bias", a.sim_bias), ("bad_twins", a.bad_twins), ("models", a.models),
                                ("tasks", a.tasks)) if v is not None}
    rows = compare((Scenario("your assumptions", **custom),) if custom else SCENARIOS, seeds=a.seeds)
    return json.dumps(rows, indent=2) if a.json else _compare_md(rows)


def _cmd_demo(a) -> str:
    scenario = next(s for s in SCENARIOS if s.name == a.scenario)
    truth = write_demo(scenario, a.seed, a.out)
    return (f"Wrote a simulated benchmark to {a.out} ({scenario.name}, seed {a.seed}): version.json, models.json, "
            f"submissions.json, runs.json and truth.json. Best model in truth: {next(iter(truth))}.")


def _cmd_run(a) -> str:
    api_key = os.environ.get("KITE_API_KEY")
    if not api_key:
        raise ValueError("set KITE_API_KEY to an API key with the evaluations scope")
    jobs = [Job(**j) for j in _load(a.jobs)]
    secret = os.environ.get("FRB_SECRET", "").encode() or None
    runs, errors = run_jobs(KiteEvaluations(api_key, os.environ.get("KITE_API_URL", API)), jobs, a.version, secret)
    existing = _load(a.out) if os.path.exists(a.out) else []
    with open(a.out, "w") as f:
        json.dump(existing + [asdict(r) for r in runs], f, indent=2)
    return "\n".join([f"{len(runs)} runs added to {a.out}", *errors])


def _cmd_judge(a) -> str:
    report = check_judge(_load(a.labels))
    return json.dumps(asdict(report), indent=2) if a.json else _judge_md(report)


def _cmd_seed(a) -> str:
    secret = os.environ.get("FRB_SECRET", "").encode() or None
    lines = [f"seed_base {seed_base(a.version, a.task, a.split, secret)}"]
    if a.split == "test":
        lines.append(f"commitment {commitment(a.version, a.task, secret)}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="frb", description="Fair Robot Benchmark tools.")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("gate", "board", "steer"):
        s = sub.add_parser(name)
        s.add_argument("--version", required=True)
        s.add_argument("--models", required=True)
        s.add_argument("--runs", required=True)
        s.add_argument("--trials")
        s.add_argument("--json", action="store_true")
        if name != "gate":
            s.add_argument("--submissions", required=name == "board")
            s.add_argument("--checks")
        if name == "board":
            s.add_argument("--trust", required=True)
        if name == "steer":
            s.add_argument("--real-trials", type=int, default=Budget.real_trials)
            s.add_argument("--episodes", type=int, default=Budget.episodes)
            s.add_argument("--models-per-type", type=int, default=Budget.models_per_type)
            s.add_argument("--focus")
    c = sub.add_parser("compare")
    c.add_argument("--seeds", type=int, default=20)
    c.add_argument("--sim-bias", type=float, help="logit points the twin adds to render-trained models")
    c.add_argument("--bad-twins", type=float, help="share of tasks whose twin scrambles models")
    c.add_argument("--models", type=int)
    c.add_argument("--tasks", type=int)
    c.add_argument("--json", action="store_true")
    d = sub.add_parser("demo")
    d.add_argument("--out", required=True)
    d.add_argument("--scenario", default=SCENARIOS[1].name, choices=[s.name for s in SCENARIOS])
    d.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("run")
    r.add_argument("--version", required=True)
    r.add_argument("--jobs", required=True)
    r.add_argument("--out", required=True)
    j = sub.add_parser("judge")
    j.add_argument("labels")
    j.add_argument("--json", action="store_true")
    sd = sub.add_parser("seed")
    sd.add_argument("--version", required=True)
    sd.add_argument("--task", required=True)
    sd.add_argument("--split", required=True, choices=("practice", "test"))

    a = p.parse_args(argv)
    commands = {"gate": _cmd_gate, "board": _cmd_board, "steer": _cmd_steer, "compare": _cmd_compare, "demo": _cmd_demo,
                "run": _cmd_run, "judge": _cmd_judge, "seed": _cmd_seed}
    try:
        print(commands[a.cmd](a))
    except (SpecError, ValueError, KeyError, OSError) as e:
        print(f"frb: {e}", file=sys.stderr)
        return 2
    return 0
