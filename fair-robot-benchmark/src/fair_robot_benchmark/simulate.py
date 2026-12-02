"""How well does a benchmark design rank models? A simulator that compares designs under stated assumptions.

It draws a world: models with a true real-robot success rate on each task, and a twin of each task that may
overrate models trained on renders or scramble models on some tasks. Then it runs each benchmark design the
way that design works, and compares the design's ranking with the true one. The assumptions are the
Scenario's parameters; the results hold only as far as those do.

The designs, each reduced to how it measures:
  sim_suite       LIBERO-style: the twin only, 50 episodes a task, never checked against a real robot
  real_to_sim     PolaRiS / X2Real-style: the twin, 1,000 episodes a task, checked once against real robots as a whole
  real_per_task   RoboDojo / RoboChallenge-style: real robots, 10 trials a task
  real_pairwise   RoboArena-style: blind real-robot pairs on random tasks, ranked by win rate
  gated           this benchmark: the trust gate per task and model type, twin scores where trusted, real trials
                  elsewhere; optionally steered, spending part of the real-trial budget where the gate needs it
"""

from __future__ import annotations

import json
import math
import os
import random
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from statistics import mean, pstdev

from .gate import GateConfig, gate
from .spec import MODEL_TYPES, Run
from .stats import kendall_tau
from .steer import Budget, steer

LIFT = {"real": 0.0, "mixed": 0.5, "sim": 1.0}  # share of the render bias each model type gets


@dataclass(frozen=True)
class Scenario:
    name: str
    sim_bias: float = 0.0  # logit points the twin adds to render-trained models (half for mixed)
    bad_twins: float = 0.0  # share of tasks whose twin scrambles models
    scramble: float = 1.0  # logit noise per model on a scrambling twin
    twin_noise: float = 0.2  # logit noise per model and task on every twin
    models: int = 12
    tasks: int = 12
    references: int = 9


SCENARIOS = (
    Scenario("accurate twins"),
    Scenario("render-trained models overrated", sim_bias=1.0),
    Scenario("some twins scramble models", bad_twins=0.3),
    Scenario("both problems", sim_bias=1.0, bad_twins=0.3),
)


@dataclass
class World:
    tasks: list[str]
    models: dict[str, str]  # evaluated models -> model type
    references: dict[str, str]  # reference policies -> model type
    true: dict[tuple[str, str], float]  # (model, task) -> real-robot success rate
    twin: dict[tuple[str, str], float]  # (model, task) -> success rate in the twin


@dataclass
class Outcome:
    scores: dict[str, float]
    real_trials: int
    per_extra_model: float  # real trials each further model costs
    twin_share: float  # share of (model, task) scores taken from the twin


def _logistic(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def _binom(rng: random.Random, n: int, p: float) -> int:
    if n * p * (1 - p) > 9:
        return min(n, max(0, round(rng.gauss(n * p, math.sqrt(n * p * (1 - p))))))
    return sum(rng.random() < p for _ in range(n))


def make_world(sc: Scenario, rng: random.Random) -> World:
    tasks = [f"t{j}" for j in range(sc.tasks)]
    hard = {t: rng.gauss(0, 1) for t in tasks}
    bad = set(rng.sample(tasks, round(sc.bad_twins * sc.tasks)))
    true, twin = {}, {}

    def draw(prefix: str, n: int) -> dict[str, str]:
        group = {}
        for i in range(n):
            m, mt, skill = f"{prefix}{i}", MODEL_TYPES[i % 3], rng.gauss(0, 1)
            group[m] = mt
            for t in tasks:
                logit = skill - hard[t] + rng.gauss(0, 0.5)
                noise = rng.gauss(0, sc.twin_noise) + (rng.gauss(0, sc.scramble) if t in bad else 0.0)
                true[m, t], twin[m, t] = _logistic(logit), _logistic(logit + sc.sim_bias * LIFT[mt] + noise)
        return group

    models = draw("m", sc.models)
    return World(tasks, models, draw("ref", sc.references), true, twin)


def _twin_mean(w: World, rng: random.Random, m: str, episodes: int) -> float:
    return mean(_binom(rng, episodes, w.twin[m, t]) / episodes for t in w.tasks)


def sim_suite(w: World, rng: random.Random) -> Outcome:
    return Outcome({m: _twin_mean(w, rng, m, 50) for m in w.models}, 0, 0, 1.0)


def real_to_sim(w: World, rng: random.Random) -> Outcome:
    check = len(w.references) * 30 * 3  # a one-off correlation study on three tasks
    return Outcome({m: _twin_mean(w, rng, m, 1000) for m in w.models}, check, 0, 1.0)


def real_per_task(w: World, rng: random.Random, trials: int = 10) -> Outcome:
    scores = {m: mean(_binom(rng, trials, w.true[m, t]) / trials for t in w.tasks) for m in w.models}
    per_model = trials * len(w.tasks)
    return Outcome(scores, per_model * len(w.models), per_model, 0.0)


def real_pairwise(w: World, rng: random.Random, per_model: int = 50) -> Outcome:
    wins, games, ms = Counter(), Counter(), list(w.models)
    for _ in range(per_model * len(ms) // 2):
        a, b = rng.sample(ms, 2)
        t = rng.choice(w.tasks)
        sa, sb = rng.random() < w.true[a, t], rng.random() < w.true[b, t]
        wins[a] += 0.5 if sa == sb else float(sa)
        wins[b] += 0.5 if sa == sb else float(sb)
        games[a], games[b] = games[a] + 1, games[b] + 1
    return Outcome({m: wins[m] / max(1, games[m]) for m in ms}, per_model * len(ms), 2 * per_model, 0.0)


def _more_trials(w: World, rng: random.Random, runs: list[Run], task: str, model_type: str | None, extra: int) -> list[Run]:
    out = []
    for r in runs:
        if r.source == "real" and r.task == task and model_type in (None, w.references[r.model]):
            r = Run(r.task, r.model, "real", r.successes + _binom(rng, extra, w.true[r.model, r.task]), r.episodes + extra)
        out.append(r)
    return out


def gated(w: World, rng: random.Random, trials: int = 30, steer_budget: int = 0, real_only_trials: int = 10,
          models_per_type: int = 10, cfg: GateConfig = GateConfig()) -> Outcome:
    runs = []
    for r in w.references:
        for t in w.tasks:
            runs += [Run(t, r, "real", _binom(rng, trials, w.true[r, t]), trials),
                     Run(t, r, "twin", _binom(rng, 1000, w.twin[r, t]), 1000)]
    used = len(w.references) * len(w.tasks) * trials
    trust = gate(runs, w.references, cfg)
    left = steer_budget
    while left > 0:
        budget = Budget(left, 0, models_per_type, real_only_trials)
        funded = [a for a in steer(trust, runs=runs, cfg=cfg, budget=budget) if a.funded and a.kind == "add_real_trials"]
        if not funded:
            break
        for a in funded:
            runs = _more_trials(w, rng, runs, a.task, a.model_type, a.per_policy)
            left, used = left - a.real_trials, used + a.real_trials
        trust = gate(runs, w.references, cfg)

    trusted = {t: set(trust[t].trusted_types()) for t in w.tasks}
    scores, real_cells = {}, Counter()
    for m, mt in w.models.items():
        rates = []
        for t in w.tasks:
            if mt in trusted[t]:
                rates.append(_binom(rng, 1000, w.twin[m, t]) / 1000)
            else:
                rates.append(_binom(rng, real_only_trials, w.true[m, t]) / real_only_trials)
                real_cells[m] += 1
        scores[m] = mean(rates)
    real = sum(real_cells.values()) * real_only_trials
    cells = len(w.models) * len(w.tasks)
    return Outcome(scores, used + real, real / len(w.models), 1 - sum(real_cells.values()) / cells)


def judge(w: World, o: Outcome) -> dict[str, float]:
    """How close a design's ranking is to the truth: the models' mean real success over all tasks."""
    truth = {m: mean(w.true[m, t] for t in w.tasks) for m in w.models}
    ms = list(w.models)
    rank_true = {m: i for i, m in enumerate(sorted(ms, key=lambda m: -truth[m]))}
    rank_got = {m: i for i, m in enumerate(sorted(ms, key=lambda m: -o.scores[m]))}
    clear = [(a, b) for a, b in combinations(ms, 2) if abs(truth[a] - truth[b]) >= 0.05]
    wrong = sum((truth[a] - truth[b]) * (o.scores[a] - o.scores[b]) < 0 for a, b in clear)
    return {
        "tau": kendall_tau([truth[m] for m in ms], [o.scores[m] for m in ms]),
        "top1": float(rank_got[min(ms, key=rank_true.get)] == 0),
        "order_errors": wrong / len(clear) if clear else 0.0,
        "sim_overrated_by": mean(rank_true[m] - rank_got[m] for m in ms if w.models[m] == "sim"),
        "real_trials": o.real_trials,
        "per_extra_model": o.per_extra_model,
        "twin_share": o.twin_share,
    }


def designs(sc: Scenario) -> dict:
    """Every design to compare. The steered gate gets the same real-trial budget as the plain one."""
    reference_cells = sc.references * sc.tasks
    return {
        "Simulation suite (LIBERO-style)": sim_suite,
        "Real-to-sim, checked once (PolaRiS / X2Real-style)": real_to_sim,
        "Real robots, 10 trials a task (RoboDojo-style)": real_per_task,
        "Real robots, blind pairs (RoboArena-style)": real_pairwise,
        "Trust gate, 30 trials per reference": gated,
        "Trust gate + steering, same budget": lambda w, rng: gated(w, rng, trials=15, steer_budget=15 * reference_cells),
    }


def write_demo(sc: Scenario, seed: int, out: str) -> dict[str, float]:
    """A full set of benchmark files from one simulated world, plus truth.json to check the board against.
    Every submission gets twin and real results on every task; the board uses whichever the gate allows."""
    rng = random.Random(f"{sc.name}/{seed}")
    w = make_world(sc, rng)
    runs = []
    for r in w.references:
        for t in w.tasks:
            runs += [Run(t, r, "real", _binom(rng, 30, w.true[r, t]), 30),
                     Run(t, r, "twin", _binom(rng, 1000, w.twin[r, t]), 1000)]
    for m in w.models:
        for t in w.tasks:
            runs += [Run(t, m, "twin", _binom(rng, 1000, w.twin[m, t]), 1000, submission=f"s-{m}"),
                     Run(t, m, "real", _binom(rng, 10, w.true[m, t]), 10, submission=f"s-{m}")]
    truth = dict(sorted(((m, round(mean(w.true[m, t] for t in w.tasks), 4)) for m in w.models), key=lambda x: -x[1]))
    files = {
        "version.json": {"id": "demo", "picking_rule": f"Every task of a simulated world ({sc.name}, seed {seed}).",
                         "tasks": [{"id": t, "robot": "simulated", "instruction": f"simulated task {t}",
                                    "scorer": "simulated", "public": False} for t in w.tasks]},
        "models.json": [{"id": m, "maker": "simulated", "model_type": mt, "adapter": "simulated",
                         "hardware_profile": "simulated"} for m, mt in {**w.references, **w.models}.items()],
        "submissions.json": [{"id": f"s-{m}", "model": m, "version": "demo", "track": "as_shipped"} for m in w.models],
        "runs.json": [{k: v for k, v in vars(r).items() if v is not None} for r in runs],
        "truth.json": truth,
    }
    os.makedirs(out, exist_ok=True)
    for name, data in files.items():
        with open(os.path.join(out, name), "w") as f:
            json.dump(data, f, indent=1)
    return truth


def compare(scenarios: tuple[Scenario, ...] = SCENARIOS, seeds: int = 20) -> list[dict]:
    """Every design on the same worlds, `seeds` worlds per scenario. Returns one row per scenario and design."""
    rows = []
    for sc in scenarios:
        results: dict[str, list[dict]] = {}
        for seed in range(seeds):
            world = make_world(sc, random.Random(f"{sc.name}/{seed}"))
            for i, (name, run) in enumerate(designs(sc).items()):
                results.setdefault(name, []).append(judge(world, run(world, random.Random(f"{sc.name}/{seed}/{i}"))))
        for name, rs in results.items():
            row = {"scenario": sc.name, "design": name, "seeds": seeds}
            for key in rs[0]:
                row[key] = round(mean(r[key] for r in rs), 3)
            row["tau_sd"] = round(pstdev(r["tau"] for r in rs), 3)
            rows.append(row)
    return rows
