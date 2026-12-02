"""The board: every submission's score with its interval, tiers, and the real check a model needs before
it can sit in tier 1.

Every model is scored on every task. A task counts from the twin for a model only when the gate trusts
that task's twin for the model's type; otherwise that model's score on that task comes from real-robot
trials, which widens its interval. In simulation this ranked models better, with fewer real trials, than
keeping only the tasks trusted for every type (see `simulate`).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from statistics import mean

from .spec import HUMAN, Model, Run, Submission, Version
from .stats import Z95, binom_tail


@dataclass(frozen=True)
class RealCheck:
    """Blind side-by-side trials on a real robot: how often `model` beat `opponent`."""

    model: str
    opponent: str
    wins: int
    losses: int


@dataclass
class Entry:
    submission: str
    model: str
    track: str
    model_type: str
    try_number: int
    score: float
    ci95: tuple[float, float]
    real_tasks: list[str]  # tasks scored on the real robot because the twin isn't trusted for this type
    tier: int | None = None
    status: str = "ranked"  # ranked | awaiting_real_check | failed_real_check | listed_apart
    drops: dict[str, float] = field(default_factory=dict)  # condition -> mean drop from normal, twin tasks
    vs_human: float | None = None  # throughput relative to human teleop on the same tasks


@dataclass
class Board:
    version: str
    tasks: list[str]
    trusted: dict[str, list[str]]  # task -> model types its twin is trusted for
    entries: list[Entry]


def _score(results: list[tuple[int, int]]) -> tuple[float, tuple[float, float]]:
    """Mean success over tasks. The interval covers trial noise only, not the choice of tasks."""
    t = len(results)
    avg = sum(k / n for k, n in results) / t
    var = sum((k + 1) / (n + 2) * (1 - (k + 1) / (n + 2)) / (n + 2) for k, n in results) / t**2
    h = Z95 * math.sqrt(var)
    return round(avg, 4), (round(max(0.0, avg - h), 4), round(min(1.0, avg + h), 4))


def _assign_tiers(entries: list[Entry]) -> None:
    """Tier 1 is every model whose interval reaches the leader's; then repeat with the rest."""
    rest, tier = sorted(entries, key=lambda e: -e.score), 0
    while rest:
        tier += 1
        lead_low = rest[0].ci95[0]
        for e in rest:
            if e.ci95[1] >= lead_low:
                e.tier = tier
        rest = [e for e in rest if e.tier is None]


def _real_check(model: str, checks: list[RealCheck], alpha: float) -> str:
    mine = [c for c in checks if c.model == model and c.wins + c.losses > 0]
    if not mine:
        return "awaiting_real_check"
    worse = any(binom_tail(c.losses, c.wins + c.losses) < alpha for c in mine)
    return "failed_real_check" if worse else "ranked"


def _rate(r: Run) -> float:
    return r.successes / r.episodes


def build_board(version: Version, models: dict[str, Model], submissions: list[Submission], runs: list[Run],
                trusted: dict[str, list[str]], checks: list[RealCheck] = (), alpha: float = 0.05) -> Board:
    tasks = [t.id for t in version.tasks]
    normal = {(r.submission, r.task, r.source): r for r in runs if r.submission and r.condition == "normal"}
    varied = [r for r in runs if r.submission and r.source == "twin" and r.condition != "normal"]
    human = {r.task: r for r in runs if r.model == HUMAN and r.source == "real" and r.seconds and r.successes}

    entries, tries = [], Counter()
    for s in (s for s in submissions if s.version == version.id and s.status == "completed"):
        model = models[s.model]
        tries[(s.model, s.track)] += 1
        used, real_tasks = [], []
        for t in tasks:
            source = "twin" if model.model_type in trusted.get(t, ()) else "real"
            run = normal.get((s.id, t, source))
            if run is None:
                raise ValueError(f"submission {s.id} has no {source} result for task {t}")
            used.append(run)
            if source == "real":
                real_tasks.append(t)
        score, ci = _score([(r.successes, r.episodes) for r in used])
        twin_runs = {r.task: r for r in used if r.source == "twin"}
        drops = {}
        for c in sorted({r.condition for r in varied if r.submission == s.id}):
            pairs = [(twin_runs[r.task], r) for r in varied if r.submission == s.id and r.condition == c and r.task in twin_runs]
            if pairs:
                drops[c] = round(mean(_rate(a) - _rate(b) for a, b in pairs), 4)
        ratios = [(r.successes / r.seconds) / (human[r.task].successes / human[r.task].seconds)
                  for r in used if r.seconds and r.task in human]
        entries.append(Entry(s.id, s.model, s.track, model.model_type, tries[(s.model, s.track)], score, ci, real_tasks,
                             status="listed_apart" if model.affiliated else "ranked", drops=drops,
                             vs_human=round(mean(ratios), 3) if ratios else None))

    _assign_tiers([e for e in entries if e.status == "ranked"])
    for e in entries:
        if e.tier == 1:
            e.status = _real_check(e.model, list(checks), alpha)
            if e.status != "ranked":
                e.tier = None
    # Models held out of tier 1 for their real check sort where they'd rank; the operator's models go last.
    entries.sort(key=lambda e: (e.status == "listed_apart", e.tier or 1, -e.score))
    return Board(version.id, tasks, {t: sorted(trusted.get(t, ())) for t in tasks}, entries)
