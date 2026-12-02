"""Steering: what to do next so the benchmark measures well, ranked by benefit for cost.

It reads the gate, and the board once there is one, and proposes actions:

  fix_twin                a twin fails the gate, or sits too close to the margin to settle: which way it's off
  add_reference_policies  a task has too few reference policies, or none of some model type
  add_real_trials         a gate is "insufficient" and more real trials would settle it: how many
  real_check              a model waits for its blind real-robot check before tier 1
  add_episodes            two models share a tier and more twin episodes would separate them: how many
  retire_task             the top models pass a task 90% of the time or more: retire it next version
  replace_task            a task doesn't separate the models: they all score about the same

Benefit and cost are both in real trials (100 twin episodes cost like one trial). A gate left unsettled
for a model type costs real trials for every model of that type the version scores, so settling it is
worth `models_per_type * real_only_trials`. Fixing a broken twin and the real check before tier 1 are
treated as necessary. Actions are funded in order of benefit per cost, while the budget lasts and the
benefit covers the cost. `focus` weights the three goals: trust, ranking and freshness.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .board import Board
from .gate import GateConfig, PolicyGap, TaskTrust
from .spec import MODEL_TYPES, Run
from .stats import Z90, Z95, ac_diff

GOALS = {"fix_twin": "trust", "add_reference_policies": "trust", "add_real_trials": "trust",
         "real_check": "ranking", "add_episodes": "ranking", "retire_task": "freshness", "replace_task": "freshness"}
EPISODES_PER_TRIAL = 100
REFERENCE_TRIALS, REFERENCE_EPISODES, CHECK_TRIALS = 30, 1000, 40
NECESSARY, SEPARATION, NEXT_VERSION = 10_000.0, 200.0, 100.0  # benefits, in real trials, of actions with no direct saving
BATCH, SETTLED_TRIALS = 15, 60  # test in batches; a gap still near the margin after 60 trials per policy is the twin's


@dataclass(frozen=True)
class Budget:
    real_trials: int = 600
    episodes: int = 100_000
    models_per_type: int = 10  # models of each type the version is expected to score
    real_only_trials: int = 10  # real trials per model on a task whose twin isn't trusted for its type


@dataclass
class Action:
    kind: str
    target: str
    reason: str
    real_trials: int = 0
    episodes: int = 0
    benefit: float = 0.0  # in real trials
    task: str | None = None
    model_type: str | None = None
    per_policy: int = 0  # add_real_trials: extra trials for each matching reference policy
    funded: bool = False

    @property
    def cost(self) -> float:
        return self.real_trials + self.episodes / EPISODES_PER_TRIAL

    @property
    def ratio(self) -> float:
        return self.benefit / max(1.0, self.cost)


def _settle(gaps: list[PolicyGap], margin: float, cap: int = 300) -> int | None:
    """Extra real trials per policy that would fit the pooled 90% interval inside the margin, at today's rates."""
    k = len(gaps)
    for extra in range(5, cap + 1, 5):
        d = var = 0.0
        for g in gaps:
            (kr, nr), (kt, nt) = g.real, g.twin
            dd, vv = ac_diff(kt, nt, round(kr * (nr + extra) / nr), nr + extra)
            d, var = d + dd, var + vv
        if abs(d / k) + Z90 * math.sqrt(var) / k <= margin:
            return extra
    return None


def _gate_actions(trust: dict[str, TaskTrust], cfg: GateConfig, budget: Budget) -> list[Action]:
    saves = budget.models_per_type * budget.real_only_trials  # what one settled (task, type) saves
    out = []
    for task, t in trust.items():
        enough = len(t.policies) >= cfg.min_policies
        missing = [mt for mt, v in t.types.items() if v.verdict == "untested"]
        need = max(cfg.min_policies - len(t.policies), len(missing))
        if need > 0:
            why = f"{len(t.policies)} reference policies of the {cfg.min_policies} needed"
            why += f"; none trained on {', '.join(missing)} data" if missing else ""
            out.append(Action("add_reference_policies", task, why, need * REFERENCE_TRIALS, need * REFERENCE_EPISODES,
                              saves * len(MODEL_TYPES), task))
        if t.consistency == "fail":
            out.append(Action("fix_twin", task, f"the policies' gaps differ more than trial noise explains "
                              f"(p {t.consistency_p:.3f}, tau {t.tau}): the twin scrambles them", benefit=NECESSARY, task=task))
            continue
        for mt, v in t.types.items():
            members = [g for g in t.policies if g.model_type == mt]
            target = f"{task} / {mt}"
            if v.verdict == "fail":
                off = [g.model for g in members if g.verdict == "off"]
                why = (f"the twin {'overrates' if v.gap > 0 else 'underrates'} {mt}-trained policies by {abs(v.gap):.2f} "
                       f"(90% interval {v.ci90[0]:+.2f} to {v.ci90[1]:+.2f})")
                why += f"; clearly off: {', '.join(off)}" if off else ""
                out.append(Action("fix_twin", target, why, benefit=NECESSARY, task=task, model_type=mt))
            elif v.verdict == "insufficient" and enough:
                extra = _settle(members, cfg.margin)
                if extra is not None:
                    out.append(Action("add_real_trials", target, f"{extra} more real trials for each of {len(members)} "
                                      f"{mt}-trained policies should settle it and save about {saves} later",
                                      extra * len(members), benefit=saves, task=task, model_type=mt, per_policy=extra))
                elif min(g.real[1] for g in members) < SETTLED_TRIALS:
                    out.append(Action("add_real_trials", target, f"the gap ({v.gap:+.2f}) looks close to the ±{cfg.margin} "
                                      f"margin; {BATCH} more trials per policy to measure it again",
                                      BATCH * len(members), benefit=saves / 2, task=task, model_type=mt, per_policy=BATCH))
                else:
                    out.append(Action("fix_twin", target, f"after {SETTLED_TRIALS}+ trials per policy the gap ({v.gap:+.2f}) "
                                      f"is still too close to the ±{cfg.margin} margin", benefit=NECESSARY / 2, task=task,
                                      model_type=mt))
    return out


def _rates(runs: list[Run], submission: str, tasks: list[str], sources=("real", "twin")) -> dict[str, tuple[int, int]]:
    """A submission's normal-condition result per task; twin wins over real when both exist."""
    found = sorted((r for r in runs if r.submission == submission and r.condition == "normal" and r.task in tasks
                    and r.source in sources), key=lambda r: r.source == "twin")
    return {r.task: (r.successes, r.episodes) for r in found}


def _board_actions(board: Board, runs: list[Run], saturation: float) -> list[Action]:
    out = []
    for e in board.entries:
        if e.status == "awaiting_real_check":
            out.append(Action("real_check", e.model, f"scores {e.score:.3f}, in reach of tier 1; needs blind side-by-side "
                              "trials on a real robot", CHECK_TRIALS, benefit=NECESSARY))
    ranked = [e for e in board.entries if e.status == "ranked" and e.tier]
    se = {e.submission: (e.ci95[1] - e.ci95[0]) / (2 * Z95) for e in ranked}
    for a, b in zip(ranked, ranked[1:]):
        if a.tier != b.tier or a.score <= b.score:
            continue
        factor = (Z95 * (se[a.submission] + se[b.submission]) / (a.score - b.score)) ** 2
        now = sum(n for e in (a, b) for _, n in _rates(runs, e.submission, board.tasks, ("twin",)).values())
        if factor > 1 and now:
            out.append(Action("add_episodes", f"{a.model} vs {b.model}", f"they share tier {a.tier}; {factor:.1f}x the "
                              f"twin episodes would separate a {a.score - b.score:.3f} gap",
                              episodes=math.ceil((factor - 1) * now), benefit=SEPARATION))
    rates = [_rates(runs, e.submission, board.tasks) for e in board.entries]  # saturation is about the task: every model counts
    for task in board.tasks:
        scores = sorted((r[task][0] / r[task][1] for r in rates if task in r), reverse=True)
        if len(scores) < 3:
            continue
        if min(scores[:3]) >= saturation:
            out.append(Action("retire_task", task, f"the top three models pass it {min(scores[:3]):.0%} of the time or more",
                              benefit=NEXT_VERSION, task=task))
        elif scores[0] - scores[-1] < 0.05:
            out.append(Action("replace_task", task, f"every model scores within {scores[0] - scores[-1]:.2f} of the others",
                              benefit=NEXT_VERSION, task=task))
    return out


def steer(trust: dict[str, TaskTrust], board: Board | None = None, runs: list[Run] = (), cfg: GateConfig = GateConfig(),
          budget: Budget = Budget(), focus: dict[str, float] | None = None, saturation: float = 0.9) -> list[Action]:
    weights = {"trust": 1.0, "ranking": 1.0, "freshness": 1.0}
    unknown = set(focus or {}) - weights.keys()
    if unknown:
        raise ValueError(f"focus goals are trust, ranking and freshness, not {sorted(unknown)}")
    weights.update(focus or {})
    actions = _gate_actions(trust, cfg, budget) + (_board_actions(board, list(runs), saturation) if board else [])
    for a in actions:
        a.benefit *= weights[GOALS[a.kind]]
    actions = sorted((a for a in actions if a.benefit > 0), key=lambda a: -a.ratio)
    trials, episodes = budget.real_trials, budget.episodes
    for a in actions:
        a.funded = a.ratio >= 1 and a.real_trials <= trials and a.episodes <= episodes
        if a.funded:
            trials, episodes = trials - a.real_trials, episodes - a.episodes
    return actions
