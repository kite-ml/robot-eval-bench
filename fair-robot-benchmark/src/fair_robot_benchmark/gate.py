"""The trust gate: does a task's twin agree with the real robot, for each kind of model?

Reference policies run on the real robot and in the twin. Each policy's gap is its twin success rate minus
its real one. A task's twin is trusted for a model type only when:
  1. consistency: the gaps differ between policies no more than trial noise explains, once each model
     type's own average gap is taken out (a chi-square test). A twin that scrambles policies fails it,
     and
  2. calibration: for the policies of that type, the pooled 90% interval of the gap sits inside the
     published margin, with no single policy clearly off.

Trust is per type because a twin can be fair to models trained on real images and still overrate models
trained on its own renders. A clear miss is a fail; anything that is neither a clear pass nor a clear fail
is "insufficient", never rounded up to a pass.

An earlier version tested the ranking with Kendall's tau. In simulation, 30 real trials made tau fall
under the bar for about one accurate twin in six, because tau ignores how noisy each policy's real rate
is. The consistency test uses that noise. Tau is still reported.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .spec import HUMAN, MODEL_TYPES, Run, SpecError
from .stats import Z90, Z95, ac_diff, chi2_sf, cohen_kappa, kendall_tau


@dataclass(frozen=True)
class GateConfig:
    margin: float = 0.15
    min_policies: int = 8
    alpha: float = 0.05


@dataclass
class PolicyGap:
    model: str
    model_type: str
    real: tuple[int, int]
    twin: tuple[int, int]
    gap: float  # twin rate minus real rate; positive means the twin overrates the policy
    ci95: tuple[float, float]
    verdict: str  # ok | off | unclear


@dataclass
class TypeTrust:
    model_type: str
    verdict: str  # pass | fail | insufficient | untested
    policies: int = 0
    gap: float | None = None
    ci90: tuple[float, float] | None = None


@dataclass
class TaskTrust:
    task: str
    policies: list[PolicyGap]
    tau: float | None  # rank agreement between robot and twin, for the record
    consistency: str  # ok | fail | insufficient
    consistency_p: float | None
    kappa: float | None  # episode-by-episode agreement on matching starts, when recorded
    types: dict[str, TypeTrust]

    def trusted_types(self) -> list[str]:
        return sorted(t for t, v in self.types.items() if v.verdict == "pass")


def _ci(d: float, var: float, z: float) -> tuple[float, float]:
    h = z * math.sqrt(var)
    return round(d - h, 4), round(d + h, 4)


def _inside(ci: tuple[float, float], m: float) -> bool:
    return -m <= ci[0] and ci[1] <= m


def _outside(ci: tuple[float, float], m: float) -> bool:
    return ci[0] > m or ci[1] < -m


def _consistency(gaps: list[PolicyGap], diffs: dict[str, tuple[float, float]], cfg: GateConfig) -> tuple[float | None, str]:
    if len(gaps) < cfg.min_policies:
        return None, "insufficient"
    q, types = 0.0, {g.model_type for g in gaps}
    for mt in types:
        members = [diffs[g.model] for g in gaps if g.model_type == mt]
        center = sum(d / v for d, v in members) / sum(1 / v for _, v in members)
        q += sum((d - center) ** 2 / v for d, v in members)
    p = chi2_sf(q, len(gaps) - len(types))
    return round(p, 4), "ok" if p >= cfg.alpha else "fail"


def gate_task(task: str, runs: list[Run], model_types: dict[str, str], cfg: GateConfig = GateConfig()) -> TaskTrust:
    by_model: dict[str, dict[str, Run]] = {}
    for r in runs:
        if r.task == task and r.submission is None and r.condition == "normal" and r.model != HUMAN:
            by_model.setdefault(r.model, {})[r.source] = r
    pairs = [(m, s["real"], s["twin"]) for m, s in sorted(by_model.items()) if {"real", "twin"} <= s.keys()]

    gaps, diffs = [], {}
    for model, real, twin in pairs:
        if model not in model_types:
            raise SpecError(f"reference policy {model} has no model type")
        d, var = ac_diff(twin.successes, twin.episodes, real.successes, real.episodes)
        diffs[model] = (d, var)
        ci95, ci90 = _ci(d, var, Z95), _ci(d, var, Z90)
        verdict = "off" if _outside(ci95, cfg.margin) else "ok" if _inside(ci90, cfg.margin) else "unclear"
        gap = round(twin.successes / twin.episodes - real.successes / real.episodes, 4)
        gaps.append(PolicyGap(model, model_types[model], (real.successes, real.episodes),
                              (twin.successes, twin.episodes), gap, ci95, verdict))

    p, consistency = _consistency(gaps, diffs, cfg)
    tau = round(kendall_tau([g.real[0] / g.real[1] for g in gaps], [g.twin[0] / g.twin[1] for g in gaps]), 4) \
        if len(gaps) > 1 else None
    matched = [(bool(r.outcomes[k]), bool(t.outcomes[k]))
               for _, r, t in pairs if r.outcomes and t.outcomes for k in r.outcomes.keys() & t.outcomes.keys()]

    types = {}
    for mt in MODEL_TYPES:
        members = [g for g in gaps if g.model_type == mt]
        if not members:
            types[mt] = TypeTrust(mt, "untested")
            continue
        k = len(members)
        d = sum(diffs[g.model][0] for g in members) / k
        var = sum(diffs[g.model][1] for g in members) / k**2
        ci90, ci95 = _ci(d, var, Z90), _ci(d, var, Z95)
        if consistency == "fail" or any(g.verdict == "off" for g in members) or _outside(ci95, cfg.margin):
            verdict = "fail"
        elif consistency == "ok" and _inside(ci90, cfg.margin):
            verdict = "pass"
        else:
            verdict = "insufficient"
        types[mt] = TypeTrust(mt, verdict, k, round(d, 4), ci90)

    return TaskTrust(task, gaps, tau, consistency, p, cohen_kappa(matched) if matched else None, types)


def gate(runs: list[Run], model_types: dict[str, str], cfg: GateConfig = GateConfig()) -> dict[str, TaskTrust]:
    """Gate every task that has reference runs."""
    tasks = sorted({r.task for r in runs if r.submission is None and r.model != HUMAN})
    return {t: gate_task(t, runs, model_types, cfg) for t in tasks}
