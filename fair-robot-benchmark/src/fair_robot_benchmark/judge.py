"""Is an AI judge good enough to score real robot video? Checked against people's labels.

A judge that gives no answer is counted wrong. It may score real video only if the lower bound of its
accuracy, of the failures it catches and of the successes it keeps all reach the bar.
"""

from __future__ import annotations

from dataclasses import dataclass

from .stats import wilson


@dataclass
class Rate:
    hits: int
    total: int
    ci95: tuple[float, float]


@dataclass
class JudgeReport:
    accuracy: Rate
    failures_caught: Rate
    successes_kept: Rate
    abstained: int
    usable: bool


def _rate(hits: int, total: int) -> Rate:
    return Rate(hits, total, wilson(hits, total) if total else (0.0, 1.0))


def check_judge(labels: list[dict], min_lower: float = 0.8) -> JudgeReport:
    """labels: [{"label": bool from people, "verdict": bool from the judge, or None for no answer}]"""
    rows = [(bool(x["label"]), x.get("verdict")) for x in labels]
    failures = [v for label, v in rows if not label]
    successes = [v for label, v in rows if label]
    accuracy = _rate(sum(v is not None and v == label for label, v in rows), len(rows))
    caught = _rate(sum(v is False for v in failures), len(failures))
    kept = _rate(sum(v is True for v in successes), len(successes))
    usable = all(r.total and r.ci95[0] >= min_lower for r in (accuracy, caught, kept))
    return JudgeReport(accuracy, caught, kept, sum(v is None for _, v in rows), usable)
