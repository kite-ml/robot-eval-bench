"""Read results from Kite evaluations and from real-robot trial sheets."""

from __future__ import annotations

import csv
from collections import defaultdict

from .spec import Run, SpecError

_TRUE, _FALSE = {"1", "true", "yes"}, {"0", "false", "no"}


def runs_from_kite_evaluation(result: dict, task: str | None = None, condition: str = "normal",
                              submission: str | None = None) -> list[Run]:
    """Twin runs from a Kite /v1/evaluations result: one per `results` row under `condition`.
    `task` replaces the row's task sentence with the benchmark's task id."""
    return [Run(task or row["task"], row["policy"], "twin", row["successes"], row["episodes"], submission)
            for row in result["results"] if row.get("condition", "normal") == condition]


def runs_from_trials_csv(path: str) -> list[Run]:
    """Real-robot runs from a trial sheet, one row per trial.
    Columns: task, model, start, success (1/0, true/false or yes/no); optional: submission, failure_reason."""
    groups: dict[tuple, dict] = defaultdict(dict)
    with open(path, newline="") as f:
        for line, row in enumerate(csv.DictReader(f), start=2):
            value = row["success"].strip().lower()
            if value not in _TRUE | _FALSE:
                raise SpecError(f"{path} line {line}: success must be 1/0, true/false or yes/no, not {value!r}")
            key = (row["task"], row["model"], row.get("submission") or None)
            if row["start"] in groups[key]:
                raise SpecError(f"{path} line {line}: start {row['start']} recorded twice for {row['model']}")
            groups[key][row["start"]] = value in _TRUE
    return [Run(task, model, "real", sum(o.values()), len(o), sub, o) for (task, model, sub), o in groups.items()]
