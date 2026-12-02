"""The benchmark's data model: versions and their tasks, models, submissions and run results.

Everything is plain JSON, so anyone can read, diff and audit it. The loaders enforce the published rules
that can be checked from the files alone.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass, field

MODEL_TYPES = ("real", "sim", "mixed")  # what a model was trained on; the gate measures trust per type
TRACKS = ("as_shipped", "fine_tuned")
SOURCES = ("real", "twin")
HUMAN = "human"  # model id of the human-teleop baseline runs, used for throughput


class SpecError(ValueError):
    """A benchmark file breaks one of the published rules."""


@dataclass(frozen=True)
class Task:
    id: str
    robot: str
    instruction: str
    scorer: str  # scorer id@version, published with the task
    anchor: bool = False  # kept unchanged in every later version, so scores link across versions
    public: bool = True
    data_rights: str | None = None  # signed agreement with the cell's owner; required for public tasks


@dataclass(frozen=True)
class Version:
    id: str
    picking_rule: str  # how tasks were chosen, published with the version
    tasks: tuple[Task, ...]
    max_tries: int = 3  # test-set submissions per model and track; every one is published
    gate: dict = field(default_factory=dict)  # overrides for GateConfig, published with the version


@dataclass(frozen=True)
class Model:
    id: str
    maker: str
    model_type: str
    adapter: str  # the robot adapter, supplied by the maker where one exists
    hardware_profile: str  # declared hardware whose delay is simulated
    affiliated: bool = False  # made or fine-tuned by the board's operator: listed apart from the ranking


@dataclass(frozen=True)
class Submission:
    id: str
    model: str
    version: str
    track: str
    status: str = "completed"


@dataclass(frozen=True)
class Run:
    """Successes out of episodes for one model on one task, in the twin or on the real robot.
    Reference runs for the gate have no submission; board runs name theirs."""

    task: str
    model: str
    source: str
    successes: int
    episodes: int
    submission: str | None = None
    outcomes: dict | None = None  # start id -> success, to compare twin and robot episode by episode
    condition: str = "normal"  # the gate and the headline score use "normal"; others show robustness
    seconds: float | None = None  # total time of all episodes, for throughput against human teleop


def _build(cls, raw: dict, where: str):
    try:
        return cls(**raw)
    except TypeError as e:
        raise SpecError(f"{where}: {e}") from None


def load_version(raw: dict) -> Version:
    tasks = tuple(_build(Task, t, f"task {t.get('id', '?')}") for t in raw.get("tasks", []))
    version = _build(Version, {**raw, "tasks": tasks}, f"version {raw.get('id', '?')}")
    ids = [t.id for t in tasks]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise SpecError(f"duplicate task ids: {dupes}")
    if not version.picking_rule.strip():
        raise SpecError("a version must publish the rule its tasks were picked by")
    for t in tasks:
        if t.public and not t.data_rights:
            raise SpecError(f"task {t.id} is public but names no data-rights agreement")
    return version


def load_models(raw: list[dict]) -> dict[str, Model]:
    models: dict[str, Model] = {}
    for m in raw:
        model = _build(Model, m, f"model {m.get('id', '?')}")
        if model.model_type not in MODEL_TYPES:
            raise SpecError(f"model {model.id}: model_type must be one of {MODEL_TYPES}")
        if model.id in models:
            raise SpecError(f"duplicate model id {model.id}")
        models[model.id] = model
    return models


def load_submissions(raw: list[dict], version: Version, models: dict[str, Model]) -> list[Submission]:
    subs = [_build(Submission, s, f"submission {s.get('id', '?')}") for s in raw]
    tries: Counter = Counter()
    for s in subs:
        if s.model not in models:
            raise SpecError(f"submission {s.id} names unknown model {s.model}")
        if s.track not in TRACKS:
            raise SpecError(f"submission {s.id}: track must be one of {TRACKS}")
        if s.version == version.id:
            tries[(s.model, s.track)] += 1
    over = sorted(f"{m} ({t})" for (m, t), n in tries.items() if n > version.max_tries)
    if over:
        raise SpecError(f"more than {version.max_tries} test-set tries: {over}")
    return subs


def load_runs(raw: list[dict]) -> list[Run]:
    runs = []
    for r in raw:
        run = _build(Run, r, f"run {r.get('model', '?')} on {r.get('task', '?')}")
        if run.source not in SOURCES:
            raise SpecError(f"run {run.model} on {run.task}: source must be one of {SOURCES}")
        if run.episodes <= 0 or not 0 <= run.successes <= run.episodes:
            raise SpecError(f"run {run.model} on {run.task}: {run.successes} successes of {run.episodes}")
        runs.append(run)
    return runs


def check_anchors(previous: Version, current: Version) -> None:
    """Anchor tasks carry over unchanged, so a score in one version links to the next."""
    now = {t.id: t for t in current.tasks}
    for t in previous.tasks:
        if t.anchor and now.get(t.id) != t:
            raise SpecError(f"anchor task {t.id} is missing or changed in version {current.id}")


def version_hash(raw: dict) -> str:
    """Fingerprint of a frozen version file. Any edit changes it; key order doesn't."""
    return hashlib.sha256(json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
