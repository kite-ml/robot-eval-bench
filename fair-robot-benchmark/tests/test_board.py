import pytest

from fair_robot_benchmark.board import RealCheck, build_board
from fair_robot_benchmark.spec import Run, load_models, load_submissions, load_version

VERSION = load_version({
    "id": "2027",
    "picking_rule": "One task per partner cell, drawn from the cell's recorded work.",
    "tasks": [
        {"id": "a", "robot": "two-arm cell", "instruction": "Put the cup in the tray.", "scorer": "task_stage@1.2.0", "public": False},
        {"id": "b", "robot": "single arm", "instruction": "Put the brick in the box.", "scorer": "task_stage@1.2.0", "public": False},
    ],
})
MODELS = load_models([
    {"id": "m1", "maker": "Lab A", "model_type": "real", "adapter": "lab-a", "hardware_profile": "thor"},
    {"id": "m2", "maker": "Lab B", "model_type": "sim", "adapter": "lab-b", "hardware_profile": "thor"},
    {"id": "m3", "maker": "Operator", "model_type": "real", "adapter": "op", "hardware_profile": "thor", "affiliated": True},
    {"id": "m4", "maker": "Lab C", "model_type": "real", "adapter": "lab-c", "hardware_profile": "orin"},
])
TRUSTED = {"a": ["real", "sim"], "b": ["real"]}  # b's twin isn't trusted for sim-trained models


def subs(*pairs):
    return load_submissions([{"id": s, "model": m, "version": "2027", "track": "as_shipped"} for s, m in pairs],
                            VERSION, MODELS)


def results(sub, model, k, **kw):
    """A submission's results: twin on a; on b, twin for real-trained models and 30 real trials for the rest."""
    real_b = MODELS[model].model_type != "real"
    b = Run("b", model, "real", round(k * 30 / 1000), 30, submission=sub) if real_b \
        else Run("b", model, "twin", k, 1000, submission=sub, **kw)
    return [Run("a", model, "twin", k, 1000, submission=sub, **kw), b]


def board(submissions, runs, checks=()):
    return build_board(VERSION, MODELS, submissions, runs, TRUSTED, list(checks))


def test_untrusted_tasks_are_scored_on_the_real_robot_for_that_type():
    b = board(subs(("s1", "m1"), ("s2", "m2")), results("s1", "m1", 900) + results("s2", "m2", 600))
    entries = {e.model: e for e in b.entries}
    assert entries["m1"].real_tasks == [] and entries["m2"].real_tasks == ["b"]
    assert entries["m2"].score == pytest.approx(0.6)
    assert entries["m2"].ci95[1] - entries["m2"].ci95[0] > entries["m1"].ci95[1] - entries["m1"].ci95[0]


def test_overlapping_models_share_a_tier():
    checks = [RealCheck("m1", "m2", 12, 8), RealCheck("m2", "m1", 8, 12)]
    runs = results("s1", "m1", 900) + results("s2", "m2", 885) + results("s4", "m4", 500)
    b = board(subs(("s1", "m1"), ("s2", "m2"), ("s4", "m4")), runs, checks)
    assert {e.model: e.tier for e in b.entries} == {"m1": 1, "m2": 1, "m4": 2}


def test_tier_one_needs_a_real_check():
    b = board(subs(("s1", "m1"), ("s4", "m4")), results("s1", "m1", 900) + results("s4", "m4", 500))
    top = next(e for e in b.entries if e.model == "m1")
    assert top.tier is None and top.status == "awaiting_real_check"


def test_a_model_that_loses_on_the_real_robot_stays_out_of_tier_one():
    b = board(subs(("s1", "m1"), ("s2", "m2")), results("s1", "m1", 900) + results("s2", "m2", 890),
              [RealCheck("m1", "m2", 10, 10), RealCheck("m2", "m1", 2, 18)])
    assert {e.model: e.status for e in b.entries} == {"m1": "ranked", "m2": "failed_real_check"}


def test_the_operators_models_are_listed_apart():
    b = board(subs(("s1", "m1"), ("s3", "m3")), results("s1", "m1", 700) + results("s3", "m3", 950),
              [RealCheck("m1", "m3", 5, 5)])
    apart = next(e for e in b.entries if e.model == "m3")
    assert apart.status == "listed_apart" and apart.tier is None
    assert next(e for e in b.entries if e.model == "m1").tier == 1


def test_every_try_is_published_with_its_number():
    b = board(subs(("s1", "m1"), ("s1b", "m1")), results("s1", "m1", 700) + results("s1b", "m1", 720),
              [RealCheck("m1", "m4", 5, 5)])
    assert sorted(e.try_number for e in b.entries) == [1, 2]


def test_robustness_and_throughput_against_human_teleop():
    runs = results("s1", "m1", 800, seconds=8000.0) + [
        Run("a", "m1", "twin", 600, 1000, submission="s1", condition="low_light"),
        Run("b", "m1", "twin", 700, 1000, submission="s1", condition="low_light"),
        Run("a", "human", "real", 30, 30, seconds=600.0), Run("b", "human", "real", 30, 30, seconds=600.0)]
    e = board(subs(("s1", "m1")), runs).entries[0]
    assert e.drops == {"low_light": pytest.approx(0.15)}
    assert e.vs_human == pytest.approx((800 / 8000) / (30 / 600))


def test_a_submission_missing_a_result_is_refused():
    with pytest.raises(ValueError, match="no twin result for task a"):
        board(subs(("s1", "m1")), [])
    with pytest.raises(ValueError, match="no real result for task b"):
        board(subs(("s2", "m2")), [Run("a", "m2", "twin", 500, 1000, submission="s2")])
