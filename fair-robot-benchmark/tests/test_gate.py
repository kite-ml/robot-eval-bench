import pytest

from fair_robot_benchmark.gate import GateConfig, gate, gate_task
from fair_robot_benchmark.spec import Run, SpecError


def pair(task, model, real, twin):
    return [Run(task, model, "real", *real), Run(task, model, "twin", *twin)]


def ladder(shift=0.0, swing=0.0, real_trials=30):
    """Nine reference policies at 10% to 90%, three of each model type; 1,000 twin episodes each.
    `shift` moves every twin rate; `swing` moves them up and down in turn, which scrambles them."""
    types = ["real", "sim", "mixed"] * 3
    runs, model_types = [], {}
    for i in range(9):
        rate, model = (i + 1) / 10, f"p{i}"
        model_types[model] = types[i]
        twin = min(1.0, max(0.0, rate + shift + (swing if i % 2 == 0 else -swing)))
        runs += pair("cell", model, (round(rate * real_trials), real_trials), (round(twin * 1000), 1000))
    return runs, model_types


def test_the_gate_catches_an_overrated_render_trained_policy():
    """The twin scores two policies the same; on the real robot one works and the other rarely does."""
    runs = pair("cup", "act-real", (27, 30), (18, 20)) + pair("cup", "act-renders", (6, 30), (18, 20))
    t = gate_task("cup", runs, {"act-real": "real", "act-renders": "sim"})
    assert t.types["sim"].verdict == "fail"
    assert t.types["real"].verdict == "insufficient"  # two reference policies can't prove agreement
    assert t.types["mixed"].verdict == "untested"
    assert t.consistency == "insufficient" and t.trusted_types() == []


def test_a_good_twin_passes_every_type():
    runs, model_types = ladder(shift=0.01)
    t = gate_task("cell", runs, model_types)
    assert t.consistency == "ok" and t.tau == 1.0
    assert t.trusted_types() == ["mixed", "real", "sim"]


def test_a_twin_that_scrambles_policies_fails_even_if_the_average_gap_is_small():
    runs, model_types = ladder(swing=0.3)
    t = gate_task("cell", runs, model_types)
    assert t.consistency == "fail"
    assert {v.verdict for v in t.types.values()} == {"fail"}


def test_a_twin_that_overrates_one_type_fails_only_that_type():
    runs, model_types = ladder()
    runs = [Run(r.task, r.model, r.source, min(r.episodes, r.successes + 300), r.episodes)
            if r.source == "twin" and model_types[r.model] == "sim" else r for r in runs]
    t = gate_task("cell", runs, model_types)
    assert t.consistency == "ok"  # a shift for one type is calibration's job, not consistency's
    assert t.types["sim"].verdict == "fail" and t.types["sim"].gap > 0.15
    assert t.trusted_types() == ["mixed", "real"]


def test_few_real_trials_leave_the_gate_open():
    runs, model_types = ladder(shift=0.01, real_trials=6)
    t = gate_task("cell", runs, model_types)
    assert {v.verdict for v in t.types.values()} == {"insufficient"}


def test_too_few_policies_cannot_pass():
    runs, model_types = ladder(shift=0.01)
    t = gate_task("cell", runs, model_types, GateConfig(min_policies=10))
    assert t.consistency == "insufficient" and t.trusted_types() == []


def test_episode_agreement_on_matching_starts():
    real = Run("c", "m", "real", 2, 3, outcomes={"0": True, "1": True, "2": False})
    twin = Run("c", "m", "twin", 2, 3, outcomes={"0": True, "1": True, "2": False})
    assert gate_task("c", [real, twin], {"m": "real"}).kappa == 1.0


def test_only_normal_reference_runs_count():
    runs, model_types = ladder(shift=0.01)
    runs += [Run("other", "p0", "twin", 5, 10, submission="s1"), Run("cell", "p0", "twin", 0, 1000, condition="low_light"),
             Run("cell", "human", "real", 28, 30, seconds=900.0)]
    trust = gate(runs, model_types)
    assert list(trust) == ["cell"] and trust["cell"].trusted_types() == ["mixed", "real", "sim"]


def test_a_reference_policy_needs_a_model_type():
    with pytest.raises(SpecError):
        gate_task("c", pair("c", "m", (1, 2), (1, 2)), {})
