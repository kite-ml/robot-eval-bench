import pytest

from fair_robot_benchmark.board import RealCheck, build_board
from fair_robot_benchmark.gate import gate_task
from fair_robot_benchmark.spec import Run, load_models, load_submissions, load_version
from fair_robot_benchmark.steer import Budget, steer

from test_gate import ladder


def trust_of(**kw):
    runs, model_types = ladder(**kw)
    return {"cell": gate_task("cell", runs, model_types)}


def kinds(actions):
    return [(a.kind, a.target, a.funded) for a in actions]


def test_a_settled_gate_needs_nothing():
    assert steer(trust_of(shift=0.01)) == []


def test_an_overrating_twin_gets_a_fix_with_its_direction():
    trust = trust_of()
    runs, model_types = ladder()
    runs = [Run(r.task, r.model, r.source, min(r.episodes, r.successes + 300), r.episodes)
            if r.source == "twin" and model_types[r.model] == "sim" else r for r in runs]
    [action] = steer({"cell": gate_task("cell", runs, model_types)})
    assert (action.kind, action.target, action.funded) == ("fix_twin", "cell / sim", True)
    assert "overrates sim-trained policies by 0.2" in action.reason
    assert trust["cell"].trusted_types() == ["mixed", "real", "sim"]


def test_a_scrambling_twin_gets_one_task_level_fix():
    assert kinds(steer(trust_of(swing=0.3))) == [("fix_twin", "cell", True)]


def test_more_trials_are_worth_it_only_when_enough_models_will_use_the_twin():
    trust = trust_of(shift=0.01, real_trials=6)
    many = steer(trust, budget=Budget(600, 0, models_per_type=10))
    assert {a.kind for a in many} == {"add_real_trials"} and all(a.funded for a in many)
    assert all(a.per_policy * 3 == a.real_trials for a in many)
    few = steer(trust, budget=Budget(600, 0, models_per_type=1))
    assert not any(a.funded for a in few)


def test_the_budget_caps_what_is_funded():
    actions = steer(trust_of(shift=0.01, real_trials=6), budget=Budget(real_trials=20, episodes=0))
    assert sum(a.real_trials for a in actions if a.funded) <= 20 and not all(a.funded for a in actions)


def test_missing_reference_policies_are_named():
    runs, model_types = ladder(shift=0.01)
    runs = [r for r in runs if model_types[r.model] != "mixed"]
    [action] = steer({"cell": gate_task("cell", runs, model_types)})
    assert action.kind == "add_reference_policies" and "none trained on mixed data" in action.reason


VERSION = load_version({"id": "2027", "picking_rule": "Partner cells.", "tasks": [
    {"id": t, "robot": "single arm", "instruction": t, "scorer": "task_stage@1.2.0", "public": False} for t in ("a", "b")]})
MODELS = load_models([{"id": f"m{i}", "maker": f"Lab {i}", "model_type": "real", "adapter": "x", "hardware_profile": "thor"}
                      for i in range(4)])


def board_actions(scores, checks=(), focus=None):
    subs = load_submissions([{"id": f"s{i}", "model": f"m{i}", "version": "2027", "track": "as_shipped"}
                             for i in range(len(scores))], VERSION, MODELS)
    runs = [Run(t, f"m{i}", "twin", k[j], 1000, submission=f"s{i}") for i, k in enumerate(scores) for j, t in enumerate("ab")]
    board = build_board(VERSION, MODELS, subs, runs, {"a": ["real"], "b": ["real"]}, list(checks))
    return steer({}, board, runs, focus=focus)


def test_the_board_asks_for_real_checks_more_episodes_and_fresh_tasks():
    actions = board_actions([(950, 500), (940, 500), (930, 500), (500, 500)], [RealCheck("m0", "m1", 6, 4)])
    found = {(a.kind, a.target) for a in actions}
    assert ("real_check", "m1") in found  # in reach of tier 1, no check yet
    assert ("retire_task", "a") in found  # the top three pass it at least 90% of the time
    assert ("replace_task", "b") in found  # everyone scores 50%
    assert not any(a.kind == "add_episodes" for a in actions)  # m0 is alone in tier 1


def test_two_close_models_in_one_tier_get_an_episode_estimate():
    actions = board_actions([(700, 700), (690, 690)], [RealCheck("m0", "m1", 5, 5), RealCheck("m1", "m0", 5, 5)])
    [episodes] = [a for a in actions if a.kind == "add_episodes"]
    assert episodes.target == "m0 vs m1" and episodes.episodes > 0


def test_focus_can_switch_a_goal_off_and_rejects_unknown_goals():
    actions = board_actions([(950, 500), (940, 500), (930, 500)], focus={"freshness": 0})
    assert not any(a.kind in ("retire_task", "replace_task") for a in actions)
    with pytest.raises(ValueError, match="focus goals"):
        steer({}, focus={"speed": 1})
