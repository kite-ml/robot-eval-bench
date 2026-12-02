import pytest

from fair_robot_benchmark.draws import commitment, seed_base
from fair_robot_benchmark.spec import (
    SpecError, check_anchors, load_models, load_runs, load_submissions, load_version, version_hash,
)

TASK = {"id": "cup", "robot": "two-arm cell", "instruction": "Put the cup in the tray.", "scorer": "task_stage@1.2.0",
        "anchor": True, "public": True, "data_rights": "cell-owner-agreement-1"}
VERSION = {"id": "2027", "picking_rule": "One task per partner cell.", "tasks": [TASK]}
MODEL = {"id": "m1", "maker": "Lab A", "model_type": "real", "adapter": "a", "hardware_profile": "thor"}


def test_public_tasks_need_a_data_rights_agreement():
    with pytest.raises(SpecError, match="data-rights"):
        load_version({**VERSION, "tasks": [{**TASK, "data_rights": None}]})
    assert load_version({**VERSION, "tasks": [{**TASK, "public": False, "data_rights": None}]})


def test_versions_refuse_duplicates_typos_and_a_missing_picking_rule():
    with pytest.raises(SpecError, match="duplicate"):
        load_version({**VERSION, "tasks": [TASK, TASK]})
    with pytest.raises(SpecError, match="unexpected keyword"):
        load_version({**VERSION, "tasks": [{**TASK, "scorrer": "x"}]})
    with pytest.raises(SpecError, match="picked"):
        load_version({**VERSION, "picking_rule": " "})


def test_models_need_a_known_type():
    with pytest.raises(SpecError, match="model_type"):
        load_models([{**MODEL, "model_type": "video"}])


def test_the_try_cap():
    version, models = load_version(VERSION), load_models([MODEL])
    raw = [{"id": f"s{i}", "model": "m1", "version": "2027", "track": "as_shipped"} for i in range(4)]
    assert len(load_submissions(raw[:3], version, models)) == 3
    with pytest.raises(SpecError, match="3 test-set tries"):
        load_submissions(raw, version, models)


def test_anchor_tasks_must_carry_over_unchanged():
    old = load_version(VERSION)
    check_anchors(old, load_version({**VERSION, "id": "2028"}))
    with pytest.raises(SpecError, match="anchor"):
        check_anchors(old, load_version({**VERSION, "id": "2028", "tasks": [{**TASK, "scorer": "task_stage@2.0.0"}]}))


def test_version_hash_ignores_key_order_and_catches_edits():
    assert version_hash(VERSION) == version_hash(dict(reversed(list(VERSION.items()))))
    assert version_hash(VERSION) != version_hash({**VERSION, "picking_rule": "Changed."})


def test_runs_must_be_possible():
    with pytest.raises(SpecError, match="11 successes of 10"):
        load_runs([{"task": "cup", "model": "m1", "source": "twin", "successes": 11, "episodes": 10}])


def test_practice_seeds_are_public_and_test_seeds_need_the_secret():
    assert seed_base("2027", "cup", "practice") == seed_base("2027", "cup", "practice")
    with pytest.raises(ValueError, match="secret"):
        seed_base("2027", "cup", "test")
    assert seed_base("2027", "cup", "test", b"one") != seed_base("2027", "cup", "test", b"two")
    assert seed_base("2027", "cup", "test", b"one") != seed_base("2027", "cup", "practice")


def test_a_revealed_secret_matches_its_commitment():
    published = commitment("2027", "cup", b"version secret")
    assert commitment("2027", "cup", b"version secret") == published
    assert commitment("2027", "cup", b"another secret") != published
