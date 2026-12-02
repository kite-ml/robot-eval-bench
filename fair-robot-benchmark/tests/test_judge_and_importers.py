import pytest

from fair_robot_benchmark.importers import runs_from_kite_evaluation, runs_from_trials_csv
from fair_robot_benchmark.judge import check_judge
from fair_robot_benchmark.spec import SpecError


def labels(right_failures, right_successes, n=50, abstain=0):
    rows = [{"label": False, "verdict": i >= right_failures} for i in range(n)]
    rows += [{"label": True, "verdict": i < right_successes} for i in range(n)]
    for row in rows[:abstain]:
        row["verdict"] = None
    return rows


def test_a_strong_judge_is_usable():
    report = check_judge(labels(50, 50))
    assert report.usable and report.accuracy.hits == 100


def test_a_judge_that_misses_failures_is_not_usable():
    report = check_judge(labels(10, 50))  # calls most failures a success, like a judge tested only on easy negatives
    assert not report.usable and report.failures_caught.hits == 10


def test_no_answer_counts_as_wrong():
    report = check_judge(labels(50, 50, abstain=20))
    assert report.abstained == 20 and report.accuracy.hits == 80 and not report.usable


def test_kite_evaluation_results_import_one_condition():
    result = {"results": [
        {"policy": "act-baseline", "task": "Transfer the cube", "condition": "normal", "successes": 17, "episodes": 20},
        {"policy": "act-baseline", "task": "Transfer the cube", "condition": "low_light", "successes": 9, "episodes": 20},
    ]}
    runs = runs_from_kite_evaluation(result, task="block-transfer")
    assert [(r.task, r.model, r.source, r.successes, r.episodes) for r in runs] == [
        ("block-transfer", "act-baseline", "twin", 17, 20)]


def test_trial_sheets_group_by_policy_and_keep_starts(tmp_path):
    sheet = tmp_path / "trials.csv"
    sheet.write_text("task,model,start,success,failure_reason\n"
                     "cup,act-real,0,1,\ncup,act-real,1,yes,\ncup,act-real,2,0,dropped\ncup,act-sim,0,false,missed grasp\n")
    runs = {r.model: r for r in runs_from_trials_csv(str(sheet))}
    assert (runs["act-real"].successes, runs["act-real"].episodes) == (2, 3)
    assert runs["act-real"].outcomes == {"0": True, "1": True, "2": False}
    assert runs["act-sim"].source == "real" and runs["act-sim"].successes == 0


def test_trial_sheets_refuse_bad_values_and_repeated_starts(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("task,model,start,success\ncup,m,0,maybe\n")
    with pytest.raises(SpecError, match="line 2"):
        runs_from_trials_csv(str(bad))
    twice = tmp_path / "twice.csv"
    twice.write_text("task,model,start,success\ncup,m,0,1\ncup,m,0,0\n")
    with pytest.raises(SpecError, match="twice"):
        runs_from_trials_csv(str(twice))
