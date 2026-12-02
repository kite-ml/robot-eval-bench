import pytest

from fair_robot_benchmark.draws import seed_base
from fair_robot_benchmark.runner import Job, job_body, run_jobs

REQUEST = {"spec_yaml": "name: cup\n", "spec_path": "specs/cup.yaml", "files": {}, "overrides": ["control.max_steps=400"]}


class FakeEvaluations:
    """Answers like /v1/evaluations: queued at first, then the scripted final state."""

    def __init__(self, finals):
        self.finals, self.created, self.polls = finals, [], {}

    def create(self, body, key):
        self.created.append((body, key))
        return {"id": f"eval_{len(self.created)}", "status": "queued"}

    def get(self, eval_id):
        self.polls[eval_id] = self.polls.get(eval_id, 0) + 1
        return {"id": eval_id, "status": "processing"} if self.polls[eval_id] == 1 else self.finals[eval_id]


def test_the_request_gets_the_benchmark_seed_and_episodes():
    body, key = job_body(Job("cup", "act", "practice", 1000, REQUEST), "2027")
    assert body["overrides"] == ["control.max_steps=400", "episodes.count=1000",
                                 f"episodes.seed_base={seed_base('2027', 'cup', 'practice')}"]
    assert body["spec_yaml"] == REQUEST["spec_yaml"]
    assert key == job_body(Job("cup", "act", "practice", 1000, REQUEST), "2027")[1]
    assert key != job_body(Job("cup", "act2", "practice", 1000, REQUEST), "2027")[1]


def test_test_jobs_need_the_secret():
    with pytest.raises(ValueError, match="secret"):
        job_body(Job("cup", "act", "test", 1000, REQUEST), "2027")


def test_results_become_runs_and_failures_are_reported():
    client = FakeEvaluations({
        "eval_1": {"status": "succeeded", "result": {"metrics": [{"id": "task_success", "value": 0.9, "n": 1000}]}},
        "eval_2": {"status": "failed", "error": {"message": "twin_not_ready"}},
    })
    jobs = [Job("cup", "act", "practice", 1000, REQUEST), Job("cup", "smolvla", "practice", 1000, REQUEST, submission="s1")]
    sleeps = []
    runs, errors = run_jobs(client, jobs, "2027", sleep=sleeps.append)
    assert [(r.model, r.source, r.successes, r.episodes, r.submission) for r in runs] == [("act", "twin", 900, 1000, None)]
    assert errors == ["smolvla on cup (eval_2): failed, twin_not_ready"]
    assert sleeps == [30]
