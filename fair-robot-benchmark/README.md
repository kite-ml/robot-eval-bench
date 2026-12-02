# Fair Robot Benchmark

Tools for a public robot-policy benchmark that scores models in twins of real work cells, and only after
checking each twin against the real robot. Every score has an interval, models that can't be told apart share
a tier, and a steering tool says what to measure next. No dependencies; Python 3.10+.

The judge benchmark at the root of this repository tests the referee: can an AI model tell whether a robot did
the task? This benchmark tests the players. The two meet on real-robot video, where there is no simulator state
to read success from and a tested judge has to decide.

- [Phase 1 plan](docs/phase-1-plan.md): prove the trust gate on three cells.
- [How the design compares with other benchmarks, in simulation](docs/comparison.md).

## Where things stand

Built and tested (64 tests, Python 3.10 to 3.13):

- The trust gate, per task and per model type.
- The board: every model scored on every task, tiers, the real-robot check before tier 1, the try cap, drop by
  condition and throughput against human teleop.
- Steering, the judge check, secret test seeds, a simulator that compares benchmark designs, a runner for Kite's
  `/v1/evaluations`, importers and the `frb` command.

Not done yet:

- No real data has gone through it. Phase 1 is the first real run: reference policies on real robots and in
  twins, then `frb gate`.
- The runner has only been tested against a stand-in for the API. Its first live job needs an API key with the
  evaluations scope.
- Makers can't submit through a model gateway yet, and there's no public board page.

Next steps, in order:

1. Agree real-trial sites and written data rights for the phase 1 cells.
2. Train the reference policies: 8 to 10 per cell across real, mixed and sim training data.
3. Run the twin side with `frb run` and the real side into `trials.csv`.
4. Run `frb gate`, follow `frb steer`, and publish the verdicts with their numbers, good or bad.
5. Test the judges from the root benchmark on the labelled real failures with `frb judge`.

## How to test it

Run everything from this folder. Each step needs only [uv](https://docs.astral.sh/uv/); nothing calls Kite's
services until step 4.

1. The tests, about a second:
   ```bash
   uv run --with pytest pytest -q
   ```
2. The whole flow on a simulated world whose true ranking is known. `frb demo` writes every file the
   benchmark needs, plus `truth.json`:
   ```bash
   uv run frb demo --out /tmp/frb-demo
   uv run frb gate --version /tmp/frb-demo/version.json --models /tmp/frb-demo/models.json --runs /tmp/frb-demo/runs.json --json > /tmp/frb-demo/trust.json
   uv run frb board --version /tmp/frb-demo/version.json --models /tmp/frb-demo/models.json --runs /tmp/frb-demo/runs.json --submissions /tmp/frb-demo/submissions.json --trust /tmp/frb-demo/trust.json
   uv run frb steer --version /tmp/frb-demo/version.json --models /tmp/frb-demo/models.json --runs /tmp/frb-demo/runs.json --submissions /tmp/frb-demo/submissions.json
   cat /tmp/frb-demo/truth.json
   ```
   Compare the board's order with `truth.json`. `--scenario` picks the world ("accurate twins",
   "render-trained models overrated", "some twins scramble models", "both problems") and `--seed` draws another.
3. This design against the others, under the built-in assumptions or your own:
   ```bash
   uv run frb compare --seeds 30
   uv run frb compare --seeds 30 --sim-bias 0.5 --bad-twins 0.1
   ```
4. For real: twin runs need a Kite API key with the evaluations scope (`frb run`), and real runs need a trial
   sheet from the robot (`--trials trials.csv`). That is phase 1.

## What it does

| Module | Job |
|---|---|
| `gate` | The trust gate. For each task and model type (`real`, `sim`, `mixed`): are the reference policies' gaps (twin minus real) consistent with trial noise, and is the type's pooled gap within the margin? Verdicts: pass, fail, insufficient, untested. |
| `board` | Scores every submission on every task: from the twin where the gate trusts it for the model's type, otherwise from real trials. 95% intervals; models whose intervals overlap the leader's share a tier; tier 1 needs a blind real-robot check; the operator's own models are listed apart. Shows the drop under each condition and throughput against human teleop. |
| `steer` | What to do next, ranked by benefit for cost in real trials: fix a twin, add reference policies, add real trials (how many), run a real check, add twin episodes to split a tier, retire or replace a task. `focus` weights trust, ranking and freshness. |
| `simulate` | Compares benchmark designs (simulation suites, real-to-sim, real trials per task, blind pairs, this gate) on simulated worlds with known truth; also writes the `frb demo` files. |
| `runner` | Sends prepared jobs to Kite's `/v1/evaluations` with the benchmark's seeds and reads back the results. |
| `judge` | Checks an AI judge against people's labels before it may score real video. |
| `draws` | Public practice seeds; secret test seeds with published commitments. |
| `spec` | Loads versions, models, submissions and runs, and enforces the rules the files can show: data rights for public tasks, a published task-picking rule, the try cap, unchanged anchor tasks. |
| `importers` | Reads Kite evaluation results and real-robot trial sheets. |

## Commands

```bash
uv run frb gate --version version.json --models models.json --runs runs.json --trials trials.csv --json > trust.json
uv run frb board --version version.json --models models.json --submissions submissions.json \
    --runs runs.json --trust trust.json --checks checks.json
uv run frb steer --version version.json --models models.json --runs runs.json --submissions submissions.json \
    --real-trials 600 --models-per-type 10 --focus trust=1,ranking=1,freshness=0.5
uv run frb compare --seeds 30 [--sim-bias 0.5 --bad-twins 0.1 --models 30 --tasks 20]
uv run frb demo --out /tmp/frb-demo [--scenario "both problems" --seed 3]
KITE_API_KEY=... uv run frb run --version 2027 --jobs jobs.json --out runs.json
uv run frb judge labels.json
uv run frb seed --version 2027 --task bin-picking --split practice
FRB_SECRET=... uv run frb seed --version 2027 --task bin-picking --split test
```

## Files

All JSON, so anyone can read and diff them.

- `version.json`: `id`, `picking_rule`, `tasks` (`id`, `robot`, `instruction`, `scorer`, `anchor`, `public`,
  `data_rights`), optional `max_tries` (default 3) and `gate` (overrides for `margin`, `min_policies`, `alpha`).
- `models.json`: a list of `id`, `maker`, `model_type`, `adapter`, `hardware_profile`, optional `affiliated`.
- `submissions.json`: a list of `id`, `model`, `version`, `track` (`as_shipped` or `fine_tuned`), `status`.
- `runs.json`: a list of `task`, `model`, `source` (`real` or `twin`), `successes`, `episodes`, and optionally
  `submission` (board runs; reference runs for the gate have none), `outcomes` (start id to success),
  `condition` (default `normal`) and `seconds` (total episode time). Runs by model `human` are the human-teleop
  baseline for throughput.
- `trials.csv`: one row per real trial: `task`, `model`, `start`, `success`, optional `submission`.
- `checks.json`: blind real-robot checks: `model`, `opponent`, `wins`, `losses`.
- `jobs.json`: for `frb run`: `task`, `model`, `split`, `episodes`, `request` (the `/v1/evaluations` body:
  `spec_yaml`, `spec_path`, `files`, `overrides`), optional `submission`.
- `labels.json`: for the judge: `label` from people and `verdict` from the judge (`null` for no answer).

## Design decisions so far

- Trust is measured per task and per model type, because a twin can be fair to models trained on real images
  and still overrate models trained on its own renders. Policies of one type are pooled, since a single policy
  with 30 real trials can never show agreement within ±0.15.
- Every model is scored on every task: from the twin where the gate trusts it for that model's type, otherwise
  from real trials. An earlier rule kept only tasks trusted for every type; in simulation one untrusted type
  emptied the board and ranked worse.
- The gate's ranking check is a consistency test (do the gaps differ more than trial noise explains?), not a
  Kendall tau bar. With 30 real trials, tau failed about one accurate twin in six.
- Steering weighs real trials against what they save: a gate left unsettled costs real trials for every later
  model of that type. It adds trials in batches of 15 and calls a twin unfixable only after 60 per policy.
- Test seeds come from a secret, one per version, the same for every model so results pair episode by episode.
  A commitment is published when the version freezes and the secret when it retires.
- Every test-set submission is published, with a cap of 3 tries per model and track. Tier 1 needs a blind
  real-robot check. Models made or fine-tuned by the board's operator are listed apart.

## Limits

- Score intervals cover trial noise, not the choice of tasks.
- The simulator compares designs under stated assumptions; it isn't evidence about real robots.
- The runner has been tested against a stand-in for the API, not the live service.
