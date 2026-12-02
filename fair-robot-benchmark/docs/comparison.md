# Fair Robot Benchmark: how the design compares, in simulation

`frb compare` ([`simulate.py`](../src/fair_robot_benchmark/simulate.py)) draws worlds
where every model has a true real-robot success rate on every task, builds a twin of each task that can be wrong
in set ways, runs each benchmark design the way it measures, and checks each design's ranking against the true
one. Each scenario has 30 worlds of 12 models, 12 tasks and 9 reference policies.

This is not evidence about real robots. It tests designs against assumptions written down as parameters, and
the results hold only as far as those do. The real evidence comes from phase 1
([plan](phase-1-plan.md)).

## The world

- Each model has a skill and each task a difficulty, both normal with sd 1 on the logit scale, plus model-by-task
  noise with sd 0.5. True success is the logistic of skill minus difficulty plus noise.
- Every twin adds logit noise with sd 0.2.
- Render bias: the twin adds 1.0 logit to models trained on renders, 0.5 to mixed ones and nothing to models
  trained on real data. That is the pattern seen when policies trained on a twin's renders are scored in the
  same twin.
- Scrambling twins: on 30% of tasks the twin adds logit noise with sd 1.0 to each model.
- The truth is each model's mean real success over all 12 tasks.

## The designs, reduced to how they measure

| Design | How it measures | Real trials |
|---|---|---|
| Simulation suite (LIBERO-style) | Twin only, 50 episodes a task | none |
| Real-to-sim, checked once (PolaRiS / X2Real-style) | Twin, 1,000 episodes a task, after a one-off check on 3 tasks | 810, once |
| Real robots, 10 trials a task (RoboDojo / RoboChallenge-style) | Real trials only | 120 per model |
| Real robots, blind pairs (RoboArena-style) | 50 random pairings per model on random tasks, ranked by win rate | about 100 per model |
| Trust gate | 9 reference policies × 30 real trials on every task; each model scored from the twin where the gate trusts it for the model's type, else from 10 real trials | 3,240 once, then per model |
| Trust gate + steering | Starts at 15 trials per reference; steering adds trials where they pay off, expecting 10 models per type, within the same budget | less than the plain gate |

## Results

Rank match is Kendall's tau between the design's ranking and the truth (± its sd over the 30 worlds). Clear pairs
are models at least 5 points apart. "Moved up" is how many places a design lifts render-trained models; positive
means it overrates them. Real trials are for 12 models.

### Accurate twins

| Design | Rank match | Best model found | Clear pairs out of order | Render-trained moved up | Real trials | Per extra model | From the twin |
|---|---|---|---|---|---|---|---|
| Simulation suite | 0.94 ± 0.04 | 93% | 0.1% | +0.1 | 0 | 0 | 100% |
| Real-to-sim, checked once | 0.97 ± 0.03 | 93% | 0.0% | +0.1 | 810 | 0 | 100% |
| Real robots, 10 trials a task | 0.87 ± 0.07 | 83% | 2.1% | 0.0 | 1,440 | 120 | 0% |
| Real robots, blind pairs | 0.70 ± 0.13 | 60% | 10.2% | 0.0 | 600 | 100 | 0% |
| Trust gate | 0.94 ± 0.05 | 87% | 0.2% | 0.0 | 3,505 | 22 | 82% |
| Trust gate + steering | 0.93 ± 0.07 | 97% | 0.4% | +0.1 | 2,446 | 28 | 77% |

### Render-trained models overrated

| Design | Rank match | Best model found | Clear pairs out of order | Render-trained moved up | Real trials | Per extra model | From the twin |
|---|---|---|---|---|---|---|---|
| Simulation suite | 0.73 ± 0.10 | 67% | 9.5% | +1.5 | 0 | 0 | 100% |
| Real-to-sim, checked once | 0.74 ± 0.09 | 73% | 9.3% | +1.4 | 810 | 0 | 100% |
| Real robots, 10 trials a task | 0.87 ± 0.05 | 60% | 1.7% | -0.2 | 1,440 | 120 | 0% |
| Real robots, blind pairs | 0.68 ± 0.09 | 43% | 10.4% | -0.2 | 600 | 100 | 0% |
| Trust gate | 0.88 ± 0.05 | 80% | 1.6% | -0.1 | 4,081 | 70 | 42% |
| Trust gate + steering | 0.88 ± 0.06 | 80% | 1.6% | 0.0 | 3,611 | 67 | 44% |

### Some twins scramble models

| Design | Rank match | Best model found | Clear pairs out of order | Render-trained moved up | Real trials | Per extra model | From the twin |
|---|---|---|---|---|---|---|---|
| Simulation suite | 0.88 ± 0.06 | 90% | 1.1% | 0.0 | 0 | 0 | 100% |
| Real-to-sim, checked once | 0.90 ± 0.05 | 83% | 0.9% | 0.0 | 810 | 0 | 100% |
| Real robots, 10 trials a task | 0.88 ± 0.07 | 90% | 2.0% | +0.1 | 1,440 | 120 | 0% |
| Real robots, blind pairs | 0.72 ± 0.11 | 83% | 9.9% | -0.1 | 600 | 100 | 0% |
| Trust gate | 0.91 ± 0.05 | 97% | 0.9% | 0.0 | 3,871 | 53 | 56% |
| Trust gate + steering | 0.92 ± 0.05 | 97% | 0.5% | 0.0 | 2,694 | 52 | 57% |

### Both problems

| Design | Rank match | Best model found | Clear pairs out of order | Render-trained moved up | Real trials | Per extra model | From the twin |
|---|---|---|---|---|---|---|---|
| Simulation suite | 0.75 ± 0.09 | 57% | 7.6% | +1.4 | 0 | 0 | 100% |
| Real-to-sim, checked once | 0.75 ± 0.09 | 63% | 7.7% | +1.4 | 810 | 0 | 100% |
| Real robots, 10 trials a task | 0.87 ± 0.07 | 87% | 1.9% | 0.0 | 1,440 | 120 | 0% |
| Real robots, blind pairs | 0.69 ± 0.11 | 50% | 10.6% | -0.1 | 600 | 100 | 0% |
| Trust gate | 0.88 ± 0.06 | 80% | 1.5% | 0.0 | 4,299 | 88 | 26% |
| Trust gate + steering | 0.88 ± 0.06 | 87% | 2.2% | 0.0 | 3,487 | 86 | 29% |

## What it says

- With accurate twins, the twin alone wins. Real-to-sim ranks at 0.97 with 810 real trials; the gate ranks at
  0.94 and spends 3,505. Real checks buy nothing when the twin is right.
- When the twin overrates render-trained models, twin-only designs lift those models about 1.4 places and fall to
  0.74. The gate removes the lift and ranks best at 0.88, level with 10 real trials a task (0.87), and finds the
  best model more often (80% against 60%).
- When some twins scramble models, the gate ranks best (0.91 to 0.92) and finds the best model 97% of the time.
- With both problems, the gate and 10 real trials a task tie on rank match (0.88 and 0.87).
- Blind pairs as simulated here rank worst everywhere (0.68 to 0.72). RoboArena itself also uses progress scores
  and a task-aware ranking, which this does not model.
- The gate is never the cheapest. It pays roughly 2,400 to 4,300 real trials up front, then 22 to 88 per extra
  model, against 120 for 10 real trials a task. It gets cheaper relative to real-only designs the more models a
  version scores. Where the twin can't be trusted for render-trained models, those models still need real trials
  on most tasks, so the gate costs more unless a version scores many models.

## Three design changes it led to

1. Score every task, choosing the source per model type. The first board kept only tasks trusted for every type
   on the board. In simulation, one untrusted type emptied it (2% of scores from the twin), and it ranked worse in
   3 of 4 scenarios while spending more real trials. Now each model is scored on every task: from the twin where
   the gate trusts it for the model's type, otherwise from real trials.
2. A consistency test instead of a Kendall tau bar. With 30 real trials, an accurate twin fell under tau 0.6 on
   about one task in six, because tau ignores how noisy each policy's real rate is. The new test asks whether the
   policies' gaps differ more than trial noise explains, a chi-square test that uses each policy's noise. Accurate
   twins passed 214 of 240 tasks instead of 198, and the gate's rank match with accurate twins rose from 0.92 to 0.94.
3. Steering weighs benefit against cost, in real trials. A gate left unsettled costs real trials for every later
   model of that type, so settling it is worth `models_per_type × real_only_trials`. Steering adds trials in
   batches of 15 and calls a twin unfixable only after 60 trials per policy. At the same budget it used 12% to 30%
   fewer real trials than the plain gate, kept rank match within 0.01, and found the best model as often or more
   often in every scenario.

Steering also sets the trade between up-front and per-model cost. With accurate twins and a version expected to
score 30 models of each type, steering ranked at 0.95 with 2,691 trials up front and 20 per model. At 90 models
that is 4,461 real trials, against 5,460 for uniform 30-trial references.

## Limits

- One model of the world. Real twins fail in ways not modelled here, such as contact physics that breaks only some
  tasks.
- Each design is reduced to how it measures. Real benchmarks do more than this.
- The truth is the mean over the same 12 tasks, so how tasks are chosen plays no part.
- The real check before tier 1, conditions and operating metrics are not simulated.

## Run it again

```bash
cd fair-robot-benchmark
uv run frb compare --seeds 30
```
