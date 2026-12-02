# Fair Robot Benchmark: phase 1 plan

Phase 1 proves the trust gate on three cells in about six weeks. For each cell and each model type, we publish
whether the twin agrees with the real robot, with every number, good or bad. Nothing else in the benchmark is
worth building if the gate doesn't hold.

Phase 1 has no public board, no hidden test set and no outside body owning the rules. Those come later. The
software is in this folder; how the design compares with other benchmarks in simulation is in
[comparison.md](comparison.md).

## The bars, fixed before any result

The gate passes a task for a model type only when all of these hold. They are the defaults in `GateConfig`
and they don't change once phase 1 data starts coming in.

| Check | Bar |
|---|---|
| Reference policies per cell | at least 8 |
| Consistency over all reference policies | the gaps (twin rate minus real rate) differ no more than trial noise explains, once each type's average gap is taken out: chi-square p at least 0.05 |
| Calibration for the model type | pooled 90% interval of the gap inside ±0.15 |
| No policy of that type clearly off | no single policy's 95% interval entirely outside ±0.15 |

A clear miss on any check is a fail. A result that is neither a clear pass nor a clear fail is
"insufficient", and the report says so instead of rounding it to a pass.

The consistency test replaced a Kendall tau bar after simulation showed tau failing about one accurate twin in
six at 30 real trials ([comparison](comparison.md)). Tau is still reported.

Pooling per type matters: one policy with 30 real trials has a gap interval about ±0.2 wide, too wide to pass
±0.15. Three policies of the same type pooled give about ±0.07.

Where the gate doesn't pass a task for a model type, models of that type are scored on that task from real
trials, in the same score with a wider interval.

## The three cells

Pick cells that already have a twin and recordings, and whose owners sign written data rights before any of
their results are published.

| Cell | Robot | Before gating |
|---|---|---|
| Bin picking | a two-arm table cell | a twin with contact grasps and recordings to train on |
| Two-arm transfer | a two-arm cell | switch any welded grasps to contact grasps |
| Single-arm pick and place | a low-cost open-source arm, run in house | a twin fitted to a public dataset |

A twin that grasps with welds has to move to contact grasps before it is gated: welds alone can move a success
rate by tens of points. If a twin was built by hand rather than from recordings, the report says so.

## Reference policies

Each cell needs 8 to 10 policies spread across what they were trained on, because the gate measures trust per
model type.

| Type | Policies |
|---|---|
| real | ACT, SmolVLA and π0.5 trained on real episodes only |
| mixed | ACT at three real shares, for example 60%, 33% and 12% |
| sim | ACT and SmolVLA trained on twin renders only |
| floor | a policy that holds still, to check that both sides score 0 |

Every policy is listed in `models.json` with its `model_type` before it runs.

## Real trials

- Start at 15 trials per policy and let `frb steer` add batches where the gate needs them. Plan for up to 30 per
  policy, about 300 per cell and 900 in total. In simulation, steering reached the same accuracy as 30 per policy
  with 12% to 30% fewer trials.
- Starts come from the practice seeds (`frb seed --split practice`). The same starts are placed on the real
  table with a printed placement mat, and the twin runs the same starts plus more. Matching starts let the
  report compare twin and robot episode by episode.
- Blind: the operator sees a random code for each policy, not its name.
- Every trial records all cameras and one row in `trials.csv`: task, model, start, success, failure reason.
- Two people label each failure from the video. A third settles disagreements.
- About 2 to 3 minutes per trial with the reset, so 10 to 15 robot-hours per cell.

## Twin runs

- 1,000 episodes per policy per cell on the cell's practice seed base, normal light only. The gate only covers
  conditions the real trials covered; lighting and clutter get their own gate later.
- `frb run` submits prepared jobs to Kite's `/v1/evaluations` with the benchmark's seeds and writes the results
  to `runs.json`. Results from evaluations started elsewhere import with `runs_from_kite_evaluation`.
- 30,000 episodes in total.

## The judge

The labelled real trials give real policy failures, which the judge benchmark at the root of this repository
doesn't have yet. Phase 1 tests the best judges from it on them with `frb judge`: GPT 5.6 Sol, Gemini 3.7 flash
and Kimi 3. A judge may score real video only if the lower bound of its accuracy, of failures caught and of
successes kept is at least 0.8. The labelled failures can also become a harder second round of the judge
benchmark.

## Six weeks

| Week | Work |
|---|---|
| 1 | Real-trial agreements with the cells' owners, with written data rights. Arms for the in-house cell. Contact grasps in every twin. |
| 1 to 2 | Train the missing reference policies. |
| 2 to 3 | Twin runs, 30,000 episodes. |
| 3 to 5 | Real trials, up to 900, and labelling. |
| 5 | Judge test on the labelled failures. |
| 6 | `frb gate` on all three cells, the write-up, and the decision on bars for version 1. |

## Open decisions

- Which sites run real trials, and their data-rights terms.
- Buying arms for an in-house cell, or finding another site.
- The budget for GPU time, reference-policy training and real trials.
- Who labels failures.

## Done when

- Gate verdicts for 3 cells × 3 model types are published with their numbers.
- The judge's accuracy on real failures is published with intervals.
- The version 1 bars are kept or changed, with the reason written down.
- If the gate fails broadly, the report lists what to fix in the twins, and phase 2 waits.

## What the software covers

Built and tested, no dependencies: the version and model files, secret test seeds with published commitments,
the trust gate, the board (every task scored, from the twin or real trials per model type; tiers; the real
check before tier 1; the try cap; the operator's own models listed apart; drop by condition; throughput against
human teleop), steering, the judge check, a simulator that compares benchmark designs, a runner for
`/v1/evaluations`, importers, and the `frb` command.

Not built yet: serving makers' endpoints through a model gateway, and the public board page. The runner has
only been tested against a stand-in for the API, not the live service.
