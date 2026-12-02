import random
from statistics import mean

from fair_robot_benchmark import simulate as sim

ACCURATE, OVERRATED = sim.SCENARIOS[0], sim.SCENARIOS[1]


def runs_of(scenario, seeds=5):
    out = []
    for seed in range(seeds):
        world = sim.make_world(scenario, random.Random(f"test/{seed}"))
        out.append({name: sim.judge(world, run(world, random.Random(f"test/{seed}/{name}")))
                    for name, run in sim.designs(scenario).items()})
    return out


def avg(rows, design, key):
    return mean(r[design][key] for r in rows)


def test_worlds_and_results_repeat_for_a_seed():
    a, b = (sim.make_world(OVERRATED, random.Random("same")) for _ in range(2))
    assert a.true == b.true and a.twin == b.twin
    assert sim.judge(a, sim.gated(a, random.Random(1))) == sim.judge(b, sim.gated(b, random.Random(1)))


def test_render_bias_moves_sim_trained_models_up_unless_the_gate_catches_it():
    rows = runs_of(OVERRATED)
    suite = avg(rows, "Simulation suite (LIBERO-style)", "sim_overrated_by")
    gated = avg(rows, "Trust gate, 30 trials per reference", "sim_overrated_by")
    assert suite > 1.0 and abs(gated) < 0.5


def test_with_accurate_twins_the_twin_alone_ranks_well():
    rows = runs_of(ACCURATE)
    assert avg(rows, "Real-to-sim, checked once (PolaRiS / X2Real-style)", "tau") > 0.9


def test_steering_spends_fewer_real_trials_than_uniform():
    for scenario in (ACCURATE, OVERRATED):
        rows = runs_of(scenario)
        assert avg(rows, "Trust gate + steering, same budget", "real_trials") < \
            avg(rows, "Trust gate, 30 trials per reference", "real_trials")


def test_compare_reports_every_design_in_every_scenario():
    rows = sim.compare(seeds=1)
    assert len(rows) == len(sim.SCENARIOS) * 6
    assert {"tau", "top1", "order_errors", "sim_overrated_by", "real_trials", "per_extra_model", "twin_share"} <= rows[0].keys()
