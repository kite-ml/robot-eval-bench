import pytest

from fair_robot_benchmark.stats import ac_diff, binom_tail, chi2_sf, cohen_kappa, kendall_tau, wilson


def test_wilson_matches_published_numbers():
    assert tuple(round(x, 3) for x in wilson(5, 10)) == (0.237, 0.763)
    assert wilson(0, 10)[0] == 0.0 and round(wilson(0, 10)[1], 3) == 0.278
    assert wilson(15, 15)[1] == 1.0 and round(wilson(15, 15)[0], 3) == 0.796


def test_wilson_needs_an_episode():
    with pytest.raises(ValueError):
        wilson(0, 0)


def test_kendall_tau_extremes_and_ties():
    assert kendall_tau([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert kendall_tau([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    assert kendall_tau([1, 2, 3], [5, 5, 5]) == 0.0


def test_chi2_sf_matches_tables():
    assert chi2_sf(15.507, 8) == pytest.approx(0.05, abs=0.002)  # the 5% critical value for 8 degrees of freedom
    assert chi2_sf(0.0001, 3) > 0.99
    assert chi2_sf(5.0, 0) == 1.0


def test_binom_tail():
    assert binom_tail(10, 10) == pytest.approx(1 / 1024)
    assert binom_tail(0, 7) == 1.0


def test_cohen_kappa():
    assert cohen_kappa([(True, True), (False, False)]) == 1.0
    assert cohen_kappa([(True, False), (False, True)]) == -1.0
    assert cohen_kappa([(True, True), (True, True)]) == 1.0


def test_ac_diff_keeps_uncertainty_at_zero_and_full():
    d, var = ac_diff(30, 30, 0, 30)
    assert 0.9 < d < 1 and var > 0
