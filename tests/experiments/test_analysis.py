"""AT-08: case-level inference, cluster bootstrap, test applicability, Holm, claim levels."""
import numpy as np

from experiments.m.analyze import cluster_bootstrap, holm, level, mcnemar_exact


def test_bootstrap_resamples_cases_not_executions():
    seen = []

    def stat(sample):
        seen.append(len(sample))
        return 0.0
    cluster_bootstrap(np.array(["c1", "c2", "c3"]), stat, n_boot=20)
    assert set(seen) == {3}            # each replicate draws n CASES (repetitions travel with the case)


def test_mcnemar_descriptive_when_few_discordant():
    a = np.array([1, 1, 1, 0, 0, 1], bool)
    b = np.array([1, 0, 1, 0, 0, 1], bool)
    r = mcnemar_exact(a, b)
    assert r["discordant"] == 1 and r["descriptive_only"] and 0 <= r["p"] <= 1


def test_mcnemar_exact_values():
    a = np.array([True] * 12 + [False] * 0 + [True] * 5)
    b = np.array([False] * 12 + [True] * 5)
    r = mcnemar_exact(a, b)
    assert r["discordant"] == 12 and not r["descriptive_only"] and r["p"] < 0.01


def test_holm_monotone():
    adj = holm({"P1": 0.01, "P2": 0.04, "P3": 0.03})
    assert adj["P1"] == 0.03 and adj["P3"] == 0.06 and adj["P2"] == 0.06


def test_claim_levels():
    assert level(0.02, -0.1, 0.1, True, None, None).startswith("c")
    assert level(0.10, -0.02, 0.2, True, {"descriptive_only": True}, 0.5).startswith("b")
    assert level(0.10, 0.02, 0.2, True, {"descriptive_only": False}, 0.01).startswith("a")
    assert level(0.10, 0.02, 0.2, True, {"descriptive_only": False}, 0.20).startswith("b")
    assert level(-0.10, -0.2, -0.02, False, None, None).startswith("a")   # lower is better (P3)
