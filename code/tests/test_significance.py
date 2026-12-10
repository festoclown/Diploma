import io
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from clusterization.significance import (
    bounded_mean, bootstrap_ci, holm, load_inputs, sign_test, summarize,
    switching_comparison, trials,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def test_holm_stepdown_preserves_order():
    np.testing.assert_allclose(holm([0.03, 0.001, 0.04, 0.01]), [0.06, 0.004, 0.06, 0.03])
    assert sign_test([0, 0, 0]) == (0, 0, 3, 1)
    assert sign_test([1, 1, 0, 0]) == (2, 0, 2, 0.5)


def test_bounded_inference_handles_zero_variation_without_false_certainty():
    # An observed all-tie sample can occur when other candidates have different
    # quality. The bounded-mean interval must still have positive width.
    p, lo, hi = bounded_mean(np.zeros(500), 0.2)
    assert p == 1 and lo < 0 < hi
    assert bounded_mean(np.zeros(500), 0) == (1, 0, 0)
    p, lo, hi = bounded_mean(np.full(500, 0.1), 0.25)
    assert p < 0.05 and lo > 0
    assert bootstrap_ci(np.zeros(500), np.random.default_rng(42)) == (0, 0)


def test_frozen_old_pools_reproduce_original_choices():
    with ZipFile(FIXTURES / "paper_inputs.zip") as archive:
        for name, info, data in load_inputs(FIXTURES / "significance_inputs.zip"):
            if info["cohort"] != "original":
                continue
            reference = pd.read_csv(io.BytesIO(archive.read(f"reports/light_series/cpu/{name}.csv")))
            current = pd.DataFrame(trials(name, info, data, repeats=20, budgets=(20, 50), legacy=True))
            cols = ["repeat", "budget", "M1", "M2", "M5", "M6"]
            pd.testing.assert_frame_equal(
                current[cols].sort_values(cols[:2]).reset_index(drop=True),
                reference[cols].sort_values(cols[:2]).reset_index(drop=True),
            )


def test_reproducible_pairing_and_risk_decomposition():
    name, info, data = next(load_inputs(FIXTURES / "significance_inputs.zip"))
    current = pd.DataFrame(trials(name, info, data, repeats=30, budgets=(20, 50), seed=55))
    again = pd.DataFrame(trials(name, info, data, repeats=30, budgets=(20, 50), seed=55))
    pd.testing.assert_frame_equal(current, again)
    assert current.groupby("repeat").order_seed.nunique().eq(1).all()
    s = summarize(current, ci_draws=500)
    assert (s.improved + s.worse + s.ties == s.n).all()
    changed = s[s.switches > 0]
    np.testing.assert_allclose(changed.p_switch * changed.conditional_gain, changed["mean"])
    rates, risks = switching_comparison(current, ci_draws=500)
    np.testing.assert_allclose(risks.difference, risks.adaptive_harm - risks.fixed_harm)
    assert risks.p_mcnemar_holm.between(0, 1).all()
    assert (rates.p_improvement + rates.p_harm + rates.p_tie).sub(1).abs().max() < 1e-12


def test_dataset_level_comparison_counts_tasks_not_disclosures():
    from clusterization.significance import dataset_comparison, dataset_ranks, exploratory_associations

    # Small deterministic series with the same number of tasks as the paper.
    rows = []
    for name, info, data in load_inputs(FIXTURES / "significance_inputs.zip"):
        rows.extend(trials(name, info, data, repeats=5, budgets=(20,), bootstrap=10))
    raw = pd.DataFrame(rows)
    s = summarize(raw, ci_draws=200)
    comparisons = dataset_comparison(s, draws=200)
    assert set(comparisons[comparisons.cohort == "all"].datasets) == {17}
    assert set(comparisons[comparisons.cohort == "additional"].datasets) == {11}
    assert comparisons.p_wilcoxon_holm.between(0, 1).all()
    ranks, friedman = dataset_ranks(raw)
    assert len(ranks) == 12 and set(friedman.n) == {11, 17}
    np.testing.assert_allclose(ranks.groupby("cohort").mean_rank.mean(), 3.5)
    a = exploratory_associations(s, permutations=200)
    assert a.p_domain.between(1/201, 1).all()
    assert a.p_alignment.between(1/201, 1).all()
