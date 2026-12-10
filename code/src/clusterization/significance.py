"""Paired, conditional inference for fixed clustering pools.

Independent random label disclosures are the observations. A bootstrap draw
used by a selector is never an observation for statistical inference.
"""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy import stats

from .backend import Backend
from .metrics import ari_grid
from .sampling import bootstrap_weights
from .selection import TOLERANCE, choose
from .storage import derived_seed

METHODS = ("M0", "M1", "M2", "M5", "M6", "M7")
BASELINES = ("M1", "M5", "M2", "M7", "M0")
BUDGETS = (10, 20, 30, 50, 100)


def load_inputs(path):
    """Verify each immutable input before yielding its frozen arrays."""
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        for name, info in manifest["datasets"].items():
            payload = archive.read(name + ".npz")
            if hashlib.sha256(payload).hexdigest() != info["sha256"]:
                raise ValueError(f"Input checksum mismatch: {name}")
            with np.load(io.BytesIO(payload), allow_pickle=False) as arrays:
                data = dict(arrays)
            y, pool, reserve, test, groups = (data[k] for k in
                                             ("y", "pool", "reserve", "test", "groups"))
            if (pool.shape != (len(info["candidates"]), len(y))
                or len(groups) != len(y)
                or len(np.union1d(reserve, test)) != len(y)
                or np.intersect1d(groups[reserve], groups[test]).size):
                raise ValueError(f"Invalid fixed-pool input: {name}")
            yield name, info, data


def trials(name, info, data, repeats=500, budgets=BUDGETS, bootstrap=100,
           backend=None, seed=20261210, legacy=False):
    """One fixed test set, shared nested labels and shared bootstrap weights."""
    backend = backend or Backend("cpu")
    y, pool, groups, reserve, test, raw = (
        data[k] for k in ("y", "pool", "groups", "reserve", "test", "silhouette"))
    quality = ari_grid(y[test], pool[:, test], backend=backend)[0]
    allowed_budgets = [m for m in budgets if m <= len(reserve)]
    alignment = float(stats.spearmanr(raw, quality).statistic) if np.ptp(quality) > 0 and np.ptp(raw) > 0 else np.nan
    ids = [item["id"] for item in info["candidates"]]
    for r in range(repeats):
        # New random streams, disjoint from the previous 20-draw analysis.
        order_seed = derived_seed(name, r) if legacy else derived_seed("significance", seed, name, r)
        order = np.random.default_rng(order_seed).permutation(reserve)
        for m in allowed_budgets:
            labelled = order[:m]
            boot_seed = derived_seed(name, r, m) if legacy else derived_seed("significance-bootstrap", seed, name, r, m)
            weights = bootstrap_weights(groups[labelled], bootstrap, np.random.default_rng(boot_seed))
            partial = ari_grid(y[labelled], pool[:, labelled], backend=backend)[0]
            boot = ari_grid(y[labelled], pool[:, labelled], weights, backend=backend)
            decisions = {method: choose(method, partial, raw, raw, boot)["selected"]
                         for method in METHODS}
            # Hidden test scores enter only after every selection.
            row = dict(dataset=name, cohort=info["cohort"], domain=info["domain"],
                       repeat=r, budget=m, order_seed=order_seed, bootstrap_seed=boot_seed,
                       quality_range=float(np.ptp(quality)), alignment=alignment,
                       coverage=len(np.unique(y[labelled]))/len(np.unique(y)),
                       oracle=float(quality.max()))
            for method, j in decisions.items():
                row[method] = ids[j]
                row[method + "_ari"] = float(quality[j])
            yield row


def sign_test(values):
    values = np.asarray(values)
    plus = int((values > TOLERANCE).sum())
    minus = int((values < -TOLERANCE).sum())
    p = float(stats.binomtest(plus, plus + minus).pvalue) if plus + minus else 1.0
    return plus, minus, len(values) - plus - minus, p


def holm(values):
    """Step-down adjusted p-values, retaining original row order."""
    p = np.asarray(values, dtype=float)
    if not np.all(np.isfinite(p)) or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid p-values")
    order = np.argsort(p, kind="stable")
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def bootstrap_ci(values, rng, draws=10000):
    """Equivalent to resampling observations, compressed by unique values."""
    values = np.asarray(values, dtype=float)
    if not len(values):
        return np.nan, np.nan
    unique, counts = np.unique(values, return_counts=True)
    if len(unique) == 1:
        return float(unique[0]), float(unique[0])
    samples = rng.multinomial(len(values), counts / len(values), size=draws)
    means = samples @ unique / len(values)
    return tuple(np.quantile(means, [0.025, 0.975]))


def exact_binomial_ci(k, n):
    if not n:
        return np.nan, np.nan
    ci = stats.binomtest(int(k), int(n)).proportion_ci(confidence_level=0.95, method="exact")
    return ci.low, ci.high


def bounded_mean(values, quality_range, alpha=0.05):
    """Distribution-free Hoeffding inference for E[delta] in [-D,D].

    p is a conservative bound, valid for independent disclosures conditional on
    fixed data, pool and test labels. It remains valid if every draw is tied.
    """
    values = np.asarray(values, dtype=float)
    d = float(quality_range)
    mean = float(values.mean())
    n = len(values)
    if d < 0 or np.any(np.abs(values) > d + TOLERANCE):
        raise ValueError("Observed gain is outside fixed-pool range")
    if d == 0:
        return 1.0, 0.0, 0.0
    radius = d * np.sqrt(2 * np.log(2 / alpha) / n)
    p = min(1.0, 2 * np.exp(-n * mean**2 / (2 * d**2)))
    return float(p), max(-d, mean - radius), min(d, mean + radius)


def summarize(draws, ci_draws=10000, seed=20261210):
    """Separate mean inference, frequency inference, and switching diagnostics."""
    rows = []
    for (name, budget), group in draws.groupby(["dataset", "budget"], sort=True):
        n = len(group)
        for base in BASELINES:
            delta = (group.M6_ari - group[base + "_ari"]).to_numpy()
            switch = (group.M6 != group[base]).to_numpy()
            plus, minus, tie, p_sign = sign_test(delta)
            k = int(switch.sum())
            assert not np.any(np.abs(delta[~switch]) > TOLERANCE)
            rng = np.random.default_rng(derived_seed(seed, name, int(budget), base, "ci"))
            lo, hi = bootstrap_ci(delta, rng, ci_draws)
            conditional_lo, conditional_hi = bootstrap_ci(delta[switch], rng, ci_draws)
            d = float(group.quality_range.iloc[0])
            p_mean, h_lo, h_hi = bounded_mean(delta, d)
            sd = float(delta.std(ddof=1)) if n > 1 else np.nan
            # t inference is an approximation for sufficiently many informative
            # observations; omit exceptionally sparse/degenerate comparisons.
            p_t, t_lo, t_hi = np.nan, np.nan, np.nan
            if n >= 100 and plus + minus >= 20 and sd > TOLERANCE:
                se = sd / np.sqrt(n)
                p_t = 2 * stats.t.sf(abs(delta.mean()/se), n - 1)
                radius = stats.t.ppf(0.975, n - 1) * se
                t_lo, t_hi = delta.mean() - radius, delta.mean() + radius
            harm_lo, harm_hi = exact_binomial_ci(minus, n)
            sw_lo, sw_hi = exact_binomial_ci(k, n)
            ch_lo, ch_hi = exact_binomial_ci(minus, k)
            cond = float(delta[switch].mean()) if k else np.nan
            if k:
                assert np.isclose(delta.mean(), k/n * cond, atol=TOLERANCE)
            rows.append(dict(dataset=name, budget=budget, baseline=base,
                             cohort=group.cohort.iloc[0], domain=group.domain.iloc[0],
                             alignment=group.alignment.iloc[0], n=n, mean=delta.mean(), sd=sd,
                             bootstrap_low=lo, bootstrap_high=hi, hoeffding_low=h_lo,
                             hoeffding_high=h_hi, p_mean=p_mean, p_sign=p_sign, p_t=p_t,
                             t_low=t_lo, t_high=t_hi, quality_range=d,
                             improved=plus, ties=tie, worse=minus, switches=k,
                             p_improvement=plus/n, p_harm=minus/n, p_switch=k/n,
                             harm_low=harm_lo, harm_high=harm_hi,
                             switch_low=sw_lo, switch_high=sw_hi,
                             conditional_harm=minus/k if k else np.nan,
                             conditional_harm_low=ch_lo, conditional_harm_high=ch_hi,
                             conditional_gain=cond, conditional_gain_low=conditional_lo,
                             conditional_gain_high=conditional_hi,
                             adaptive_ari=group.M6_ari.mean(),
                             baseline_ari=group[base + "_ari"].mean()))
    result = pd.DataFrame(rows)
    # Primary family is fixed in advance: M6 vs M1, m=20, all datasets.
    # Every remaining dataset/budget/baseline is one secondary family.
    primary = (result.baseline == "M1") & (result.budget == 20)
    result["family"] = np.where(primary, "primary_m20", "secondary")
    for column in ("p_mean", "p_sign", "p_t"):
        corrected = column + "_holm"
        result[corrected] = np.nan
        for _, index in result.groupby("family").groups.items():
            # Undefined approximate t p-values contribute p=1 to the family.
            values = result.loc[index, column]
            result.loc[index, corrected] = np.where(values.notna(), holm(values.fillna(1)), np.nan)
    return result


def dataset_comparison(summary, seed=20261210, draws=10000):
    """Use one mean per dataset. Additional tasks are the new-data cohort."""
    rows = []
    for cohort, data in (("all", summary), ("additional", summary[summary.cohort == "additional"])):
        for base in BASELINES:
            subset = data[(data.baseline == base) & (data.budget == 20)]
            v = subset["mean"].to_numpy()
            p, m, z, pv = sign_test(v)
            # Sensitivity comparison. Signed-rank tests assume symmetric paired
            # differences under their null, unlike the exact sign test.
            informative = v[np.abs(v) > TOLERANCE]
            wp = float(stats.wilcoxon(informative, alternative="two-sided",
                                     method="auto").pvalue) if len(informative) else 1.0
            rng = np.random.default_rng(derived_seed(seed, cohort, base, "dataset"))
            lo, hi = bootstrap_ci(v, rng, draws)
            rows.append(dict(cohort=cohort, baseline=base, budget=20, datasets=len(v),
                             mean=v.mean(), win=p, tie=z, loss=m, p_sign=pv, p_wilcoxon=wp,
                             bootstrap_low=lo, bootstrap_high=hi))
    result = pd.DataFrame(rows)
    # Five comparisons within each separately reported cohort.
    result["p_sign_holm"] = result.groupby("cohort")["p_sign"].transform(holm)
    result["p_wilcoxon_holm"] = result.groupby("cohort")["p_wilcoxon"].transform(holm)
    return result


def domain_comparison(summary):
    primary = summary[(summary.baseline == "M1") & (summary.budget == 20)]
    rows = []
    for cohort, data in (("all", primary), ("additional", primary[primary.cohort == "additional"])):
        for domain, group in data.groupby("domain"):
            v = group["mean"].to_numpy()
            win, loss, tie, _ = sign_test(v)
            rows.append(dict(cohort=cohort, domain=domain, datasets=len(v), mean=v.mean(),
                             median=np.median(v), win=win, loss=loss, tie=tie))
    return pd.DataFrame(rows)


def switching_comparison(draws, ci_draws=10000, seed=20261210):
    """Compare adaptive/fixed harm against the SAME external leader.

    An exact McNemar test checks marginal harm probabilities via discordant
    paired harm indicators. Baseline-specific switch/benefit rates are exported
    to support interpretation of a change in risk.
    """
    rows, comparison = [], []
    for (name, budget), g in draws.groupby(["dataset", "budget"], sort=True):
        for method in ("M2", "M5", "M6", "M7", "M0"):
            delta = (g[method + "_ari"] - g.M1_ari).to_numpy()
            sw = (g[method] != g.M1).to_numpy()
            plus, minus, ties, _ = sign_test(delta)
            lo, hi = exact_binomial_ci(minus, len(g))
            rows.append(dict(dataset=name, budget=budget, cohort=g.cohort.iloc[0],
                             domain=g.domain.iloc[0], method=method, n=len(g),
                             mean=delta.mean(), p_improvement=plus/len(g),
                             p_harm=minus/len(g), p_tie=ties/len(g),
                             p_switch=sw.mean(), conditional_gain=delta[sw].mean() if sw.any() else np.nan,
                             harm_low=lo, harm_high=hi))
        h6 = (g.M6_ari - g.M1_ari < -TOLERANCE).to_numpy()
        h5 = (g.M5_ari - g.M1_ari < -TOLERANCE).to_numpy()
        diff = h6.astype(int) - h5.astype(int)
        more, less, ties, p = sign_test(diff)
        lo, hi = bootstrap_ci(diff, np.random.default_rng(
            derived_seed(seed, name, int(budget), "risk")), ci_draws)
        comparison.append(dict(dataset=name, budget=budget, cohort=g.cohort.iloc[0],
                               adaptive_harm=h6.mean(), fixed_harm=h5.mean(),
                               difference=diff.mean(), more_harm=more, less_harm=less,
                               ties=ties, p_mcnemar=p, ci_low=lo, ci_high=hi))
    contrast = pd.DataFrame(comparison)
    contrast["p_mcnemar_holm"] = contrast.groupby(contrast.budget.eq(20))["p_mcnemar"].transform(holm)
    return pd.DataFrame(rows), contrast


def dataset_ranks(draws):
    """Exploratory Friedman comparison, one observation per method and dataset."""
    scores = draws[draws.budget == 20].groupby(["dataset", "cohort"])[
        [m + "_ari" for m in METHODS]].mean()
    rows, tests = [], []
    for cohort, frame in (("all", scores), ("additional", scores.xs("additional", level="cohort"))):
        ranks = frame.rank(axis=1, ascending=False, method="average")
        for m in METHODS:
            rows.append(dict(cohort=cohort, method=m, mean_rank=ranks[m + "_ari"].mean(),
                             mean_ari=frame[m + "_ari"].mean(), datasets=len(frame)))
        test = stats.friedmanchisquare(*(frame[m + "_ari"].to_numpy() for m in METHODS))
        tests.append(dict(cohort=cohort, n=len(frame), statistic=test.statistic, p_friedman=test.pvalue))
    return pd.DataFrame(rows), pd.DataFrame(tests)


def exploratory_associations(summary, seed=20261210, permutations=10000):
    """Dataset-level association tests; no random assignment of domains.

    Permutation p-values describe an exchangeable-task null model, not a
    causal effect of domain. Use a +1 correction for Monte Carlo permutations.
    """
    primary = summary[(summary.baseline == "M1") & (summary.budget == 20)]
    rows = []
    for cohort, data in (("all", primary), ("additional", primary[primary.cohort == "additional"])):
        rng = np.random.default_rng(derived_seed(seed, cohort, "associations"))
        group = data.domain.to_numpy()
        v = data["mean"].to_numpy()
        observed = stats.kruskal(*(v[group == d] for d in np.unique(group))).statistic
        # Kruskal-Wallis statistic via ranks with the same tie correction for
        # every permutation. Only dataset-level ranks are shuffled.
        ranks = stats.rankdata(v)
        perm = np.array([rng.permutation(ranks) for _ in range(permutations)])
        n = len(v)
        h = sum(perm[:, group == d].sum(axis=1)**2 / (group == d).sum()
                for d in np.unique(group))
        h = (12*h/(n*(n+1))-3*(n+1))/stats.tiecorrect(ranks)
        p_domain = (1 + (h >= observed - 1e-12).sum())/(permutations + 1)
        a = data.dropna(subset=["alignment"])
        x = stats.rankdata(a.alignment.to_numpy())
        y = stats.rankdata(a["mean"].to_numpy())
        x, y = x-x.mean(), y-y.mean()
        denominator = np.linalg.norm(x)*np.linalg.norm(y)
        rho = float(x@y/denominator) if denominator else np.nan
        yp = np.array([rng.permutation(y) for _ in range(permutations)])
        p_alignment = (1 + (np.abs(yp@x/denominator) >= abs(rho)-1e-12).sum())/(permutations+1) if denominator else np.nan
        rows.append(dict(cohort=cohort, n=n, h_domain=observed, p_domain=p_domain,
                         alignment_n=len(a), spearman=rho, p_alignment=p_alignment,
                         permutations=permutations))
    return pd.DataFrame(rows)
