# Validation protocol: every computation is checked three ways.
#   Leg 1: the implementation (paper.analysis.statistical_tests).
#   Leg 2: independent re-derivation (loop-based chi-square with math.fsum,
#          exact enumeration of every label arrangement via itertools).
#   Leg 3: answer key from scipy (chi2_contingency, permutation_test).
# Monte Carlo p-values are compared with a binomial tolerance, never a loose one.
import itertools
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from paper.analysis import statistical_tests as st

RESULTS = Path(__file__).resolve().parents[1] / "paper" / "results" / "stat_tests.json"


def _mk(values):
    return pd.DataFrame({"conflict_type": values})


def _brute_chi2(obs, yates=False):
    rows = [sum(r) for r in obs]
    cols = [sum(c) for c in zip(*obs, strict=True)]
    n = sum(rows)
    terms = []
    for i, r in enumerate(obs):
        for j, o in enumerate(r):
            e = rows[i] * cols[j] / n
            d = abs(o - e)
            if yates:
                d -= min(0.5, d)
            terms.append(d * d / e)
    return math.fsum(terms)


def _table(type_codes, site_codes):
    nt, ns = int(max(type_codes)) + 1, int(max(site_codes)) + 1
    tb = [[0] * ns for _ in range(nt)]
    for a, b in zip(type_codes, site_codes, strict=True):
        tb[a][b] += 1
    return tb


def _exact_p(type_codes, site_codes, yates=False):
    n, k = len(site_codes), int(sum(site_codes))
    obs = _brute_chi2(_table(type_codes, site_codes), yates)
    hits = total = 0
    for combo in itertools.combinations(range(n), k):
        s = [0] * n
        for idx in combo:
            s[idx] = 1
        total += 1
        hits += _brute_chi2(_table(type_codes, s), yates) >= obs - 1e-12
    return hits / total


TABLES = [
    [[2, 2], [2, 2]],
    [[4, 0], [0, 4]],
    [[10, 5], [3, 12], [7, 7]],
    [[20, 3], [5, 9], [11, 4], [2, 6], [8, 8]],
    [[5, 5], [5, 5], [5, 5]],
    [[3, 4]],
]


@pytest.mark.parametrize("tb", TABLES)
def test_statistic_three_legs(tb):
    impl = st._chi2_from_counts(np.array(tb))
    assert math.isclose(impl, _brute_chi2(tb), rel_tol=1e-12, abs_tol=1e-12)
    key = float(stats.chi2_contingency(np.array(tb), correction=False)[0])
    assert math.isclose(impl, key, rel_tol=1e-12, abs_tol=1e-12)


TYPES = [0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2]
SITES = [0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]


def test_monte_carlo_p_agrees_with_exact_enumeration_and_scipy():
    exact = _exact_p(TYPES, SITES)
    n = 20_000
    _, p_impl = st.monte_carlo_chi2_p(np.array(TYPES), np.array(SITES), n_perm=n, seed=1)
    assert abs(p_impl - exact) <= 4 * math.sqrt(exact * (1 - exact) / n) + 2 / n

    def stat(x, y):
        return stats.chi2_contingency(_table(x, y), correction=False)[0]

    n3 = 5_000
    p_key = stats.permutation_test(
        (np.array(TYPES), np.array(SITES)),
        stat,
        permutation_type="pairings",
        alternative="greater",
        n_resamples=n3,
        random_state=1,
    ).pvalue
    assert abs(p_key - exact) <= 4 * math.sqrt(exact * (1 - exact) / n3) + 2 / n3


def test_two_by_two_reports_yates_chi2_but_permutation_statistic_is_uncorrected():
    g, m = _mk(["a"] * 6 + ["b"] * 2), _mk(["a"] + ["b"] * 5)
    out = st.conflict_type_test(g, m)["conflict_type_chi2"]
    tb = [[6, 1], [2, 5]]
    assert math.isclose(out["chi2"], _brute_chi2(tb, True), rel_tol=1e-12)
    assert math.isclose(out["chi2"], float(stats.chi2_contingency(np.array(tb))[0]), rel_tol=1e-12)
    codes = pd.factorize(pd.concat([g.conflict_type, m.conflict_type], ignore_index=True))[0]
    sites = np.array([0] * 8 + [1] * 6)
    obs, _ = st.monte_carlo_chi2_p(codes, sites, n_perm=10, seed=1)
    assert math.isclose(obs, _brute_chi2(tb, False), rel_tol=1e-12)
    key = float(stats.chi2_contingency(np.array(tb), correction=False)[0])
    assert math.isclose(obs, key, rel_tol=1e-12)
    assert math.isclose(
        _exact_p(list(codes), list(sites), False),
        _exact_p(list(codes), list(sites), True),
        abs_tol=1e-12,
    )


def test_missing_conflict_type_raises_clear_error():
    with pytest.raises(ValueError, match="missing"):
        st.conflict_type_test(_mk(["a", None, "b"]), _mk(["a", "b"]))
    with pytest.raises(ValueError, match="missing"):
        st.conflict_type_test(_mk(["a", "b"]), _mk(["a", float("nan")]))


def test_empty_input_raises_value_error():
    with pytest.raises(ValueError):
        st.conflict_type_test(_mk([]), _mk([]))


def test_single_type_gives_chi2_zero_and_p_one():
    out = st.conflict_type_test(_mk(["a"] * 4), _mk(["a"] * 3))["conflict_type_chi2"]
    assert out["chi2"] == 0
    assert out["p_monte_carlo"] == 1.0


def test_row_order_does_not_change_result():
    g, m = _mk(["a"] * 20 + ["b"] * 20), _mk(["a"] * 2 + ["b"] * 18)
    r1 = st.conflict_type_test(g, m)["conflict_type_chi2"]
    g2 = g.sample(frac=1, random_state=3).reset_index(drop=True)
    m2 = m.sample(frac=1, random_state=4).reset_index(drop=True)
    r2 = st.conflict_type_test(g2, m2)["conflict_type_chi2"]
    assert math.isclose(r1["chi2"], r2["chi2"], rel_tol=1e-12)
    p, n = r1["p_monte_carlo"], st.N_PERM
    assert abs(p - r2["p_monte_carlo"]) <= 2 * (4 * math.sqrt(p * (1 - p) / n) + 2 / n)


def test_committed_conflict_type_stats_match_independent_calculations():
    j = json.loads(RESULTS.read_text())["conflict_type_chi2"]
    tb = pd.DataFrame(j["table"]).fillna(0).astype(int).values
    assert math.isclose(j["chi2"], _brute_chi2(tb.tolist()), rel_tol=1e-9)
    assert math.isclose(j["chi2"], float(stats.chi2_contingency(tb)[0]), rel_tol=1e-9)
    assert j["dof"] == 4
    assert math.isclose(j["p"], math.exp(-j["chi2"] / 2) * (1 + j["chi2"] / 2), rel_tol=1e-6)
    assert j["p_monte_carlo"] < 0.001
