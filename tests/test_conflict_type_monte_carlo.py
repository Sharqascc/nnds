import pandas as pd

from paper.analysis import statistical_tests as st


def _df(types):
    return pd.DataFrame({"conflict_type": types})


def test_monte_carlo_p_is_deterministic_and_small_for_different_mixes():
    giti, mrc = _df(["a"] * 20 + ["b"] * 20), _df(["a"] * 2 + ["b"] * 18)
    r1 = st.conflict_type_test(giti, mrc)["conflict_type_chi2"]
    r2 = st.conflict_type_test(giti, mrc)["conflict_type_chi2"]
    assert r1["p_monte_carlo"] == r2["p_monte_carlo"]
    assert 0 < r1["p_monte_carlo"] < 0.05
    assert r1["n_permutations"] == st.N_PERM


def test_identical_distributions_give_p_of_one():
    giti, mrc = _df(["a", "b"] * 20), _df(["a", "b"] * 10)
    assert st.conflict_type_test(giti, mrc)["conflict_type_chi2"]["p_monte_carlo"] == 1.0
