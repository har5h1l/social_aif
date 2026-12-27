"""The bootstrap over runs against a direct calculation, and which rows may be missing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from social_learning.analysis import stats


def direct(values: np.ndarray) -> tuple[float, float, float]:
    """All 10,000 resamples drawn at once."""
    picked = np.random.default_rng(900_001).integers(0, len(values), (10_000, len(values)))
    lower, upper = np.quantile(values[picked].mean(axis=1), [0.025, 0.975])
    return float(values.mean()), float(lower), float(upper)


@pytest.mark.parametrize("draws_at_once", [1_000_000, 100])
def test_interval_equals_a_direct_calculation(
    monkeypatch: pytest.MonkeyPatch, draws_at_once: int
) -> None:
    monkeypatch.setattr(stats, "DRAWS_AT_ONCE", draws_at_once)  # memory must not change numbers
    stats._counts.cache_clear()
    values = np.array([0.0, 1.0, 1.0, 0.5, 0.25, 0.0, 1.0])
    got = stats.interval(pd.Series(values))
    assert (got.estimate, got.lower, got.upper) == pytest.approx(direct(values))
    assert got.runs == 7


@pytest.mark.parametrize("value", [-np.log(3.0), 0.1, 100.0])
def test_runs_that_all_agree_give_an_interval_of_no_width(value: float) -> None:
    values = np.full(200, value)
    values[::3] = np.nextafter(value, 0.0)  # equal but for the last bit
    got = stats.interval(pd.Series(values))
    assert got.lower == got.estimate == got.upper == pytest.approx(value)


def test_columns_share_their_resamples() -> None:
    values = np.array([[0.0, 3.0], [1.0, 1.0], [1.0, 2.0]])
    for column, got in zip(values.T, stats.intervals(values)):
        assert got == stats.interval(pd.Series(column))


def test_between_resamples_runs_and_skips_those_outside_a_set() -> None:
    first = pd.Series([1.0, 0.0, 1.0], index=[0, 1, 2])
    second = pd.Series([0.0, 0.5], index=[3, 4])
    table = np.array([[1, np.nan], [0, np.nan], [1, np.nan], [np.nan, 0], [np.nan, 0.5]])
    differences = []
    for picked in np.random.default_rng(900_001).integers(0, 5, (10_000, 5)):
        columns = [table[picked, i][~np.isnan(table[picked, i])] for i in (0, 1)]
        if all(len(column) for column in columns):
            differences.append(columns[0].mean() - columns[1].mean())
    got = stats.between(first, second)
    assert got.estimate == pytest.approx(2 / 3 - 0.25)
    assert [got.lower, got.upper] == pytest.approx(np.quantile(differences, [0.025, 0.975]))


def rows(values: dict[tuple[int, int], float]) -> pd.DataFrame:
    return pd.DataFrame([{"seed": s, "episode": e, "x": x} for (s, e), x in values.items()])


def test_paired_averages_within_a_run_and_keeps_runs_of_the_subset() -> None:
    treatment = rows({(0, 1): 1.0, (0, 2): 0.0, (3, 1): 1.0})
    control = rows({(3, 1): 0.0, (0, 2): 0.0, (0, 1): 0.0})
    got = stats.paired(treatment, control, "x")
    assert got.to_dict() == {0: 0.5, 3: 1.0}


def test_paired_matches_rows_by_key_not_by_position() -> None:
    treatment = rows({(3, 1): 5.0, (0, 2): 2.0, (0, 1): 1.0})
    control = rows({(0, 1): 0.0, (3, 1): 1.0, (0, 2): 0.0})
    assert stats.paired(treatment, control, "x").to_dict() == {0: 1.5, 3: 4.0}


def test_paired_refuses_unmatched_repeated_or_missing_rows() -> None:
    whole = rows({(0, 1): 1.0, (1, 1): 0.0})
    with pytest.raises(ValueError, match="different rows"):
        stats.paired(whole, rows({(0, 1): 1.0, (2, 1): 0.0}), "x")
    twice = pd.concat([whole, whole.iloc[:1]])
    for treatment, control in ((twice, whole), (whole, twice), (twice, twice)):
        with pytest.raises(ValueError, match="two rows share"):
            stats.paired(treatment, control, "x")
    gap = rows({(0, 1): float("nan"), (1, 1): 0.0})
    for treatment, control in ((gap, whole), (whole, gap)):
        with pytest.raises(ValueError, match="missing"):
            stats.paired(treatment, control, "x")


def test_anything_missing_raises() -> None:
    whole = rows({(0, 1): 1.0, (1, 1): 0.0})
    with pytest.raises(ValueError, match="different rows"):
        stats.paired(whole, whole.iloc[:1], "x")
    with pytest.raises(ValueError, match="missing"):
        stats.per_run(rows({(0, 1): float("nan")}), "x")
    with pytest.raises(ValueError, match="no rows"):
        stats.per_run(whole.iloc[:0], "x")
    with pytest.raises(ValueError, match="matching"):
        stats.matching(whole.iloc[:1], whole, ["seed", "episode"])
