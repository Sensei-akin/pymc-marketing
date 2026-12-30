#   Copyright 2022 - 2026 The PyMC Labs Developers
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
"""Tests for the posterior-based budget bounds.

Most tests use a model whose bound has a closed form. Each cell's response per
period is ``beta * (1 - exp(-lam * x))`` with ``lam`` known and ``beta`` drawn, so
the marginal return at a per-period budget ``b`` is ``beta * lam * exp(-lam * b)``
and the bound solves ``q * lam * exp(-lam * b) = threshold``, where ``q`` is the
order statistic of ``beta`` that ``probability`` of the draws reach.
"""

import warnings

import numpy as np
import pymc as pm
import pymc.dims as pmd
import pytensor.xtensor as ptx
import pytest
import xarray as xr
from scipy.optimize import brentq

from pymc_marketing.mmm import PowerPriceResponse
from pymc_marketing.mmm.budget_bounds import (
    BudgetBoundsEstimate,
    estimate_budget_bounds,
    summarize_allocation,
)
from pymc_marketing.mmm.budget_optimizer import BudgetOptimizer, MinimizeException
from pymc_marketing.mmm.constraints import (
    build_budget_limit_constraint,
    build_default_sum_constraint,
)
from pymc_marketing.mmm.utility import average_response

CHANNELS = ["a", "b"]
LAM = np.array([0.02, 0.01])
PERIODS = 5
N_DRAWS = 100
SEARCH_UPPER = 1_000.0
# The default tolerance is 1e-6 of the search interval; the finite difference adds less.
ATOL = 5e-3
# Threshold for the tests of a passed-in benchmark; the shadow price has its own tests.
THRESHOLD = 1.0


def _beta_draws(seed: int = 0, sigma: float = 0.3) -> np.ndarray:
    """Draws of ``beta`` with shape ``(chain, draw, channel)``."""
    rng = np.random.default_rng(seed)
    return rng.lognormal(np.log([200.0, 400.0]), sigma, size=(2, N_DRAWS // 2, 2))


def _posterior(draws: np.ndarray, **extra: xr.DataArray) -> xr.DataTree:
    posterior = xr.Dataset(
        {"beta": (("chain", "draw", "channel"), draws)},
        coords={
            "chain": np.arange(draws.shape[0]),
            "draw": np.arange(draws.shape[1]),
            "channel": CHANNELS,
        },
    )
    return xr.DataTree.from_dict({"posterior": posterior, **extra})


def _model(kind: str = "saturating") -> pm.Model:
    """A ``(date, channel)`` model with a closed-form response.

    ``kind`` selects the response: ``"saturating"`` (concave), ``"s_shaped"``
    (marginal return rises, then falls), ``"coupled"`` (a cell's response depends
    on the other cell's budget) or ``"mediated"`` (the total response has a part
    the cell responses do not carry).
    """
    with pm.Model(coords={"channel": CHANNELS}) as model:
        model.add_coord("date", length=PERIODS)
        x = pmd.Data("channel_data", np.zeros((PERIODS, 2)), dims=("date", "channel"))
        beta = pmd.HalfNormal("beta", 1.0, dims="channel")
        lam = ptx.as_xtensor(LAM, dims=("channel",))
        if kind == "s_shaped":
            half = ptx.as_xtensor(1 / LAM, dims=("channel",))
            contribution = beta * x**2 / (half**2 + x**2)
        else:
            contribution = beta * (1 - ptx.math.exp(-lam * x))
        if kind == "coupled":
            contribution = contribution * (1 + 1e-3 * x.sum("channel"))
        contribution = pmd.Deterministic(
            "channel_contribution_original_scale", contribution
        )
        total = contribution.sum()
        if kind == "mediated":
            total = total + 0.5 * x.sum()
        pmd.Deterministic("total_media_contribution_original_scale", total)
    return model


def _optimizer(kind: str = "saturating", draws=None, **kwargs) -> BudgetOptimizer:
    draws = _beta_draws() if draws is None else draws
    kwargs.setdefault("num_periods", PERIODS)
    return BudgetOptimizer(model=_model(kind), idata=_posterior(draws), **kwargs)


def _reached_by(draws: np.ndarray, probability: float) -> np.ndarray:
    """Per channel, the largest value that ``probability`` of the draws reach."""
    flat = np.sort(draws.reshape(-1, draws.shape[-1]), axis=0)
    n = flat.shape[0]
    return flat[n - int(np.ceil(probability * n - 1e-9))]


def _closed_form_bound(draws, threshold: float, probability: float) -> np.ndarray:
    return np.log(_reached_by(draws, probability) * LAM / threshold) / LAM


@pytest.fixture(scope="module")
def optimizer() -> BudgetOptimizer:
    return _optimizer(constraints=[build_budget_limit_constraint()])


@pytest.fixture(scope="module")
def estimate(optimizer) -> BudgetBoundsEstimate:
    return optimizer.estimate_budget_bounds(
        marginal_return_threshold=THRESHOLD, search_upper=SEARCH_UPPER
    )


@pytest.mark.parametrize(
    "threshold, probability",
    [(1.0, 0.9), (0.5, 0.9), (2.0, 0.9), (1.0, 0.5), (1.0, 0.99)],
)
def test_bound_matches_closed_form(optimizer, threshold, probability):
    estimate = optimizer.estimate_budget_bounds(
        search_upper=SEARCH_UPPER,
        marginal_return_threshold=threshold,
        probability=probability,
    )

    upper = estimate.budget_bounds.sel(bound="upper", channel=CHANNELS).values
    expected = _closed_form_bound(_beta_draws(), threshold, probability)
    np.testing.assert_allclose(upper, expected, atol=ATOL)
    assert estimate.marginal_return_threshold == threshold
    assert estimate.probability == probability


def test_estimate_layout_and_diagnostics(optimizer, estimate):
    assert isinstance(estimate, BudgetBoundsEstimate)
    assert estimate.budget_bounds.dims == ("channel", "bound")
    assert list(estimate.budget_bounds.coords["bound"].values) == ["lower", "upper"]
    np.testing.assert_array_equal(estimate.budget_bounds.sel(bound="lower"), 0.0)

    diagnostics = estimate.diagnostics
    assert set(diagnostics["status"].values) == {"interior"}
    assert diagnostics["monotone"].all()
    # The requirement holds at the bound, and only just.
    assert (diagnostics["probability_at_upper"] >= 0.9).all()
    np.testing.assert_allclose(diagnostics["marginal_return_quantile"], 1.0, atol=1e-4)
    assert (diagnostics["marginal_return_mean"] > 1.0).all()
    assert "historical_spend" not in diagnostics
    assert "reference_budget" not in diagnostics
    assert estimate.threshold_source == "user"
    assert estimate.total_budget is None

    curve = estimate.curve
    assert curve["probability"].dims == ("grid_point", "channel")
    assert curve.sizes["grid_point"] == 9
    np.testing.assert_array_equal(curve["budget"].isel(grid_point=-1), SEARCH_UPPER)
    # Denser towards the lower bound.
    assert (curve["budget"].diff("grid_point").diff("grid_point") > 0).all()
    # A concave response: the probability never rises along the grid.
    assert (curve["probability"].diff("grid_point") <= 0).all()
    # The decision statistic is the lower end of the central interval.
    assert (curve["marginal_return_quantile"] <= curve["marginal_return_upper"]).all()
    expected_mean = (
        _beta_draws().reshape(-1, 2).mean(axis=0)
        * LAM
        * np.exp(-LAM * curve["budget"].values)
    )
    # atol: far out on the curve the marginal return is ~1e-8, at rounding level.
    np.testing.assert_allclose(
        curve["marginal_return_mean"], expected_mean, rtol=1e-4, atol=1e-9
    )


def test_joint_probability_is_below_the_per_cell_probability(optimizer, estimate):
    """The channels' effects are drawn independently, so both hold together less often."""
    per_cell = estimate.diagnostics["probability_at_upper"].values
    assert estimate.joint_probability < per_cell.min()
    assert estimate.joint_probability == pytest.approx(per_cell.prod(), abs=0.05)

    nowhere = optimizer.estimate_budget_bounds(
        search_upper=SEARCH_UPPER, marginal_return_threshold=50.0
    )
    assert np.isnan(nowhere.joint_probability)


def test_mean_marginal_return_agrees_with_the_objective_gradient(optimizer, estimate):
    """The finite difference agrees with the optimizer's own automatic derivative."""
    plan = estimate.budget_bounds.sel(bound="upper", drop=True)
    gradient = optimizer.evaluate_plan(plan).utility_gradient["channel_data"]

    np.testing.assert_allclose(
        estimate.diagnostics["marginal_return_mean"],
        gradient / PERIODS,
        rtol=1e-6,
    )


def test_bounds_feed_the_optimizer_and_leave_budget_unspent(optimizer, estimate):
    total_budget = 1_000.0
    assert estimate.total_upper < total_budget

    result = optimizer.allocate_budget(
        total_budget=total_budget, budget_bounds=estimate.budget_bounds
    )

    # More spend always adds response here, so every cell sits at its upper bound.
    np.testing.assert_allclose(
        result.budgets, estimate.budget_bounds.sel(bound="upper"), rtol=1e-6
    )
    assert float(result.budgets.sum()) == pytest.approx(estimate.total_upper)


def test_budget_limit_constraint_spends_everything_when_bounds_leave_room(optimizer):
    """With room inside the bounds the inequality binds, as the default equality does."""
    bounds = {channel: (0.0, 1_000.0) for channel in CHANNELS}
    limited = optimizer.allocate_budget(total_budget=120.0, budget_bounds=bounds)
    default = _optimizer().allocate_budget(total_budget=120.0, budget_bounds=bounds)

    assert float(limited.budgets.sum()) == pytest.approx(120.0)
    np.testing.assert_allclose(limited.budgets, default.budgets, rtol=1e-4)


def test_budget_limit_constraint_definition(optimizer, estimate):
    constraint = build_budget_limit_constraint()
    assert constraint.key == "budget_limit"
    assert constraint.constraint_type == "ineq"
    assert constraint.scale == 1.0
    assert build_budget_limit_constraint(key="cap").key == "cap"

    plan = estimate.budget_bounds.sel(bound="upper", drop=True)
    residual = optimizer.evaluate_plan(plan, total_budget=1_000.0).constraint_residuals
    assert residual["budget_limit"]["constraint_type"] == "ineq"
    assert residual["budget_limit"]["value"] == pytest.approx(
        1_000.0 - estimate.total_upper
    )


def test_default_sum_constraint_is_infeasible_and_reported(estimate):
    with pytest.raises(ValueError, match="build_budget_limit_constraint"):
        estimate.require_feasible(total_budget=1_000.0)
    estimate.require_feasible(total_budget=1_000.0, spend_all=False)
    estimate.require_feasible(total_budget=estimate.total_upper)

    # What the solver reports for the same problem without the check.
    with (
        pytest.raises(MinimizeException),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore")
        _optimizer(constraints=[build_default_sum_constraint()]).allocate_budget(
            total_budget=1_000.0, budget_bounds=estimate.budget_bounds
        )


def test_lower_bounds_are_kept_and_checked(optimizer):
    lower = xr.DataArray([10.0, 20.0], dims="channel", coords={"channel": CHANNELS})
    estimate = optimizer.estimate_budget_bounds(
        marginal_return_threshold=THRESHOLD, search_upper=SEARCH_UPPER, lower=lower
    )

    np.testing.assert_array_equal(estimate.budget_bounds.sel(bound="lower"), lower)
    np.testing.assert_allclose(
        estimate.budget_bounds.sel(bound="upper"),
        _closed_form_bound(_beta_draws(), 1.0, 0.9),
        atol=ATOL,
    )
    assert estimate.total_lower == 30.0
    with pytest.raises(ValueError, match="lower bounds add up to 30"):
        estimate.require_feasible(total_budget=25.0, spend_all=False)


def test_search_limit_is_reported_not_passed_off_as_an_estimate(optimizer):
    with pytest.warns(UserWarning, match="still holds at search_upper for channel=b"):
        estimate = optimizer.estimate_budget_bounds(
            marginal_return_threshold=THRESHOLD, search_upper=60.0
        )

    assert estimate.diagnostics["status"].sel(channel="b").item() == "search_limit"
    assert estimate.budget_bounds.sel(bound="upper", channel="b").item() == 60.0
    assert estimate.diagnostics["status"].sel(channel="a").item() == "interior"


def test_requirement_never_met_gives_no_room_above_the_lower_bound(optimizer):
    # beta * lam at zero spend is about 4, far below the threshold.
    estimate = optimizer.estimate_budget_bounds(
        search_upper=SEARCH_UPPER, marginal_return_threshold=50.0
    )
    assert set(estimate.diagnostics["status"].values) == {"not_met"}
    np.testing.assert_array_equal(estimate.budget_bounds, 0.0)
    assert (estimate.diagnostics["probability_at_upper"] < 0.9).all()

    with pytest.warns(UserWarning, match="not met at the lower bound of channel=a"):
        kept = optimizer.estimate_budget_bounds(
            search_upper=SEARCH_UPPER, marginal_return_threshold=50.0, lower=25.0
        )
    np.testing.assert_array_equal(kept.budget_bounds, 25.0)


def test_fixed_cell_is_not_searched(optimizer):
    upper = xr.DataArray([40.0, 1_000.0], dims="channel", coords={"channel": CHANNELS})
    lower = xr.DataArray([40.0, 0.0], dims="channel", coords={"channel": CHANNELS})
    estimate = optimizer.estimate_budget_bounds(
        marginal_return_threshold=THRESHOLD, search_upper=upper, lower=lower
    )

    assert estimate.diagnostics["status"].sel(channel="a").item() == "fixed"
    assert list(estimate.budget_bounds.sel(channel="a").values) == [40.0, 40.0]
    assert estimate.diagnostics["status"].sel(channel="b").item() == "interior"


def test_uncertain_cell_gets_a_lower_bound():
    """The same typical effect with a wider posterior is trusted less far."""
    narrow = _beta_draws(sigma=0.1)
    wide = _beta_draws(sigma=0.8)

    bounds = [
        _optimizer(draws=draws)
        .estimate_budget_bounds(
            marginal_return_threshold=THRESHOLD, search_upper=SEARCH_UPPER
        )
        .budget_bounds.sel(bound="upper")
        .values
        for draws in (narrow, wide)
    ]
    assert (bounds[1] < bounds[0]).all()


def test_s_shaped_response_is_flagged_and_bounded_on_the_falling_side():
    optimizer = _optimizer("s_shaped")
    with pytest.warns(UserWarning, match="does not hold on one unbroken stretch"):
        estimate = optimizer.estimate_budget_bounds(
            marginal_return_threshold=THRESHOLD, search_upper=SEARCH_UPPER
        )

    assert not estimate.diagnostics["monotone"].any()
    assert set(estimate.diagnostics["status"].values) == {"interior"}
    # No marginal return at zero spend, so the requirement fails at the first grid point.
    assert (estimate.curve["probability"].isel(grid_point=0) == 0).all()

    # Marginal return of beta * x^2 / (h^2 + x^2) is beta * 2 h^2 x / (h^2 + x^2)^2,
    # which peaks at h / sqrt(3); the bound is its last crossing of the threshold.
    half = 1 / LAM
    reached = _reached_by(_beta_draws(), 0.9)
    expected = [
        brentq(
            lambda x, q=q, h=h: q * 2 * h**2 * x / (h**2 + x**2) ** 2 - 1.0,
            h / np.sqrt(3),
            SEARCH_UPPER,
        )
        for q, h in zip(reached, half, strict=True)
    ]
    np.testing.assert_allclose(
        estimate.budget_bounds.sel(bound="upper"), expected, atol=ATOL
    )


def test_coupled_cells_are_refused():
    with pytest.raises(ValueError, match="cells are not separable"):
        _optimizer("coupled").estimate_budget_bounds(
            marginal_return_threshold=THRESHOLD, search_upper=SEARCH_UPPER
        )


def test_objective_with_a_path_outside_the_cell_responses_is_refused():
    optimizer = _optimizer("mediated")
    with pytest.raises(ValueError, match="does not change by the sum of the cell"):
        optimizer.estimate_budget_bounds(
            marginal_return_threshold=THRESHOLD, search_upper=SEARCH_UPPER
        )

    # Opting out skips the check; the caller then owns the assumption.
    estimate = optimizer.estimate_budget_bounds(
        marginal_return_threshold=THRESHOLD,
        search_upper=SEARCH_UPPER,
        check_structure=False,
    )
    np.testing.assert_allclose(
        estimate.budget_bounds.sel(bound="upper"),
        _closed_form_bound(_beta_draws(), 1.0, 0.9),
        atol=ATOL,
    )


def test_budget_distribution_over_period_enters_the_marginal_return():
    """Front-loaded spend saturates sooner, so the same total is worth less at the margin."""
    weights = np.array([0.4, 0.3, 0.15, 0.1, 0.05])
    distribution = xr.DataArray(
        np.repeat(weights[:, None], 2, axis=1),
        dims=("date", "channel"),
        coords={"date": np.arange(PERIODS), "channel": CHANNELS},
    )
    estimate = _optimizer(
        budget_distribution_over_period=distribution
    ).estimate_budget_bounds(
        marginal_return_threshold=THRESHOLD, search_upper=SEARCH_UPPER
    )

    # Period t receives b * T * w_t, so the marginal return per unit of money is
    # q * lam * sum_t w_t * exp(-lam * b * T * w_t).
    reached = _reached_by(_beta_draws(), 0.9)
    expected = [
        brentq(
            lambda b, q=q, lam=lam: (
                q * lam * np.sum(weights * np.exp(-lam * b * PERIODS * weights)) - 1.0
            ),
            0.0,
            SEARCH_UPPER,
        )
        for q, lam in zip(reached, LAM, strict=True)
    ]
    np.testing.assert_allclose(
        estimate.budget_bounds.sel(bound="upper"), expected, atol=ATOL
    )
    uniform = _closed_form_bound(_beta_draws(), 1.0, 0.9)
    assert (estimate.budget_bounds.sel(bound="upper").values < uniform).all()


def test_cost_per_unit_and_channel_scales_keep_the_bound_in_money():
    """One unit costs 2 and the model sees spend / 4, so 8 of money is one model unit."""
    cost = xr.DataArray(
        np.full((PERIODS, 2), 2.0),
        dims=("date", "channel"),
        coords={"date": np.arange(PERIODS), "channel": CHANNELS},
    )
    estimate = _optimizer(
        cost_per_unit=cost, channel_scales=4.0
    ).estimate_budget_bounds(search_upper=4_000.0, marginal_return_threshold=0.1)

    lam = LAM / 8.0
    expected = np.log(_reached_by(_beta_draws(), 0.9) * lam / 0.1) / lam
    np.testing.assert_allclose(
        estimate.budget_bounds.sel(bound="upper"), expected, atol=ATOL
    )
    # The fitted channel data is in delivery units then, so no history is inferred.
    assert "historical_spend" not in estimate.diagnostics


def test_carryover_periods_count_towards_the_response():
    """A longer date axis changes nothing here: the cells' response has no carryover."""
    with pm.Model(coords={"channel": CHANNELS}) as model:
        model.add_coord("date", length=PERIODS + 3)
        x = pmd.Data(
            "channel_data", np.zeros((PERIODS + 3, 2)), dims=("date", "channel")
        )
        beta = pmd.HalfNormal("beta", 1.0, dims="channel")
        lam = ptx.as_xtensor(LAM, dims=("channel",))
        # Half of each period's effect lands one period later.
        effect = beta * (1 - ptx.math.exp(-lam * x))
        lagged = ptx.concat(
            [
                ptx.zeros_like(effect.isel(date=slice(0, 1))),
                effect.isel(date=slice(0, -1)),
            ],
            dim="date",
        )
        contribution = pmd.Deterministic(
            "channel_contribution_original_scale", 0.5 * effect + 0.5 * lagged
        )
        pmd.Deterministic("total_media_contribution_original_scale", contribution.sum())
    optimizer = BudgetOptimizer(
        model=model,
        idata=_posterior(_beta_draws()),
        num_periods=PERIODS,
        adstock_periods=3,
    )
    estimate = optimizer.estimate_budget_bounds(
        marginal_return_threshold=THRESHOLD, search_upper=SEARCH_UPPER
    )

    # The lagged half of the last decision period lands in the carryover periods and
    # is counted, so the bound is the one of the model without a lag.
    np.testing.assert_allclose(
        estimate.budget_bounds.sel(bound="upper"),
        _closed_form_bound(_beta_draws(), 1.0, 0.9),
        atol=ATOL,
    )


def test_history_flags_extrapolation_and_can_cap_the_search(optimizer):
    history = xr.DataArray([30.0, 500.0], dims="channel", coords={"channel": CHANNELS})

    with pytest.warns(UserWarning, match="bound of channel=a is above the largest"):
        estimate = optimizer.estimate_budget_bounds(
            marginal_return_threshold=THRESHOLD,
            search_upper=SEARCH_UPPER,
            historical_spend=history,
        )
    assert list(estimate.diagnostics["exceeds_history"].values) == [True, False]
    np.testing.assert_array_equal(estimate.diagnostics["historical_spend"], history)

    with pytest.warns(UserWarning, match="still holds at search_upper for channel=a"):
        capped = optimizer.estimate_budget_bounds(
            marginal_return_threshold=THRESHOLD,
            search_upper=SEARCH_UPPER,
            historical_spend=history,
            max_extrapolation=1.0,
        )
    assert capped.budget_bounds.sel(bound="upper", channel="a").item() == 30.0
    assert not capped.diagnostics["exceeds_history"].any()
    assert capped.budget_bounds.sel(bound="upper", channel="b").item() == pytest.approx(
        _closed_form_bound(_beta_draws(), 1.0, 0.9)[1], abs=ATOL
    )


def test_history_is_read_from_the_fitted_channel_data():
    fitted = xr.Dataset(
        {
            "channel_data": (
                ("date", "channel"),
                np.array([[10.0, 300.0], [30.0, 100.0], [20.0, 200.0]]),
            )
        },
        coords={"date": np.arange(3), "channel": CHANNELS},
    )
    optimizer = BudgetOptimizer(
        model=_model(),
        idata=_posterior(_beta_draws(), constant_data=fitted),
        num_periods=PERIODS,
    )
    with pytest.warns(UserWarning, match="above the largest per-period spend"):
        estimate = optimizer.estimate_budget_bounds(
            marginal_return_threshold=THRESHOLD, search_upper=SEARCH_UPPER
        )

    assert list(estimate.diagnostics["historical_spend"].values) == [30.0, 300.0]
    assert list(estimate.diagnostics["exceeds_history"].values) == [True, False]


def test_cells_outside_the_mask_are_left_alone():
    geos = ["north", "south"]
    with pm.Model(coords={"channel": CHANNELS, "geo": geos}) as model:
        model.add_coord("date", length=PERIODS)
        x = pmd.Data(
            "channel_data", np.zeros((PERIODS, 2, 2)), dims=("date", "geo", "channel")
        )
        beta = pmd.HalfNormal("beta", 1.0, dims="channel")
        lam = ptx.as_xtensor(LAM, dims=("channel",))
        # Dims in another order than the budget dims, as in the MMM.
        contribution = pmd.Deterministic(
            "channel_contribution_original_scale",
            (beta * (1 - ptx.math.exp(-lam * x))).transpose("date", "channel", "geo"),
        )
        pmd.Deterministic("total_media_contribution_original_scale", contribution.sum())
    mask = xr.DataArray(
        [[True, True], [False, True]],
        dims=("geo", "channel"),
        coords={"geo": geos, "channel": CHANNELS},
    )
    optimizer = BudgetOptimizer(
        model=model,
        idata=_posterior(_beta_draws()),
        num_periods=PERIODS,
        budgets_to_optimize=mask,
        constraints=[build_budget_limit_constraint()],
    )
    estimate = optimizer.estimate_budget_bounds(
        marginal_return_threshold=THRESHOLD, search_upper=SEARCH_UPPER
    )

    assert estimate.budget_bounds.dims == ("geo", "channel", "bound")
    status = estimate.diagnostics["status"]
    assert status.sel(geo="south", channel="a").item() == "not_optimized"
    assert (status.where(mask, "interior") == "interior").all()
    expected = _closed_form_bound(_beta_draws(), 1.0, 0.9)
    np.testing.assert_allclose(
        estimate.budget_bounds.sel(bound="upper", geo="north"), expected, atol=ATOL
    )
    assert estimate.budget_bounds.sel(
        bound="upper", geo="south", channel="b"
    ).item() == pytest.approx(expected[1], abs=ATOL)
    assert estimate.total_upper == pytest.approx(
        expected[0] + 2 * expected[1], abs=3 * ATOL
    )

    result = optimizer.allocate_budget(1_000.0, budget_bounds=estimate.budget_bounds)
    assert float(result.budgets.sum()) == pytest.approx(estimate.total_upper, rel=1e-6)
    assert result.budgets.sel(geo="south", channel="a").item() == 0.0


def test_compiled_response_is_reused_until_the_posterior_changes(optimizer):
    optimizer.estimate_budget_bounds(
        marginal_return_threshold=THRESHOLD, search_upper=SEARCH_UPPER
    )
    name = "channel_contribution_original_scale"
    compiled = optimizer._cell_response_functions[name]
    assert name in optimizer._cell_structure_checked

    optimizer.estimate_budget_bounds(
        marginal_return_threshold=THRESHOLD, search_upper=SEARCH_UPPER, probability=0.5
    )
    assert optimizer._cell_response_functions[name] is compiled

    copy = optimizer.model_copy()
    doubled = _beta_draws() * 2
    copy.set_posterior(_posterior(doubled))
    assert copy._cell_response_functions == {}
    assert copy._cell_structure_checked == set()
    np.testing.assert_allclose(
        copy.estimate_budget_bounds(
            marginal_return_threshold=THRESHOLD, search_upper=SEARCH_UPPER
        ).budget_bounds.sel(bound="upper"),
        _closed_form_bound(doubled, 1.0, 0.9),
        atol=ATOL,
    )


def test_function_and_method_agree(optimizer, estimate):
    direct = estimate_budget_bounds(
        optimizer, marginal_return_threshold=THRESHOLD, search_upper=SEARCH_UPPER
    )
    xr.testing.assert_identical(direct.budget_bounds, estimate.budget_bounds)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"probability": 0.0}, "probability must be strictly between 0 and 1"),
        ({"probability": 1.0}, "probability must be strictly between 0 and 1"),
        ({"marginal_return_threshold": np.inf}, "must be finite"),
        ({"grid_points": 1}, "grid_points must be at least 2"),
        ({"max_extrapolation": 0.0}, "max_extrapolation must be positive"),
        ({"max_extrapolation": 1.5}, "needs the historical spend"),
        ({"lower": -1.0}, "lower must be finite and nonnegative"),
        ({"search_upper": np.inf}, "search_upper must be finite"),
        ({"lower": 2_000.0}, "lower is above search_upper for channel=a; channel=b"),
        ({"cell_response_variable": "nope"}, "is not in the model"),
        (
            {"cell_response_variable": "total_media_contribution_original_scale"},
            "without the budget dims",
        ),
        (
            {"search_upper": xr.DataArray([1.0], dims="geo", coords={"geo": ["x"]})},
            "must be a scalar or a DataArray with dims",
        ),
    ],
)
def test_invalid_arguments_raise(optimizer, kwargs, match):
    with pytest.raises(ValueError, match=match):
        optimizer.estimate_budget_bounds(
            **{
                "search_upper": SEARCH_UPPER,
                "marginal_return_threshold": THRESHOLD,
                **kwargs,
            }
        )


def test_search_upper_must_be_labelled(optimizer):
    with pytest.raises(TypeError, match=r"scalar or an xarray\.DataArray"):
        optimizer.estimate_budget_bounds(
            marginal_return_threshold=THRESHOLD,
            search_upper=np.array([1_000.0, 1_000.0]),
        )


def test_unsupported_optimizers_are_refused():
    reference = xr.DataArray([50.0, 50.0], dims="channel", coords={"channel": CHANNELS})
    priced = _optimizer(
        price_response=PowerPriceResponse(
            elasticity=0.3, reference_spend=reference, assume_delivery_units=True
        )
    )
    with pytest.raises(NotImplementedError, match="price_response"):
        priced.estimate_budget_bounds(
            marginal_return_threshold=THRESHOLD, search_upper=SEARCH_UPPER
        )

    with pm.Model(coords={"channel": CHANNELS}) as model:
        model.add_coord("date", length=PERIODS)
        x = pmd.Data("channel_data", np.zeros((PERIODS, 2)), dims=("date", "channel"))
        depth = pmd.Data("depth", np.full(2, 0.1), dims="channel")
        beta = pmd.HalfNormal("beta", 1.0, dims="channel")
        contribution = pmd.Deterministic(
            "channel_contribution_original_scale", beta * x * (1 + depth)
        )
        pmd.Deterministic("total_media_contribution_original_scale", contribution.sum())
    with_lever = BudgetOptimizer(
        model=model,
        idata=_posterior(_beta_draws()),
        num_periods=PERIODS,
        optimizable_vars={"depth": [(0.0, 0.5), (0.0, 0.5)]},
    )
    with pytest.raises(NotImplementedError, match="media budgets alone"):
        with_lever.estimate_budget_bounds(
            marginal_return_threshold=THRESHOLD, search_upper=SEARCH_UPPER
        )


# --- The shadow price -------------------------------------------------------------
#
# With mean response T * E[beta_c] * (1 - exp(-lam_c * b_c)), the expected-response
# optimum over sum(b) = B has E[beta_c] * lam_c * exp(-lam_c * b_c) = lambda for every
# interior cell, which gives lambda and the allocation in closed form.
TOTAL_BUDGET = 300.0


def _mean_beta(draws=None) -> np.ndarray:
    draws = _beta_draws() if draws is None else draws
    return draws.reshape(-1, draws.shape[-1]).mean(axis=0)


def _closed_form_shadow_price(total_budget: float) -> tuple[float, np.ndarray]:
    scale = _mean_beta() * LAM
    log_price = (np.sum(np.log(scale) / LAM) - total_budget) / np.sum(1 / LAM)
    price = float(np.exp(log_price))
    return price, np.log(scale / price) / LAM


@pytest.fixture(scope="module")
def priced(optimizer) -> BudgetBoundsEstimate:
    return optimizer.estimate_budget_bounds(TOTAL_BUDGET)


def test_shadow_price_matches_closed_form(priced):
    price, allocation = _closed_form_shadow_price(TOTAL_BUDGET)
    assert allocation.min() > 0  # both cells interior

    assert priced.threshold_source == "shadow_price"
    assert priced.total_budget == TOTAL_BUDGET
    np.testing.assert_allclose(priced.marginal_return_threshold, price, rtol=1e-5)
    diagnostics = priced.diagnostics
    np.testing.assert_allclose(diagnostics["reference_budget"], allocation, rtol=1e-4)
    # KKT: every interior cell's mean marginal return equals the shadow price.
    np.testing.assert_allclose(
        diagnostics["reference_marginal_return"], price, rtol=1e-4
    )
    # search_upper defaults to the total budget.
    np.testing.assert_array_equal(
        priced.curve["budget"].isel(grid_point=-1), TOTAL_BUDGET
    )


def test_shadow_price_is_the_derivative_of_the_optimal_response(optimizer, priced):
    """Envelope theorem: re-optimizing at B +/- d moves the optimum by lambda per unit."""

    def best(total_budget: float) -> float:
        box = xr.DataArray(
            [[0.0, total_budget]] * 2,
            dims=("channel", "bound"),
            coords={"channel": CHANNELS, "bound": ["lower", "upper"]},
        )
        plan = optimizer.allocate_budget(total_budget, budget_bounds=box).budgets
        return float(optimizer.evaluate_response_distribution(plan).mean())

    d = 1.0
    derivative = (best(TOTAL_BUDGET + d) - best(TOTAL_BUDGET - d)) / (2 * d * PERIODS)
    np.testing.assert_allclose(priced.marginal_return_threshold, derivative, rtol=1e-4)


def test_bounds_under_the_shadow_price_match_closed_form(priced):
    expected = _closed_form_bound(
        _beta_draws(), priced.marginal_return_threshold, priced.probability
    )
    upper = priced.budget_bounds.sel(bound="upper", channel=CHANNELS).values
    np.testing.assert_allclose(upper, expected, atol=ATOL)
    # A conservative q bounds every cell below its expected-response allocation.
    assert (upper < priced.diagnostics["reference_budget"].values).all()


def test_shadow_price_is_the_same_under_either_budget_constraint(priced):
    spend_all = _optimizer().estimate_budget_bounds(TOTAL_BUDGET)
    np.testing.assert_allclose(
        spend_all.marginal_return_threshold, priced.marginal_return_threshold, rtol=1e-6
    )
    xr.testing.assert_allclose(spend_all.budget_bounds, priced.budget_bounds)


def test_shadow_price_with_a_cell_held_at_its_bound(optimizer):
    """A binding box: lambda comes from the free cell, not from an average of both."""
    cap = xr.DataArray(
        [50.0, TOTAL_BUDGET], dims="channel", coords={"channel": CHANNELS}
    )
    with pytest.warns(UserWarning, match="still holds at search_upper for channel=a"):
        estimate = optimizer.estimate_budget_bounds(TOTAL_BUDGET, search_upper=cap)

    expected = _mean_beta()[1] * LAM[1] * np.exp(-LAM[1] * (TOTAL_BUDGET - 50.0))
    np.testing.assert_allclose(estimate.marginal_return_threshold, expected, rtol=1e-4)
    reference = estimate.diagnostics["reference_marginal_return"]
    # The capped cell would still pay more than lambda: KKT at an upper bound.
    assert reference.sel(channel="a") > 1.5 * estimate.marginal_return_threshold
    np.testing.assert_allclose(reference.sel(channel="b"), expected, rtol=1e-4)


def test_shadow_price_falls_as_the_budget_grows(optimizer):
    prices = [
        optimizer.estimate_budget_bounds(budget).marginal_return_threshold
        for budget in (150.0, 300.0, 600.0)
    ]
    assert prices[0] > prices[1] > prices[2] > 0
    for budget, price in zip((150.0, 300.0, 600.0), prices, strict=True):
        np.testing.assert_allclose(
            price, _closed_form_shadow_price(budget)[0], rtol=1e-4
        )


def test_summarize_allocation(optimizer, priced):
    plan = optimizer.allocate_budget(
        TOTAL_BUDGET, budget_bounds=priced.budget_bounds
    ).budgets
    summary = summarize_allocation(optimizer, plan, priced)

    budgets = summary["budget"].sel(channel=CHANNELS).values
    np.testing.assert_allclose(
        budgets, priced.budget_bounds.sel(bound="upper", channel=CHANNELS), atol=1e-3
    )
    np.testing.assert_allclose(
        summary["marginal_return_mean"],
        _mean_beta() * LAM * np.exp(-LAM * budgets),
        rtol=1e-4,
    )
    np.testing.assert_allclose(summary["probability_meets_threshold"], 0.9, atol=0.02)
    np.testing.assert_allclose(
        summary["expected_response"],
        PERIODS * _mean_beta() * (1 - np.exp(-LAM * budgets)),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        float(summary["unallocated_budget"]), TOTAL_BUDGET - budgets.sum(), rtol=1e-9
    )
    assert float(summary["unallocated_budget"]) > 0
    np.testing.assert_allclose(
        float(summary["total_expected_response"]),
        float(summary["expected_response"].sum()),
        rtol=1e-9,
    )
    assert (
        float(summary["marginal_return_threshold"]) == priced.marginal_return_threshold
    )


def test_summarize_allocation_without_a_budget_leaves_unallocated_unknown(
    optimizer, estimate
):
    plan = optimizer.allocate_budget(
        SEARCH_UPPER, budget_bounds=estimate.budget_bounds
    ).budgets
    summary = summarize_allocation(optimizer, plan, estimate)
    assert np.isnan(float(summary["unallocated_budget"]))


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({}, "Pass total_budget, from which the shadow price is derived"),
        ({"total_budget": 0.0}, "total_budget must be finite and positive"),
        ({"total_budget": np.inf}, "total_budget must be finite and positive"),
        ({"marginal_return_threshold": 1.0}, "Pass search_upper, or total_budget"),
        (
            {"total_budget": TOTAL_BUDGET, "lower": 200.0},
            "The lower bounds add up to 400",
        ),
    ],
)
def test_shadow_price_arguments_are_checked(optimizer, kwargs, match):
    with pytest.raises(ValueError, match=match):
        optimizer.estimate_budget_bounds(**kwargs)


def test_shadow_price_needs_one_total_spend_constraint():
    both = _optimizer(
        constraints=[build_default_sum_constraint(), build_budget_limit_constraint()]
    )
    with pytest.raises(ValueError, match="exactly one constraint on the total spend"):
        both.estimate_budget_bounds(TOTAL_BUDGET)


def test_shadow_price_needs_the_expected_response_utility():
    def scaled_response(samples, budgets):
        return 2 * average_response(samples, budgets)

    other = _optimizer(
        utility_function=scaled_response,
        constraints=[build_budget_limit_constraint()],
    )
    with pytest.raises(NotImplementedError, match="expected-response objective"):
        other.estimate_budget_bounds(TOTAL_BUDGET)
    # A benchmark passed in still works with any utility.
    estimate = other.estimate_budget_bounds(
        TOTAL_BUDGET, marginal_return_threshold=THRESHOLD
    )
    assert estimate.threshold_source == "user"
    assert estimate.total_budget == TOTAL_BUDGET


def test_search_box_smaller_than_the_budget():
    """Spend-all cannot be met; a budget limit then has a zero shadow price."""
    with pytest.raises(ValueError, match="The search box holds at most 200"):
        _optimizer().estimate_budget_bounds(TOTAL_BUDGET, search_upper=100.0)

    limited = _optimizer(constraints=[build_budget_limit_constraint()])
    with pytest.warns(UserWarning, match="search_upper binds before the budget does"):
        estimate = limited.estimate_budget_bounds(TOTAL_BUDGET, search_upper=100.0)
    assert abs(estimate.marginal_return_threshold) < 1e-6
    np.testing.assert_allclose(estimate.diagnostics["reference_budget"], 100.0)
    np.testing.assert_allclose(estimate.budget_bounds.sel(bound="upper"), 100.0)


def test_history_cap_lowers_bounds_without_changing_the_shadow_price(optimizer, priced):
    history = xr.DataArray([30.0, 300.0], dims="channel", coords={"channel": CHANNELS})
    with pytest.warns(UserWarning):
        capped = optimizer.estimate_budget_bounds(
            TOTAL_BUDGET, historical_spend=history, max_extrapolation=1.0
        )
    assert capped.marginal_return_threshold == pytest.approx(
        priced.marginal_return_threshold, rel=1e-9
    )
    xr.testing.assert_allclose(
        capped.diagnostics["reference_budget"], priced.diagnostics["reference_budget"]
    )
    upper = capped.budget_bounds.sel(bound="upper")
    expected = np.minimum(
        priced.budget_bounds.sel(bound="upper").values, history.values
    )
    np.testing.assert_allclose(upper, expected, atol=ATOL)
