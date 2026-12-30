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
r"""Posterior-based upper bounds for the budget optimizer.

Overview
--------

:meth:`BudgetOptimizer.allocate_budget <pymc_marketing.mmm.budget_optimizer.BudgetOptimizer.allocate_budget>`
takes a box of lower and upper budgets per cell (a channel, or a channel in a geo)
and, by default, spends the whole budget. :func:`estimate_budget_bounds` derives the
upper side of that box from the fitted posterior: for every cell it finds the
largest per-period budget at which the marginal return still reaches a benchmark
with a required posterior probability. With
:func:`~pymc_marketing.mmm.constraints.build_budget_limit_constraint`, the total
budget then becomes a ceiling rather than a target.

For cell :math:`c` with per-period budget :math:`b`, let :math:`R_c^{(s)}(b)` be
the cell's response over the whole window, carryover included, under posterior
draw :math:`s`. A budget of :math:`b` per period spends :math:`T b` over the
:math:`T` decision periods, so the marginal return of draw :math:`s` is

.. math::

    m_c^{(s)}(b) = \frac{1}{T} \frac{\partial R_c^{(s)}(b)}{\partial b},

in response units per unit of money.

The benchmark: the shadow price
-------------------------------

By default the benchmark :math:`\lambda` is derived from the model and the budget
:math:`B`, not chosen by the user. It is the shadow price of the expected-response
allocation problem

.. math::

    \max_b \; \mathbb{E}\left[R(b)\right]
    \quad \text{subject to} \quad \sum_c b_c = B, \quad L_c \le b_c \le U_c,

that is, the expected response that one more unit of budget would buy at the
optimum, per unit of money. It is read from the Lagrange multiplier of the budget
constraint that the optimizer already solves for, so no other solver is involved.
For independent concave responses, every cell strictly inside its box has
:math:`\mathbb{E}[m_c(b_c^*)] = \lambda`; a cell held at a bound has a marginal
return above (upper bound) or below (lower bound) it, and the multiplier accounts
for that. :math:`\lambda` changes with the budget, the model, the cells and the
window.

The bound
---------

The estimated upper bound is the largest :math:`b` in the search interval with

.. math::

    \Pr\left(m_c(b) \ge \lambda \mid \text{data}\right)
    \approx \frac{1}{S} \sum_s \mathbb{1}\left[m_c^{(s)}(b) \ge \lambda\right] \ge q.

The expected-response optimum asks the mean marginal return to reach
:math:`\lambda`; the bound asks a share :math:`q` of the draws to reach it, so a
cell whose marginal return is uncertain stops earlier. A known threshold, such as
break-even, can be passed instead of :math:`\lambda`.

The derivative is a central finite difference of the response the optimizer
already conditions on the posterior, evaluated for all cells in one call. No
model is refitted and no observation noise is drawn.

Limitations
-----------

- :math:`\lambda` is an opportunity cost within the budget, not a break-even
  point: it says what the last unit of this budget buys, not whether that is
  profitable. Profit needs the value of a unit of response, which the model does
  not know.
- :math:`q` is a risk preference chosen by the user, not something the data
  determine.
- The posterior captures parameter uncertainty under the model. It does not cover
  misspecification, and above the spend the model was fitted on the saturation
  curve is extrapolated, so ``historical_spend`` is reported and can cap the
  search.
- Spending less than the budget keeps most of the response for less money; it is
  not by itself a statement that the money is better used elsewhere.

Assumptions
-----------

- **Separable cells.** Perturbing all cells at once gives each cell's own
  derivative only when a cell's response depends on its own budget alone. This is
  checked numerically and refused otherwise.
- **The objective is the sum of the cell responses.** A response that also
  travels through a mediator or an interaction is checked for and refused.
- **Nonincreasing marginal return.** The binary search needs it. A grid scan over the
  search interval comes first, so a marginal return that rises before it falls
  (an S-shaped saturation) is located and reported instead of being assumed away.
- **Per-cell probability.** ``probability`` holds for each cell on its own. It is
  not a joint statement about all cells; ``joint_probability`` reports the joint
  one.
- **The shadow price is local.** With a response that is not concave, the
  optimizer may stop at a local optimum, and :math:`\lambda` is the shadow price
  there.

Quickstart
----------

.. code-block:: python

    from pymc_marketing.mmm.budget_bounds import summarize_allocation
    from pymc_marketing.mmm.constraints import build_budget_limit_constraint

    optimizer = mmm.budget_optimizer(
        start_date="2025-01-06",
        end_date="2025-03-31",
        # Allow money to stay unspent when the bounds add up to less than the budget.
        constraints=[build_budget_limit_constraint()],
    )
    estimate = optimizer.estimate_budget_bounds(total_budget=4_000, probability=0.9)
    result = optimizer.allocate_budget(
        total_budget=4_000,
        budget_bounds=estimate.budget_bounds,
    )
    summary = summarize_allocation(optimizer, result.budgets, estimate)
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import numpy as np
import xarray as xr
from pytensor import function
from xarray import DataArray

from pymc_marketing.mmm.optimization_variables import align_to_model_coords
from pymc_marketing.mmm.spend_reach import _PKG_PREFIX
from pymc_marketing.mmm.utility import average_response
from pymc_marketing.names.mmm import Var

if TYPE_CHECKING:
    from pymc_marketing.mmm.budget_optimizer import BudgetOptimizer

__all__ = ["BudgetBoundsEstimate", "estimate_budget_bounds", "summarize_allocation"]

_BOUND_DIM = "bound"
_GRID_DIM = "grid_point"
_SAMPLE_DIM = "sample"

STATUS_INTERIOR = "interior"
STATUS_SEARCH_LIMIT = "search_limit"
STATUS_NOT_MET = "not_met"
STATUS_FIXED = "fixed"
STATUS_NOT_OPTIMIZED = "not_optimized"

SOURCE_SHADOW_PRICE = "shadow_price"
SOURCE_USER = "user"


@dataclass(frozen=True)
class BudgetBoundsEstimate:
    """Budget bounds estimated from the posterior, with their diagnostics.

    Attributes
    ----------
    budget_bounds : xarray.DataArray
        Lower and upper per-period budgets with dims ``(*budget_dims, "bound")``,
        ready for ``allocate_budget(budget_bounds=...)``. The lower bounds are the
        ones passed in; the upper bounds are estimated.
    diagnostics : xarray.Dataset
        One value per cell, over the budget dims:

        - ``status``: ``"interior"`` (the requirement stops holding inside the
          search interval), ``"search_limit"`` (it still holds at
          ``search_upper``, so the bound is the search limit and not a posterior
          estimate), ``"not_met"`` (it holds nowhere on the grid, so the upper
          bound is the lower bound), ``"fixed"`` (the lower bound equals the
          search limit) or ``"not_optimized"`` (the cell is outside the
          optimizer's mask).
        - ``probability_at_upper``: posterior probability that the marginal
          return reaches the threshold at the estimated upper bound.
        - ``marginal_return_mean`` and ``marginal_return_quantile``: posterior
          mean of the marginal return at the upper bound, and the largest value it
          reaches in at least ``probability`` of the draws there (its
          ``1 - probability`` quantile), which is the threshold for an
          ``"interior"`` cell.
        - ``monotone``: whether the requirement held on one unbroken stretch of
          the grid starting at the lower bound.
        - ``historical_spend`` and ``exceeds_history``: the largest per-period
          spend the model was fitted on, and whether the upper bound is above it.
          Missing when no history is available.
        - ``reference_budget`` and ``reference_marginal_return``: the
          expected-response allocation the shadow price was read from, and the
          posterior mean of each cell's marginal return there. Equal to the shadow
          price for a cell strictly inside its box. Missing when the threshold was
          passed in.
    curve : xarray.Dataset
        The grid scan over ``("grid_point", *budget_dims)``: ``budget``,
        ``probability``, and the marginal return's posterior mean
        (``marginal_return_mean``), its ``1 - probability`` quantile
        (``marginal_return_quantile``, the statistic compared with the threshold)
        and its ``probability`` quantile (``marginal_return_upper``).
    marginal_return_threshold : float
        The benchmark the marginal return is compared with: the shadow price, or
        the threshold passed in.
    probability : float
        The required posterior probability.
    joint_probability : float
        Posterior probability that the marginal return reaches the threshold in all
        cells at once, with every cell at its upper bound. Taken over the cells
        whose own requirement holds there (status ``"interior"`` or
        ``"search_limit"``); ``nan`` when there is none. It is at most the smallest
        ``probability_at_upper`` and shows how far the per-cell requirement is from
        a joint one.
    threshold_source : str
        ``"shadow_price"`` when the threshold was derived from ``total_budget``,
        ``"user"`` when it was passed in.
    total_budget : float or None
        The per-period budget the shadow price was derived from, or the one passed
        in; ``None`` when none was.
    cell_response_variable : str
        The model variable the marginal returns were taken from.
    """

    budget_bounds: DataArray
    diagnostics: xr.Dataset
    curve: xr.Dataset
    marginal_return_threshold: float
    probability: float
    joint_probability: float
    threshold_source: str = SOURCE_USER
    total_budget: float | None = None
    cell_response_variable: str = Var.CHANNEL_CONTRIBUTION_ORIGINAL_SCALE

    @property
    def total_lower(self) -> float:
        """Sum of the lower bounds over the optimized cells, per period."""
        return self._total("lower")

    @property
    def total_upper(self) -> float:
        """Sum of the upper bounds over the optimized cells, per period."""
        return self._total("upper")

    def _total(self, bound: str) -> float:
        optimized = self.diagnostics["status"] != STATUS_NOT_OPTIMIZED
        return float(
            self.budget_bounds.sel({_BOUND_DIM: bound}).where(optimized, 0.0).sum()
        )

    def require_feasible(self, total_budget: float, *, spend_all: bool = True) -> None:
        """Raise when no allocation of ``total_budget`` fits inside the bounds.

        Parameters
        ----------
        total_budget : float
            The per-period budget that will be passed to ``allocate_budget``.
        spend_all : bool, optional
            ``True`` (default) for the optimizer's default constraint, under which
            the budgets must add up to ``total_budget``. ``False`` when the
            optimizer was built with
            :func:`~pymc_marketing.mmm.constraints.build_budget_limit_constraint`,
            under which they may add up to less.

        Raises
        ------
        ValueError
            If the lower bounds add up to more than ``total_budget``, or if
            ``spend_all`` is set and the upper bounds add up to less than it.
        """
        slack = 1e-9 * max(abs(total_budget), 1.0)
        if self.total_lower > total_budget + slack:
            raise ValueError(
                f"The lower bounds add up to {self.total_lower:,.6g} per period, more "
                f"than total_budget={total_budget:,.6g}. No allocation can meet both; "
                "lower the minimum spends or raise the budget."
            )
        if spend_all and self.total_upper < total_budget - slack:
            raise ValueError(
                f"The estimated upper bounds add up to {self.total_upper:,.6g} per "
                f"period, less than total_budget={total_budget:,.6g}, so the default "
                "constraint that the budgets sum to total_budget cannot be met. Build "
                "the optimizer with constraints=[build_budget_limit_constraint()] to "
                "let the remaining budget stay unspent, or relax "
                "marginal_return_threshold or probability."
            )


def _mask(optimizer: BudgetOptimizer) -> np.ndarray:
    """Boolean array over the budget dims marking the optimized cells."""
    mask = optimizer.budgets_to_optimize
    if mask is None:  # pragma: no cover - the optimizer resolves it at construction
        raise ValueError("The optimizer has no budgets_to_optimize mask.")
    return mask.values


def _cell_response_function(
    optimizer: BudgetOptimizer, name: str
) -> Callable[[np.ndarray], np.ndarray]:
    """Compile, once per optimizer, the per-draw response of every optimized cell.

    The function maps the flat decision vector to an array of shape
    ``(n_samples, n_optimized_cells)``: ``name`` summed over every dim except the
    draws and the budget dims, with the cells in flat decision-vector order.
    """
    cache = optimizer._cell_response_functions
    if name not in cache:
        if name not in optimizer._pymc_model.named_vars:
            hint = (
                " For an MMM, call "
                "`mmm.add_original_scale_contribution_variable(['channel_contribution'])` "
                "before building the optimizer."
                if name == Var.CHANNEL_CONTRIBUTION_ORIGINAL_SCALE
                else ""
            )
            raise ValueError(
                f"cell_response_variable={name!r} is not in the model. Pass the name "
                "of a variable that holds each budget cell's own response, with the "
                f"budget dims {tuple(optimizer._budget_dims)}.{hint}"
            )
        graph = optimizer.extract_response_distribution(name)
        dims = tuple(graph.type.dims)
        missing = [dim for dim in optimizer._budget_dims if dim not in dims]
        if missing:
            raise ValueError(
                f"cell_response_variable={name!r} has dims {dims}, without the budget "
                f"dims {missing}. It has to resolve the response by budget cell."
            )
        keep = (_SAMPLE_DIM, *optimizer._budget_dims)
        extra = [dim for dim in dims if dim not in keep]
        if extra:
            graph = graph.sum(dim=extra)
        cells = graph.transpose(*keep).values
        cells = cells.reshape((cells.shape[0], -1))
        optimized = np.flatnonzero(_mask(optimizer).ravel())
        compiled = function(
            [optimizer._budgets_flat],
            cells[:, optimized],
            **{"on_unused_input": "ignore", **(optimizer.compile_kwargs or {})},
        )
        compiled.trust_input = True
        cache[name] = compiled
    return cache[name]


def _flat_cells(
    optimizer: BudgetOptimizer, value: float | DataArray, label: str
) -> np.ndarray:
    """Return a scalar or a labelled array as one value per optimized cell, in flat order."""
    mask = _mask(optimizer)
    if isinstance(value, DataArray):
        if set(value.dims) != set(optimizer._budget_dims):
            raise ValueError(
                f"{label} must be a scalar or a DataArray with dims "
                f"{tuple(optimizer._budget_dims)}, got dims {value.dims}."
            )
        full = (
            align_to_model_coords(value, optimizer._budget_coords, label=label)
            .transpose(*optimizer._budget_dims)
            .values
        )
    elif np.ndim(value) == 0:
        full = np.full(optimizer._budget_shape, float(value))
    else:
        raise TypeError(
            f"{label} must be a scalar or an xarray.DataArray over the budget dims, "
            f"got {type(value).__name__}."
        )
    return np.asarray(full, dtype=float)[mask]


def _historical_spend(
    optimizer: BudgetOptimizer, historical_spend: DataArray | None
) -> np.ndarray | None:
    """Largest per-period spend per optimized cell, or ``None`` when it is not known."""
    if historical_spend is not None:
        return _flat_cells(optimizer, historical_spend, "historical_spend")
    if optimizer.cost_per_unit is not None:
        # The fitted channel data is then in delivery units, not in money.
        return None
    try:
        fitted = optimizer.idata["constant_data"][optimizer.channel_data_var]
    except KeyError:
        return None
    if set(fitted.dims) != {optimizer.date_dim, *optimizer._budget_dims}:
        return None
    try:
        return _flat_cells(
            optimizer, fitted.max(optimizer.date_dim), "historical_spend"
        )
    except ValueError:
        return None


def _describe(optimizer: BudgetOptimizer, cells: np.ndarray) -> str:
    """Name the optimized cells selected by a boolean array, for a message."""
    labels = [
        ", ".join(
            f"{dim}={optimizer._budget_coords[dim][index]}"
            for dim, index in zip(optimizer._budget_dims, position, strict=True)
        )
        for position in np.argwhere(_mask(optimizer))
    ]
    return "; ".join(
        label for label, chosen in zip(labels, cells, strict=True) if chosen
    )


def _check_structure(
    optimizer: BudgetOptimizer,
    response: Callable[[np.ndarray], np.ndarray],
    cell_response_variable: str,
    low: np.ndarray,
    high: np.ndarray,
    rtol: float,
) -> None:
    """Refuse a model whose cells are not separable or whose objective they do not add up to."""
    span = high - low
    reference = low + 0.25 * span
    step = 0.5 * span
    base = response(_as_input(optimizer, reference))
    scale = max(float(np.abs(base).max()), 1.0)
    n_cells = low.size

    # Cells i and j differ in some bit of their index, so over the bit masks and
    # their complements every ordered pair has a probe moving j and holding i.
    index = np.arange(n_cells)
    coupled = np.zeros(n_cells, dtype=bool)
    for bit in range(max(int(np.ceil(np.log2(max(n_cells, 1)))), 0)):
        for moved in ((index >> bit) & 1 == 1, (index >> bit) & 1 == 0):
            if not moved.any() or moved.all():
                continue
            probe = response(_as_input(optimizer, reference + step * moved))
            drift = np.abs(probe - base).max(axis=0)
            coupled |= ~moved & (drift > rtol * scale)
    if coupled.any():
        raise ValueError(
            f"The response of {_describe(optimizer, coupled)} in "
            f"{cell_response_variable!r} changes when other cells' budgets change, so "
            "the cells are not separable and a bound cannot be estimated for each "
            "cell on its own. Set the bounds of such a model by hand."
        )

    if optimizer.response_variable == cell_response_variable:
        return
    moved_all = reference + step
    from_cells = (response(_as_input(optimizer, moved_all)) - base).sum(axis=1)
    totals = [
        optimizer.evaluate_response_distribution(_as_plan(optimizer, x))
        for x in (reference, moved_all)
    ]
    from_objective = (totals[1] - totals[0]).transpose(_SAMPLE_DIM, ...).values
    from_objective = from_objective.reshape((from_objective.shape[0], -1)).sum(axis=1)
    tolerance = rtol * max(float(np.abs(from_objective).max()), scale)
    if np.abs(from_objective - from_cells).max() > tolerance:
        raise ValueError(
            f"The optimizer's response_variable {optimizer.response_variable!r} does "
            f"not change by the sum of the cell responses in {cell_response_variable!r} "
            "when the budgets change. Part of the response reaches it another way, "
            "for example through a mediator, an interaction or a mu_effect, so "
            "bounds estimated from the cell responses would ignore that part. Pass a "
            "cell_response_variable that carries the whole response of each cell, or "
            "set the bounds of this model by hand."
        )


def _as_input(optimizer: BudgetOptimizer, values: np.ndarray) -> np.ndarray:
    """Cast one value per optimized cell to the compiled input's dtype."""
    return np.ascontiguousarray(values, dtype=optimizer._budgets_flat.type.dtype)


def _as_plan(optimizer: BudgetOptimizer, values: np.ndarray) -> DataArray:
    """Scatter one value per optimized cell into a labelled plan over the budget dims."""
    return _scatter(optimizer, values, fill=0.0)


def _scatter(
    optimizer: BudgetOptimizer, values: np.ndarray, fill: float | bool | str
) -> DataArray:
    """Scatter values in flat order into the budget dims, ``fill`` outside the mask."""
    full = np.full(optimizer._budget_shape, fill, dtype=np.asarray(values).dtype)
    full[_mask(optimizer)] = values
    return DataArray(
        full, dims=optimizer._budget_dims, coords=dict(optimizer._budget_coords)
    )


def _as_bounds(
    optimizer: BudgetOptimizer, low: np.ndarray, high: np.ndarray
) -> DataArray:
    """Stack per-cell lower and upper budgets into ``(*budget_dims, "bound")``."""
    values = np.stack(
        [_scatter(optimizer, low, 0.0).values, _scatter(optimizer, high, 0.0).values],
        axis=-1,
    )
    return DataArray(
        values,
        dims=(*optimizer._budget_dims, _BOUND_DIM),
        coords={**optimizer._budget_coords, _BOUND_DIM: ["lower", "upper"]},
    )


def _marginal_return(
    optimizer: BudgetOptimizer,
    response: Callable[[np.ndarray], np.ndarray],
    budgets: np.ndarray,
    step: np.ndarray | float,
    name: str,
) -> np.ndarray:
    """Per-draw marginal return of every cell at ``budgets``, by central difference.

    A step that would cross zero is shifted up, which makes it one-sided at a zero
    budget. Returns shape ``(n_samples, n_optimized_cells)``, per unit of money.
    """
    below = np.maximum(budgets - np.asarray(step) / 2, 0.0)
    above = below + step
    difference = response(_as_input(optimizer, above)) - response(
        _as_input(optimizer, below)
    )
    if not np.all(np.isfinite(difference)):
        raise ValueError(
            f"{name!r} is not finite at the budgets being searched, so its "
            "marginal return cannot be estimated."
        )
    return difference / (step * optimizer.num_periods)


def _shadow_price(
    optimizer: BudgetOptimizer, total_budget: float, low: np.ndarray, high: np.ndarray
) -> tuple[float, np.ndarray]:
    """Shadow price of the budget in the expected-response allocation, and that allocation.

    Solves ``allocate_budget(total_budget)`` over the box ``[low, high]`` with the
    optimizer's own constraints and reads the Lagrange multiplier of the
    constraint on the total spend: the one whose gradient is ``+1`` or ``-1`` in
    every budget, such as the default sum constraint or the budget limit. Under a
    budget limit that the box keeps from binding, the multiplier is zero.
    """
    if optimizer.utility_function is not average_response:
        raise NotImplementedError(
            "The shadow price is defined for the expected-response objective, and "
            "this optimizer maximizes another utility. Pass marginal_return_threshold "
            "explicitly, or derive it from an optimizer with the default utility."
        )
    # SciPy reports the multipliers of the equality constraints first, then the
    # inequalities, each in the order given. The total spend is linear, so its
    # gradient can be read anywhere.
    compiled = optimizer._compiled_constraints
    ordered = [c for c in compiled if c["type"] == "eq"] + [
        c for c in compiled if c["type"] != "eq"
    ]
    point = _as_input(optimizer, high)
    budget_constraints = []
    for position, constraint in enumerate(ordered):
        gradient = np.asarray(constraint["jac"](point), dtype=float).ravel()
        if gradient.size == point.size and np.allclose(np.abs(gradient), 1.0):
            if np.allclose(gradient, gradient[0]):
                budget_constraints.append((position, float(gradient[0]), constraint))
    if len(budget_constraints) != 1:
        raise ValueError(
            "The shadow price needs exactly one constraint on the total spend, such "
            "as the default sum constraint or build_budget_limit_constraint(); this "
            f"optimizer has {len(budget_constraints)}. Pass marginal_return_threshold."
        )
    position, direction, constraint = budget_constraints[0]
    capacity = float(high.sum())
    if constraint["type"] == "eq" and capacity < total_budget:
        raise ValueError(
            f"The search box holds at most {capacity:,.6g} per period, less than "
            f"total_budget={total_budget:,.6g}, and this optimizer must spend all of "
            "it. Raise search_upper or max_extrapolation, or build the optimizer with "
            "constraints=[build_budget_limit_constraint()] to let the rest stay "
            "unspent."
        )
    result = optimizer.allocate_budget(
        total_budget, budget_bounds=_as_bounds(optimizer, low, high)
    )
    scipy_result = result.scipy_result
    if "multipliers" not in scipy_result:  # pragma: no cover - SciPy < 1.16
        raise RuntimeError(
            "The shadow price needs the Lagrange multipliers that SciPy reports from "
            "version 1.16. Upgrade SciPy or pass marginal_return_threshold."
        )
    multiplier = float(np.ravel(scipy_result.multipliers)[position])
    # The objective is minus the expected response over the window, per unit of the
    # per-period budget. Spending one more unit moves the constraint by `direction`.
    shadow_price = -multiplier * direction / optimizer.num_periods
    return shadow_price, _flat_cells(optimizer, result.budgets, "reference budget")


def estimate_budget_bounds(
    optimizer: BudgetOptimizer,
    total_budget: float | None = None,
    *,
    probability: float = 0.9,
    marginal_return_threshold: float | None = None,
    search_upper: float | DataArray | None = None,
    lower: float | DataArray = 0.0,
    cell_response_variable: str | None = None,
    historical_spend: DataArray | None = None,
    max_extrapolation: float | None = None,
    grid_points: int = 9,
    tolerance: float | None = None,
    relative_step: float | None = None,
    check_structure: bool = True,
) -> BudgetBoundsEstimate:
    r"""Estimate upper budget bounds from the posterior marginal return.

    For every optimized cell, find the largest per-period budget in
    ``[lower, search_upper]`` at which the marginal return reaches a benchmark with
    posterior probability at least ``probability``. The benchmark is the shadow
    price of ``total_budget`` unless ``marginal_return_threshold`` is passed. The
    module docstring gives the definitions.

    Parameters
    ----------
    optimizer : BudgetOptimizer
        A configured optimizer, for example from
        :meth:`MMM.budget_optimizer <pymc_marketing.mmm.mmm.MMM.budget_optimizer>`.
        Its window, budget distribution over the period, ``cost_per_unit``,
        channel scales, mask and constraints are the ones the bounds are estimated
        under.
    total_budget : float, optional
        Available budget per period, in money. The shadow price is derived from it:
        the expected response one more unit of it would buy at the
        expected-response optimum over ``[lower, search_upper]``, per unit of money.
        Required unless ``marginal_return_threshold`` is passed, and the default
        ``search_upper``.
    probability : float, optional
        Required posterior probability :math:`q` that the marginal return reaches
        the benchmark, strictly between 0 and 1. A risk preference: 0.5 asks the
        median draw to reach it, 0.9 nine draws in ten. Default 0.9.
    marginal_return_threshold : float, optional
        A known benchmark :math:`\tau` to use instead of the shadow price, in units
        of the cell response per unit of money; break-even is ``1`` for a revenue
        response, or one over the value of a unit for any other response.
    search_upper : float or xarray.DataArray, optional
        Largest per-period budget to consider, in money, as a scalar or over the
        budget dims. Defaults to ``total_budget``. A cell whose requirement still
        holds here gets this value as its bound, with status ``"search_limit"``.
    lower : float or xarray.DataArray, optional
        Lower bounds, for example contractual minimum spends, as a scalar or over
        the budget dims. They are returned unchanged, and with ``search_upper``
        they bound the allocation the shadow price is read from. Default 0.
    cell_response_variable : str, optional
        Model variable holding each cell's own response in the units of the
        threshold. Defaults to ``"channel_contribution_original_scale"``.
    historical_spend : xarray.DataArray, optional
        Largest per-period spend per cell the model was fitted on, over the budget
        dims. Defaults to the maximum over dates of the fitted channel data, when
        the optimizer's posterior carries it and no ``cost_per_unit`` is set.
    max_extrapolation : float, optional
        Cap ``search_upper`` at this multiple of ``historical_spend``. The cap
        applies to the bounds only: the shadow price is read from the uncapped
        allocation, so a cap can lower a bound but never changes the benchmark.
        ``None`` (default) applies no cap; a bound above the history then warns.
    grid_points : int, optional
        Number of budgets across the search interval at which the requirement is
        evaluated before the binary search, spaced quadratically so that they are
        denser towards the lower bound. Default 9. The scan is what detects a
        requirement that does not hold on one unbroken stretch; a stretch that
        falls between two grid points is missed, so raise this for a response
        that is S-shaped over a narrow range.
    tolerance : float, optional
        Absolute accuracy of the bounds, in per-period money. Defaults to
        ``1e-6`` times the widest search interval.
    relative_step : float, optional
        Finite-difference step as a fraction of each cell's search interval.
        Defaults to the cube root of the machine epsilon of the decision
        vector's dtype.
    check_structure : bool, optional
        Check that cells are separable and that the optimizer's objective is the
        sum of the cell responses, and raise otherwise. Default True. Turning it
        off leaves both assumptions unverified.

    Returns
    -------
    BudgetBoundsEstimate
        The bounds, their per-cell diagnostics and the grid scan.

    Raises
    ------
    NotImplementedError
        If the optimizer has ``spend_vars``, ``optimizable_vars`` or a
        ``price_response``, or, for the shadow price, a utility other than the
        expected response.
    ValueError
        If neither ``total_budget`` nor ``marginal_return_threshold`` is passed, an
        argument is out of range, a lower bound is above the search limit,
        ``max_extrapolation`` is set without a known history, the model fails the
        structure check, the response is not finite, or, for the shadow price, the
        box cannot hold the budget or the optimizer has no single constraint on
        the total spend.
    MinimizeException
        If the allocation the shadow price is read from fails.

    Warns
    -----
    UserWarning
        Separately when the requirement does not hold on one unbroken stretch for
        some cell, when a bound is the search limit, when the requirement is not
        met at a positive lower bound, and when a bound is above the historical
        spend.

    Notes
    -----
    The shadow price costs one call to :meth:`allocate_budget` on ``optimizer``,
    with its own constraints, which is the allocation the default workflow would
    produce. Its result is in ``diagnostics["reference_budget"]``. The multiplier
    is that of the one constraint on the total spend, so it stays right when a cell
    is held at a bound or another constraint binds. A budget that does not bind,
    with :func:`~pymc_marketing.mmm.constraints.build_budget_limit_constraint`,
    has a shadow price of zero, and every cell is then bounded by its search limit.

    The bound of each cell is estimated with every other cell's response left
    out, which is what separability allows. The probability is per cell: with
    several cells at their bounds, the probability that all of them reach the
    threshold together is lower.

    A cell with little information in the data has a posterior close to its
    prior. Its marginal return is then uncertain, the probability requirement
    fails early, and its bound is low or equal to the lower bound.

    The first call compiles the cell response once per optimizer; later calls,
    for other thresholds or probabilities, reuse it.

    Examples
    --------
    .. code-block:: python

        estimate = optimizer.estimate_budget_bounds(total_budget=4_000, probability=0.9)
        print(estimate.marginal_return_threshold)  # the shadow price
        print(estimate.diagnostics.to_dataframe())
        result = optimizer.allocate_budget(
            total_budget=4_000,
            budget_bounds=estimate.budget_bounds,
        )

        # With a known benchmark instead, such as break-even on a revenue response:
        estimate = optimizer.estimate_budget_bounds(
            marginal_return_threshold=1.0, search_upper=4_000
        )
    """
    if not 0.0 < probability < 1.0:
        raise ValueError(
            f"probability must be strictly between 0 and 1, got {probability}."
        )
    if total_budget is None and marginal_return_threshold is None:
        raise ValueError(
            "Pass total_budget, from which the shadow price is derived, or a known "
            "marginal_return_threshold."
        )
    if total_budget is not None and not (
        np.isfinite(total_budget) and total_budget > 0
    ):
        raise ValueError(
            f"total_budget must be finite and positive, got {total_budget}."
        )
    if marginal_return_threshold is not None and not np.isfinite(
        marginal_return_threshold
    ):
        raise ValueError(
            f"marginal_return_threshold must be finite, got {marginal_return_threshold}."
        )
    if search_upper is None:
        if total_budget is None:
            raise ValueError(
                "Pass search_upper, or total_budget, which is its default."
            )
        search_upper = total_budget
    if grid_points < 2:
        raise ValueError(f"grid_points must be at least 2, got {grid_points}.")
    if max_extrapolation is not None and not max_extrapolation > 0:
        raise ValueError(
            f"max_extrapolation must be positive, got {max_extrapolation}."
        )
    if len(optimizer._variables.variables) != 1:
        raise NotImplementedError(
            "Budget bounds can only be estimated for an optimizer whose decision "
            "vector is the media budgets alone, without spend_vars or optimizable_vars."
        )
    if optimizer.price_response is not None:
        raise NotImplementedError(
            "Budget bounds cannot be estimated with a price_response: the price of a "
            "delivered unit then depends on the budget, and the marginal return per "
            "unit of money need not fall as the budget grows."
        )

    name = cell_response_variable or Var.CHANNEL_CONTRIBUTION_ORIGINAL_SCALE
    response = _cell_response_function(optimizer, name)

    low = _flat_cells(optimizer, lower, "lower")
    high = _flat_cells(optimizer, search_upper, "search_upper")
    if np.any(low < 0) or not np.all(np.isfinite(low)):
        raise ValueError("lower must be finite and nonnegative for every cell.")
    if not np.all(np.isfinite(high)):
        raise ValueError("search_upper must be finite for every cell.")

    # The shadow price is read over the box before any history cap: the cap guards
    # the bounds against extrapolation, and must not change what the budget buys.
    uncapped = high
    history = _historical_spend(optimizer, historical_spend)
    if max_extrapolation is not None:
        if history is None:
            raise ValueError(
                "max_extrapolation needs the historical spend, which the optimizer's "
                "posterior does not carry in money. Pass historical_spend."
            )
        # A minimum spend above the cap is kept: the cell is then fixed at it.
        high = np.maximum(np.minimum(high, max_extrapolation * history), low)
    if np.any(high < low):
        raise ValueError(
            f"lower is above search_upper for {_describe(optimizer, high < low)}."
        )

    reference = None
    if marginal_return_threshold is None:
        budget = float(cast(float, total_budget))  # not None: checked above
        if float(low.sum()) > budget:
            raise ValueError(
                f"The lower bounds add up to {float(low.sum()):,.6g} per period, more "
                f"than total_budget={budget:,.6g}."
            )
        if np.any(uncapped < low):
            raise ValueError(
                f"lower is above search_upper for {_describe(optimizer, uncapped < low)}."
            )
        marginal_return_threshold, reference = _shadow_price(
            optimizer, budget, low, uncapped
        )
        source = SOURCE_SHADOW_PRICE
        if float(reference.sum()) < budget * (1 - 1e-6):
            warnings.warn(
                f"The expected-response allocation spends {float(reference.sum()):,.6g} "
                f"of total_budget={budget:,.6g} per period: search_upper binds before "
                "the budget does, so the budget's shadow price is "
                f"{marginal_return_threshold:.3g} and the bounds are set by "
                "search_upper rather than by the budget.",
                UserWarning,
                skip_file_prefixes=(_PKG_PREFIX,),
            )
    else:
        source = SOURCE_USER
    threshold = float(marginal_return_threshold)

    span = high - low
    searched = span > 0
    dtype = np.dtype(optimizer._budgets_flat.type.dtype)
    eps = float(np.finfo(dtype).eps)
    if relative_step is None:
        relative_step = eps ** (1 / 3)
    widest = float(span.max(initial=0.0))
    step = relative_step * np.where(searched, span, max(widest, 1.0))
    if tolerance is None:
        tolerance = 1e-6 * widest

    checked = optimizer._cell_structure_checked
    if check_structure and searched.any() and name not in checked:
        _check_structure(optimizer, response, name, low, high, rtol=float(np.sqrt(eps)))
        # A property of the graph, not of the search interval: once per posterior binding.
        checked.add(name)

    def marginal_return(budgets: np.ndarray) -> np.ndarray:
        return _marginal_return(optimizer, response, budgets, step, name)

    # count(m >= threshold) >= required  <=>  the order statistic below reaches the
    # threshold. Its distance to the threshold is continuous in the budget, which the
    # probability is not, so it is what the search brackets and interpolates.
    def guaranteed(marginal: np.ndarray) -> np.ndarray:
        """Largest value the marginal return reaches in at least ``probability`` of the draws."""
        n_samples = marginal.shape[0]
        order = n_samples - int(np.ceil(probability * n_samples - 1e-9))
        return np.partition(marginal, order, axis=0)[order]

    def evaluate(budgets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return the margin of the requirement (nonnegative when met) and the probability."""
        marginal = marginal_return(budgets)
        margin = guaranteed(marginal) - threshold
        return margin, (marginal >= threshold).mean(axis=0)

    # 1. Grid scan: the requirement at budgets across the search interval, for every
    #    cell at once. Quadratic spacing puts more points at low budgets, where the
    #    requirement usually stops holding and where an S-shaped response starts to.
    fractions = np.linspace(0.0, 1.0, grid_points) ** 2
    grid = low + fractions[:, None] * span
    # Reduce each grid point's draws at once, so memory stays one draws-by-cells array.
    summaries = []
    for level in grid:
        marginal = marginal_return(level)
        summaries.append(
            (
                guaranteed(marginal),
                (marginal >= threshold).mean(axis=0),
                marginal.mean(axis=0),
                np.quantile(marginal, probability, axis=0),
            )
        )
    grid_quantile, grid_probability, grid_mean, grid_upper = (
        np.stack(column) for column in zip(*summaries, strict=True)
    )
    grid_margin = grid_quantile - threshold
    met = grid_margin >= 0

    # 2. Bracket the end of the last stretch where the requirement holds.
    last_met = grid_points - 1 - np.argmax(met[::-1], axis=0)
    ever_met = met.any(axis=0)
    at_limit = ever_met & (last_met == grid_points - 1)
    interior = ever_met & ~at_limit & searched
    monotone = ~np.any(~met[:-1] & met[1:], axis=0)
    cells = np.arange(low.size)
    after = np.minimum(last_met + 1, grid_points - 1)
    bracket_low = np.where(ever_met, grid[last_met, cells], low)
    bracket_high = np.where(interior, grid[after, cells], bracket_low)
    margin_low = grid_margin[last_met, cells]
    margin_high = grid_margin[after, cells]

    # 3. Shrink every bracket at once: a binary search that takes the secant point
    #    instead of the midpoint two steps out of three (the Illinois rule), which
    #    needs far fewer evaluations and never does worse than halving.
    last_side = np.zeros(low.size, dtype=int)
    iteration = 0
    while float((bracket_high - bracket_low).max(initial=0.0)) > tolerance:
        iteration += 1
        width = bracket_high - bracket_low
        with np.errstate(divide="ignore", invalid="ignore"):
            secant = bracket_high - margin_high * width / (margin_high - margin_low)
        inside = (secant > bracket_low) & (secant < bracket_high)
        middle = bracket_low + width / 2
        # A secant point within tolerance of an end is moved just past the root's
        # likely place, so the next evaluation closes the bracket from the other side.
        nudge = np.minimum(0.75 * tolerance, width / 2)
        secant = np.clip(secant, bracket_low + nudge, bracket_high - nudge)
        point = np.where(inside & (iteration % 3 != 0), secant, middle)
        point = np.where(interior, point, bracket_low)
        margin, _ = evaluate(point)
        up = interior & (margin >= 0)
        down = interior & (margin < 0)
        margin_high = np.where(up & (last_side == 1), margin_high / 2, margin_high)
        margin_low = np.where(down & (last_side == -1), margin_low / 2, margin_low)
        bracket_low = np.where(up, point, bracket_low)
        margin_low = np.where(up, margin, margin_low)
        bracket_high = np.where(down, point, bracket_high)
        margin_high = np.where(down, margin, margin_high)
        last_side = np.where(up, 1, np.where(down, -1, last_side))

    upper = bracket_low
    final = marginal_return(upper)
    holds_at_upper = ever_met & searched
    status = np.select(
        [~searched, interior, at_limit],
        [STATUS_FIXED, STATUS_INTERIOR, STATUS_SEARCH_LIMIT],
        default=STATUS_NOT_MET,
    )

    def warn(selected: np.ndarray, message: str) -> None:
        if selected.any():
            warnings.warn(
                message.format(cells=_describe(optimizer, selected)),
                UserWarning,
                skip_file_prefixes=(_PKG_PREFIX,),
            )

    warn(
        searched & ~monotone,
        "The probability requirement does not hold on one unbroken stretch of budgets "
        "for {cells}: the marginal return is not nonincreasing there. The bound is "
        "the end of the last stretch on the grid where it holds, so budgets below "
        "the bound include some that do not meet it. Inspect `curve` before using it.",
    )
    warn(
        searched & at_limit,
        "The requirement still holds at search_upper for {cells}, so their bound is "
        "the search limit and not a posterior estimate. Raise search_upper to "
        "find where it stops holding.",
    )
    warn(
        ~ever_met & (low > 0),
        "The requirement is not met at the lower bound of {cells}. The minimum spend "
        "is kept as both bounds; the marginal return there is below the threshold "
        "with more than the allowed probability.",
    )
    exceeds = None if history is None else upper > history
    if exceeds is not None:
        warn(
            searched & exceeds,
            "The estimated bound of {cells} is above the largest per-period spend the "
            "model was fitted on, so it rests on the saturation curve extrapolated "
            "beyond the data. Pass max_extrapolation to cap the search.",
        )

    def scattered(values: np.ndarray, fill: float | bool | str) -> DataArray:
        return _scatter(optimizer, values, fill)

    diagnostics = xr.Dataset(
        {
            "status": scattered(status.astype(object), STATUS_NOT_OPTIMIZED),
            "probability_at_upper": scattered(
                (final >= threshold).mean(axis=0), np.nan
            ),
            "marginal_return_mean": scattered(final.mean(axis=0), np.nan),
            "marginal_return_quantile": scattered(guaranteed(final), np.nan),
            "monotone": scattered(monotone, True),
        }
    )
    if history is not None and exceeds is not None:
        diagnostics["historical_spend"] = scattered(history, np.nan)
        diagnostics["exceeds_history"] = scattered(exceeds, False)
    if reference is not None:
        diagnostics["reference_budget"] = scattered(reference, 0.0)
        diagnostics["reference_marginal_return"] = scattered(
            marginal_return(reference).mean(axis=0), np.nan
        )

    grid_coords = {_GRID_DIM: np.arange(grid_points), **optimizer._budget_coords}
    grid_dims = (_GRID_DIM, *optimizer._budget_dims)

    def on_grid(rows: np.ndarray) -> DataArray:
        return DataArray(
            np.stack([scattered(row, np.nan).values for row in rows]),
            dims=grid_dims,
            coords=grid_coords,
        )

    curve = xr.Dataset(
        {
            "budget": on_grid(grid),
            "probability": on_grid(grid_probability),
            "marginal_return_mean": on_grid(grid_mean),
            "marginal_return_quantile": on_grid(grid_quantile),
            "marginal_return_upper": on_grid(grid_upper),
        }
    )
    return BudgetBoundsEstimate(
        budget_bounds=_as_bounds(optimizer, low, upper),
        diagnostics=diagnostics,
        curve=curve,
        marginal_return_threshold=threshold,
        probability=float(probability),
        joint_probability=float(
            (final[:, holds_at_upper] >= threshold).all(axis=1).mean()
        )
        if holds_at_upper.any()
        else float("nan"),
        threshold_source=source,
        total_budget=None if total_budget is None else float(total_budget),
        cell_response_variable=name,
    )


def summarize_allocation(
    optimizer: BudgetOptimizer,
    allocation: DataArray,
    estimate: BudgetBoundsEstimate,
) -> xr.Dataset:
    """Summarize an allocation against the benchmark its bounds were estimated for.

    Parameters
    ----------
    optimizer : BudgetOptimizer
        The optimizer the estimate came from.
    allocation : xarray.DataArray
        Per-period budgets over the budget dims, for example
        ``optimizer.allocate_budget(...).budgets``.
    estimate : BudgetBoundsEstimate
        The estimate whose bounds and benchmark the allocation is compared with.

    Returns
    -------
    xarray.Dataset
        Over the budget dims: ``budget``, ``lower`` and ``upper``, the posterior
        mean marginal return at the allocation (``marginal_return_mean``), the
        probability that it reaches the benchmark (``probability_meets_threshold``),
        and each cell's expected response over the window (``expected_response``).
        As scalars: ``total_budget_spent``, ``unallocated_budget`` (``nan`` without
        a ``total_budget``), ``total_expected_response`` (the optimizer's
        objective response) and ``marginal_return_threshold``.
    """
    response = _cell_response_function(optimizer, estimate.cell_response_variable)
    budgets = _flat_cells(optimizer, allocation, "the allocation to summarize")
    dtype = np.dtype(optimizer._budgets_flat.type.dtype)
    step = float(np.finfo(dtype).eps) ** (1 / 3) * max(float(budgets.max()), 1.0)
    marginal = _marginal_return(
        optimizer, response, budgets, step, estimate.cell_response_variable
    )
    cells = response(_as_input(optimizer, budgets))
    threshold = estimate.marginal_return_threshold
    spent = float(budgets.sum())
    total = optimizer.evaluate_response_distribution(_as_plan(optimizer, budgets))
    unallocated = (
        float("nan") if estimate.total_budget is None else estimate.total_budget - spent
    )
    return xr.Dataset(
        {
            "budget": _scatter(optimizer, budgets, 0.0),
            "lower": estimate.budget_bounds.sel({_BOUND_DIM: "lower"}, drop=True),
            "upper": estimate.budget_bounds.sel({_BOUND_DIM: "upper"}, drop=True),
            "marginal_return_mean": _scatter(optimizer, marginal.mean(axis=0), np.nan),
            "probability_meets_threshold": _scatter(
                optimizer, (marginal >= threshold).mean(axis=0), np.nan
            ),
            "expected_response": _scatter(optimizer, cells.mean(axis=0), np.nan),
            "total_budget_spent": spent,
            "unallocated_budget": unallocated,
            "total_expected_response": float(total.mean()),
            "marginal_return_threshold": threshold,
        }
    )
