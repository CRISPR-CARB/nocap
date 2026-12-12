"""Evaluate y0 probability expressions from discrete data or KDE densities.

The recursive evaluator deliberately depends on small backend protocols.  This
keeps symbolic evaluation testable independently of any particular KDE
implementation and makes analytic projection explicit.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from math import prod
from time import perf_counter
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast, overload

import numpy as np
import pandas as pd
from y0.dsl import (
    Distribution,
    Expression,
    Fraction,
    One,
    Probability,
    Product,
    Sum,
    Variable,
    Zero,
)
from y0.mutate import fraction_expand

from .discrete import PgmpyDiscreteBackend, PluginDiscreteBackend
from .kde import KDEpyKDE, SciPyGaussianKDE, SklearnKDE, StatsmodelsKDE
from .models import (
    ContinuousBackend,
    DiscreteBackend,
    DistributionEstimationError,
    JointKDE,
    MarginalKDE,
)
from .profiler import EstimationProfiler

if TYPE_CHECKING:
    from pgmpy.factors.discrete import DiscreteFactor, TabularCPD
    from pgmpy.models import DiscreteBayesianNetwork

__all__ = [
    "ContinuousBackend",
    "DiscreteBackend",
    "DistributionEstimationError",
    "DistributionEstimator",
    "EstimationProfiler",
    "JointKDE",
    "KDEpyKDE",
    "MarginalKDE",
    "SciPyGaussianKDE",
    "SklearnKDE",
    "StatsmodelsKDE",
    "estimate_ate",
    "estimate_expectation",
    "evaluate_probability_expression",
    "normalize_expression",
]


def _measure(profiler: EstimationProfiler | None, name: str, **metadata: object):
    """Return a profiling context, or a no-op context when profiling is disabled."""
    return profiler.measure(name, **metadata) if profiler is not None else nullcontext()


class _CallableDensity:
    """Callable wrapper that preserves deterministic density variable order."""

    def __init__(
        self,
        variables: tuple[str, ...],
        function: Callable[[np.ndarray], np.ndarray],
        bandwidth: object = None,
    ):
        """Initialize a density over ``variables`` backed by ``function``."""
        self.variables = variables
        self._function = function
        self.bandwidth = bandwidth

    def __call__(self, values: object = None, **kwargs: float) -> float | np.ndarray:
        """Evaluate the density from positional values or variable keywords."""
        if kwargs:
            if set(kwargs) != set(self.variables):
                missing = set(self.variables) - set(kwargs)
                extra = set(kwargs) - set(self.variables)
                raise ValueError(
                    f"density keyword variables do not match; missing={sorted(missing)}, "
                    f"extra={sorted(extra)}"
                )
            arrays = np.broadcast_arrays(
                *(np.asarray(kwargs[name], dtype=float) for name in self.variables)
            )
            scalar = all(array.ndim == 0 for array in arrays)
            values = np.column_stack([array.reshape(-1) for array in arrays])
        else:
            scalar = False
        if values is None:
            raise TypeError("density requires values or named arguments")
        array = np.asarray(values, dtype=float)
        if not kwargs and array.ndim == 0:
            scalar = True
            array = array.reshape(1)
        if array.ndim == 1:
            points = array.reshape(1, -1) if len(self.variables) > 1 else array.reshape(-1, 1)
        else:
            points = array
        result = np.asarray(self._function(points), dtype=float)
        return float(result[0]) if scalar and result.size else result


class _DensityWithVariables(Protocol):
    variables: tuple[str, ...]

    def __call__(self, **kwargs: object) -> float | np.ndarray: ...


def _validate_legendre_degree(degree: int) -> int:
    """Validate and normalize the Legendre quadrature degree."""
    if isinstance(degree, bool) or not isinstance(degree, (int, np.integer)) or degree < 1:
        raise ValueError("legendre_degree must be a positive integer")
    return int(degree)


def _names(variables: Iterable[Variable]) -> tuple[str, ...]:
    """Return unique y0 variable names in deterministic order."""
    return tuple(sorted({variable.name for variable in variables}))


def _select_points(points: np.ndarray, variables: tuple[str, ...], selected: tuple[str, ...]):
    """Select density inputs in the requested variable order.

    Args:
        points: Point rows arranged according to ``variables``.
        variables: Names represented by the columns in ``points``.
        selected: Names required by a child density.

    Returns:
        A point matrix containing only ``selected`` columns.
    """
    if not selected:
        return np.empty((len(points), 0))
    return points[:, [variables.index(name) for name in selected]]


def _density_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Divide densities while treating jointly underflowed tails as zero."""
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    zero_denominator = denominator == 0
    if np.any(zero_denominator & (np.abs(numerator) > 1e-14)):
        raise DistributionEstimationError("density fraction has a zero denominator")
    result = np.zeros(np.broadcast_shapes(numerator.shape, denominator.shape), dtype=float)
    np.divide(numerator, denominator, out=result, where=~zero_denominator)
    return result


def _distribution_density(
    backend: ContinuousBackend,
    data: pd.DataFrame,
    distribution: Distribution,
    profiler: EstimationProfiler | None = None,
):
    """Fit and return a joint or conditional density for a y0 distribution.

    Args:
        backend: Continuous density backend used for fitting.
        data: Observations used to fit the density.
        distribution: y0 distribution whose children and parents are modeled.
        profiler: Optional timing collector.

    Returns:
        A callable density exposing its required variable order.
    """
    children = _names(distribution.children)
    parents = _names(distribution.parents)
    all_names = children + tuple(name for name in parents if name not in children)
    with _measure(profiler, "continuous.fit", variables=all_names, rows=len(data)):
        fitted = backend.fit(data, all_names)
    numerator = fitted.project(all_names)
    if not parents:
        return _CallableDensity(all_names, numerator.evaluate, getattr(fitted, "bandwidth", None))
    denominator = fitted.project(parents)
    free = children + tuple(name for name in parents if name not in children)

    def conditional(points: np.ndarray) -> np.ndarray:
        """Evaluate the conditional density as a joint-to-marginal ratio."""
        num = numerator.evaluate(points)
        den = denominator.evaluate(points[:, [all_names.index(name) for name in parents]])
        try:
            return _density_ratio(num, den)
        except DistributionEstimationError as error:
            raise DistributionEstimationError(
                "conditional density has a zero denominator"
            ) from error

    return _CallableDensity(free, conditional, getattr(fitted, "bandwidth", None))


def _continuous_eval(
    expression: Expression,
    data: pd.DataFrame,
    backend: ContinuousBackend,
    bounds: Mapping[str, tuple[float, float]] | tuple[float, float] | None = None,
    profiler: EstimationProfiler | None = None,
    marginalization: Literal["adaptive_quadrature", "fixed_quadrature"] = "adaptive_quadrature",
    legendre_degree: int = 16,
):
    """Recursively evaluate an expression using continuous density callables.

    Args:
        expression: y0 expression to evaluate.
        data: Observations used by probability leaves.
        backend: Continuous density backend.
        bounds: Bounds used when summing variables.
        profiler: Optional timing collector.
        marginalization: Integration strategy for summed variables. ``"adaptive_quadrature"``
            uses SciPy's adaptive ``nquad`` integration; ``"fixed_quadrature"`` uses a
            tensor-product Gauss-Legendre grid.
        legendre_degree: Number of Legendre nodes per integrated variable.

    Returns:
        A callable density with a ``variables`` tuple.
    """
    if isinstance(expression, Probability):
        with _measure(profiler, "continuous.distribution"):
            return _distribution_density(backend, data, expression.distribution, profiler)
    if isinstance(expression, One):
        return _CallableDensity((), lambda points: np.ones(len(points)))
    if isinstance(expression, Zero):
        return _CallableDensity((), lambda points: np.zeros(len(points)))
    if isinstance(expression, Product):
        densities = [
            _continuous_eval(
                item, data, backend, bounds, profiler, marginalization, legendre_degree
            )
            for item in expression.expressions
        ]
        variables = tuple(
            dict.fromkeys(name for density in densities for name in density.variables)
        )

        def product(points: np.ndarray) -> np.ndarray:
            """Evaluate and multiply all factor densities on shared points."""
            result = np.ones(len(points))
            for density in densities:
                result *= np.asarray(density(_select_points(points, variables, density.variables)))
            return result

        return _CallableDensity(variables, product)
    if isinstance(expression, Fraction):
        numerator = _continuous_eval(
            expression.numerator,
            data,
            backend,
            bounds,
            profiler,
            marginalization,
            legendre_degree,
        )
        denominator = _continuous_eval(
            expression.denominator,
            data,
            backend,
            bounds,
            profiler,
            marginalization,
            legendre_degree,
        )
        variables = tuple(dict.fromkeys((*numerator.variables, *denominator.variables)))

        def fraction(points: np.ndarray) -> np.ndarray:
            """Evaluate a density ratio while rejecting tiny denominators."""
            n = numerator(_select_points(points, variables, numerator.variables))
            d = denominator(_select_points(points, variables, denominator.variables))
            return _density_ratio(n, d)

        return _CallableDensity(variables, fraction)
    if isinstance(expression, Sum):
        if isinstance(expression.expression, Probability) and not expression.expression.parents:
            inner_variables = _names(expression.expression.children)
            ranges = {variable.name for variable in expression.ranges}
            kept = tuple(name for name in inner_variables if name not in ranges)
            with _measure(profiler, "continuous.fit", variables=inner_variables, rows=len(data)):
                fitted = backend.fit(data, inner_variables)
            projected = fitted.project(kept)
            return _CallableDensity(kept, projected.evaluate, getattr(fitted, "bandwidth", None))
        inner = _continuous_eval(
            expression.expression,
            data,
            backend,
            bounds,
            profiler,
            marginalization,
            legendre_degree,
        )
        ranges = {variable.name for variable in expression.ranges}
        if not ranges.issubset(inner.variables):
            return inner
        integrated = tuple(name for name in inner.variables if name not in ranges)
        if not ranges:
            return inner
        if bounds is None:
            raise DistributionEstimationError(
                "integration bounds are required for summed variables"
            )
        limits = {}
        for name in sorted(ranges):
            if isinstance(bounds, Mapping):
                if name not in bounds:
                    raise DistributionEstimationError(
                        f"integration bounds are missing for summed variable {name!r}"
                    )
                lower, upper = bounds[name]
            else:
                lower, upper = bounds
            lower, upper = _resolve_data_bounds((float(lower), float(upper)), data, name)
            if np.any(np.isnan((lower, upper))) or not float(lower) < float(upper):
                raise DistributionEstimationError(
                    f"integration bounds for {name!r} must be increasing and non-NaN"
                )
            lower, upper = float(lower), float(upper)
            limits[name] = (lower, upper)

        if marginalization == "fixed_quadrature":
            from numpy.polynomial.legendre import leggauss

            integrated_names = tuple(sorted(ranges))
            nodes, node_weights = leggauss(_validate_legendre_degree(legendre_degree))
            axes = []
            axis_weights = []
            for name in integrated_names:
                lower, upper = limits[name]
                axes.append((lower + upper) / 2 + (upper - lower) / 2 * nodes)
                axis_weights.append((upper - lower) / 2 * node_weights)
            meshes = np.meshgrid(*axes, indexing="ij")
            integration_points = np.column_stack([mesh.reshape(-1) for mesh in meshes])
            weight_meshes = np.meshgrid(*axis_weights, indexing="ij")
            integration_weights = np.prod(weight_meshes, axis=0).reshape(-1)

            def fixed_grid_marginal(points: np.ndarray) -> np.ndarray:
                """Integrate the evaluated inner density on a fixed quadrature grid."""
                result = np.empty(len(points), dtype=float)
                for row_index, point in enumerate(points):
                    fixed = dict(zip(integrated, point, strict=True))
                    values = np.empty((len(integration_points), len(inner.variables)))
                    for column, name in enumerate(inner.variables):
                        if name in fixed:
                            values[:, column] = fixed[name]
                        else:
                            values[:, column] = integration_points[:, integrated_names.index(name)]
                    result[row_index] = np.dot(
                        integration_weights, np.asarray(inner(values), dtype=float)
                    )
                return result

            return _CallableDensity(integrated, fixed_grid_marginal)
        elif marginalization == "adaptive_quadrature":
            from scipy.integrate import nquad

            def marginal(points: np.ndarray) -> np.ndarray:
                """Integrate composed densities over y0 summation variables."""
                result = np.empty(len(points), dtype=float)
                integrated_names = tuple(sorted(ranges))
                integration_ranges = [limits[name] for name in integrated_names]
                with _measure(
                    profiler, "continuous.integration", rows=len(points), variables=integrated_names
                ):
                    for row_index, point in enumerate(points):
                        fixed = dict(zip(integrated, point, strict=True))

                        def integrand(*values: float) -> float:
                            """Evaluate the inner density at one integration point."""
                            current = {**fixed, **dict(zip(integrated_names, values, strict=True))}
                            ordered = np.asarray(
                                [[current[name] for name in inner.variables]], dtype=float
                            )
                            value = float(np.asarray(inner(ordered)).reshape(-1)[0])
                            if not np.isfinite(value) or value < 0:
                                raise DistributionEstimationError(
                                    "density returned a non-finite or negative value during integration"
                                )
                            return value

                        result[row_index] = float(nquad(integrand, integration_ranges)[0])
                return result

            return _CallableDensity(integrated, marginal)
        else:
            raise ValueError(f"Unsupported marginalization type: {marginalization}")

    raise TypeError(f"unsupported y0 expression: {type(expression).__name__}")


def normalize_expression(
    expression: Expression, *, profiler: EstimationProfiler | None = None
) -> Expression:
    """Normalize a y0 expression using its available simplifier.

    Args:
        expression: Expression to simplify.
        profiler: Optional timing collector.

    Returns:
        An equivalent normalized y0 expression.

    axiomander:
        requires: isinstance(expression, Expression)
        ensures: isinstance(result, Expression)
        modifies: none
    """
    if not isinstance(expression, Expression):
        raise TypeError("expression must be a y0 Expression")
    previous = expression
    started = perf_counter() if profiler is not None else None
    if isinstance(previous, Sum):
        result = Sum.safe(
            normalize_expression(previous.expression, profiler=profiler), previous.ranges
        )
        if profiler is not None and started is not None:
            profiler._record("normalize", perf_counter() - started, iterations=1)
        return result
    if isinstance(previous, Probability):
        result = fraction_expand(previous)

        if profiler is not None and started is not None:
            profiler._record("normalize", perf_counter() - started, iterations=0)

        return result
    for _ in range(32):
        current = previous.simplify()
        if current == previous:
            if profiler is not None and started is not None:
                profiler._record("normalize", perf_counter() - started, iterations=_ + 1)
            return current
        previous = current

    raise DistributionEstimationError("expression normalization did not converge")


def _factor_to_table(
    factor: DiscreteFactor, variables: tuple[str, ...] | None = None
) -> pd.DataFrame:
    """Convert a pgmpy factor to a deterministic probability-table layout."""
    names = tuple(factor.variables) if variables is None else tuple(variables)
    factor_names = tuple(factor.variables)
    values = np.asarray(factor.values, dtype=float)
    if names != factor_names and set(names) != set(factor_names):
        raise DistributionEstimationError("factor variables do not match the requested output")
    if names != factor_names and names:
        values = np.transpose(values, [factor_names.index(name) for name in names])
    if not names:
        probability = float(values.reshape(-1)[0])
        return pd.DataFrame({"prob": [probability]})
    rows = []
    states = [list(factor.state_names[name]) for name in names]
    for indices in np.ndindex(values.shape):
        rows.append(
            [*(states[index][state] for index, state in enumerate(indices)), float(values[indices])]
        )
    return pd.DataFrame(rows, columns=[*names, "prob"])


def _factor_variables(factor: DiscreteFactor) -> tuple[str, ...]:
    """Return factor variable names in deterministic order."""
    return tuple(sorted(factor.variables))


def _divide_factors(numerator: DiscreteFactor, denominator: DiscreteFactor) -> DiscreteFactor:
    """Use pgmpy's scope-aware division and reject infinity result."""
    extra_variables = set(denominator.variables) - set(numerator.variables)
    if extra_variables:
        variables = [name for name in denominator.variables if name in extra_variables]
        neutral = type(denominator)(
            variables=variables,
            cardinality=[
                denominator.cardinality[denominator.variables.index(name)] for name in variables
            ],
            values=np.ones(
                [denominator.cardinality[denominator.variables.index(name)] for name in variables]
            ),
            state_names={name: denominator.state_names[name] for name in variables},
        )
        numerator.product(neutral, inplace=True)
    numerator.divide(denominator, inplace=True)
    if np.isinf(np.asarray(numerator.values)).any():
        raise DistributionEstimationError("probability fraction has a zero denominator")
    return numerator


def _scalar_factor(value: float) -> DiscreteFactor:
    """Create a scalar factor for the expression identities."""
    from pgmpy.factors.discrete import DiscreteFactor

    return DiscreteFactor([], [], np.asarray(float(value)))


def _ancestral_marginal_counts(
    expression: Expression,
    sign: int,
    model: DiscreteBayesianNetwork,
    divisors: set[str],
) -> Counter[str] | None:
    """Expand ancestral marginals, tracking CPTs whose support division needs."""
    if isinstance(expression, One):
        return Counter()
    if isinstance(expression, Fraction):
        numerator = _ancestral_marginal_counts(expression.numerator, 1, model, divisors)
        denominator = _ancestral_marginal_counts(expression.denominator, 1, model, divisors)
        if numerator is None or denominator is None:
            return None
        divisors.update(node for node, count in denominator.items() if count > 0)
        numerator.subtract(denominator)
        # For single marginals this is precisely the nesting condition T <= S.
        # For products it verifies that every denominator CPT can be cancelled.
        if any(count < 0 for count in numerator.values()):
            return None
        return Counter({node: sign * count for node, count in numerator.items()})
    terms = expression.expressions if isinstance(expression, Product) else (expression,)
    counts: Counter[str] = Counter()
    for term in terms:
        if isinstance(term, (Product, Fraction, One)):
            nested = _ancestral_marginal_counts(term, sign, model, divisors)
            if nested is None:
                return None
            counts.update(nested)
            continue
        if not isinstance(term, Probability) or term.parents:
            return None
        children = set(_names(term.children))
        if not children:
            return None
        for node in children:
            if node not in model:
                return None
            cpd = cast("TabularCPD | None", model.get_cpds(node))
            if cpd is None or not (set(cpd.variables) - {node}) <= children:
                return None
            counts[node] += sign
    return counts


def _multiply_factors(factors: list[DiscreteFactor]) -> DiscreteFactor:
    """Multiply a non-empty list of discrete factors in place-efficient order."""
    factors = sorted(factors, key=lambda factor: len(factor.variables))
    result = factors[0].copy()
    for factor in factors[1:]:
        result.product(factor, inplace=True)
    return result


def _factorize_ancestral_marginal_fraction(
    expression: Expression,
    data: pd.DataFrame,
    backend: PgmpyDiscreteBackend,
    required_axes: frozenset[str] = frozenset(),
) -> DiscreteFactor | None:
    """Evaluate products of nested ancestral ratios through local BN CPTs.

    For an ancestral node set, its marginal joint is the product of its local
    CPTs. Expanding both sides before cancellation avoids asking pgmpy to build
    the very large joint marginals emitted by identification algorithms.
    Thus P(S) / P(T) = P(S - T | T) for nested ancestral sets. Products
    are expanded before multiplication, and sums use cardinality-weighted
    minimum-scope bucket elimination. This is a heuristic, not a treewidth
    bound; the surviving output itself may still be large.

    Zero-mass divisors and unsupported expression shapes fall back to the
    general evaluator: cancelling a zero CPT would change its 0/0 semantics.
    As in the original summed-ratio optimization, irrelevant cancelled axes
    are implicit constants rather than a materialized Cartesian product.
    """
    if not isinstance(expression, (Sum, Fraction, Product)):
        return None
    if backend.model is None:
        backend.fit_network(data)
    model = backend.model
    if model is None:
        return None
    summed = isinstance(expression, Sum)
    ranges: set[str] = set()
    while isinstance(expression, Sum):
        ranges.update(variable.name for variable in expression.ranges)
        expression = expression.expression
    divisors: set[str] = set()
    counts = _ancestral_marginal_counts(expression, 1, model, divisors)
    if counts is None or not divisors:
        return None
    divisor_cpds = {node: cast("TabularCPD | None", model.get_cpds(node)) for node in divisors}
    if any(cpd is None for cpd in divisor_cpds.values()):
        return None
    if any(np.any(np.asarray(cpd.values) <= 0) for cpd in divisor_cpds.values() if cpd is not None):
        return None

    factors: list[DiscreteFactor] = []
    for node, count in counts.items():
        cpd = cast("TabularCPD | None", model.get_cpds(node))
        if cpd is None:
            return None
        factors.extend(cpd.to_factor() for _ in range(count))

    # An axis cancelled out of every CPT is still counted if explicitly summed.
    scope = set().union(*(factor.variables for factor in factors))
    preserved = (counts.keys() if not summed else required_axes - ranges) - scope
    if preserved:
        from pgmpy.factors.discrete import DiscreteFactor

        # Unsummed ratios still expose their original conditioning axes, even
        # when constant. Summed ratios also retain axes needed by enclosing sums.
        for variable in preserved & counts.keys():
            cpd = cast("TabularCPD | None", model.get_cpds(variable))
            if cpd is None or cpd.variable_card is None:
                return None
            cardinality = int(cpd.variable_card)
            factors.append(
                DiscreteFactor(
                    [variable],
                    [cardinality],
                    np.ones(cardinality),
                    state_names={variable: cpd.state_names[variable]},
                )
            )
    for variable in ranges - scope:
        if variable in counts:
            cpd = cast("TabularCPD | None", model.get_cpds(variable))
            if cpd is None or cpd.variable_card is None:
                return None
            factors.append(_scalar_factor(float(cpd.variable_card)))
    ranges.intersection_update(scope)
    while True:
        candidates = []
        for variable in ranges:
            bucket = [factor for factor in factors if variable in factor.variables]
            scope = set().union(*(factor.variables for factor in bucket))
            cardinalities = []
            for node in scope:
                cpd = cast("TabularCPD | None", model.get_cpds(node))
                if cpd is None or cpd.variable_card is None:
                    return None
                cardinalities.append(int(cpd.variable_card))
            size = prod(cardinalities)
            candidates.append(((size, len(scope), len(bucket), variable), variable, bucket))
        if not candidates:
            break
        _, variable, bucket = min(candidates, key=lambda item: item[0])
        factors = [factor for factor in factors if variable not in factor.variables]
        combined = _multiply_factors(bucket)
        combined.marginalize([variable], inplace=True)
        factors.append(combined)
        ranges.remove(variable)

    if not factors:
        return _scalar_factor(1.0)
    return _multiply_factors(factors)


def _factor_eval(
    expression: Expression,
    data: pd.DataFrame,
    backend: DiscreteBackend,
    required_axes: frozenset[str] = frozenset(),
) -> DiscreteFactor:
    """Recursively evaluate an expression using discrete factors."""
    if isinstance(backend, PgmpyDiscreteBackend):
        factored = _factorize_ancestral_marginal_fraction(expression, data, backend, required_axes)
        if factored is not None:
            return factored
    if isinstance(expression, Probability):
        children = _names(expression.children)
        parents = _names(expression.parents)
        variables = tuple(sorted(set(children) | set(parents)))
        factor = backend.fit(data, variables)
        if not parents:
            return factor
        parent_marginal = factor.copy()
        parent_marginal.marginalize(
            [name for name in variables if name not in parents], inplace=True
        )
        if np.any(np.asarray(parent_marginal.values) <= 0):
            source = (
                "fitted Bayesian network"
                if isinstance(backend, PgmpyDiscreteBackend)
                else "observed data"
            )
            raise DistributionEstimationError(
                f"conditional probability has a zero parent mass in {source}"
            )
        factor.divide(parent_marginal, inplace=True)
        return factor
    if isinstance(expression, One):
        return _scalar_factor(1.0)
    if isinstance(expression, Zero):
        return _scalar_factor(0.0)
    if isinstance(expression, Product):
        result = _scalar_factor(1.0)
        for item in expression.expressions:
            result.product(_factor_eval(item, data, backend, required_axes), inplace=True)
        return result
    if isinstance(expression, Fraction):
        numerator = _factor_eval(expression.numerator, data, backend, required_axes)
        denominator = _factor_eval(expression.denominator, data, backend, required_axes)
        result = _divide_factors(numerator, denominator)
        return result
    if isinstance(expression, Sum):
        factor = _factor_eval(
            expression.expression,
            data,
            backend,
            required_axes | frozenset(variable.name for variable in expression.ranges),
        )
        ranges = [
            variable.name for variable in expression.ranges if variable.name in factor.variables
        ]
        if ranges:
            factor.marginalize(ranges, inplace=True)
        return factor
    raise TypeError(f"unsupported y0 expression: {type(expression).__name__}")


def _discrete_eval(
    expression: Expression, data: pd.DataFrame, backend: DiscreteBackend | None = None
):
    """Recursively evaluate an expression and return its probability table.

    Args:
        expression: y0 expression to evaluate.
        data: Raw observations or weighted probability rows.

    Returns:
        A DataFrame containing expression variables and a ``prob`` column.
    """
    backend = PluginDiscreteBackend() if backend is None else backend
    factor = _factor_eval(expression, data, backend)
    return _factor_to_table(factor, _factor_variables(factor))


def _probabilities(expression: Expression) -> Iterable[Probability]:
    """Yield probability leaves nested in a y0 expression."""
    if isinstance(expression, Probability):
        yield expression
    elif isinstance(expression, Product):
        for item in expression.expressions:
            yield from _probabilities(item)
    elif isinstance(expression, Fraction):
        yield from _probabilities(expression.numerator)
        yield from _probabilities(expression.denominator)
    elif isinstance(expression, Sum):
        yield from _probabilities(expression.expression)


def _validate_discrete_treatment_positivity(
    expression: Expression,
    data: pd.DataFrame,
    treatment: str,
    outcome: str,
    treatment_levels: tuple[object, object],
) -> None:
    """Reject unsupported treatment levels within strata (variables conditioning treatment probabilities) conditioned on by denominators."""
    strata_to_check: set[tuple[str, ...]] = set()

    def visit(current: Expression) -> None:
        """Inspect expressions and collect strata."""
        if isinstance(current, Fraction):
            for probability in _probabilities(current.denominator):
                children = _names(probability.children)
                if treatment in children:
                    probability_variables = dict.fromkeys((*children, *_names(probability.parents)))
                    if treatment not in probability_variables:
                        continue
                    strata = tuple(
                        name for name in probability_variables if name not in {treatment, outcome}
                    )
                    strata_to_check.add(strata)
            visit(current.numerator)
            visit(current.denominator)
        elif isinstance(current, Product):
            for item in current.expressions:
                visit(item)
        elif isinstance(current, Sum):
            visit(current.expression)

    visit(expression)
    supported_data = data
    if "prob" in data.columns:
        supported_data = data.loc[data["prob"] > 0]
    for strata in strata_to_check:
        missing = set(strata) - set(data.columns)
        if missing:
            raise ValueError(f"missing required columns: {sorted(missing)}")
        groups = (
            [((), supported_data)]
            if not strata
            else supported_data.groupby(list(strata), dropna=False, sort=False)
        )
        for stratum, group in groups:
            observed = set(group[treatment].dropna().unique())
            absent = [level for level in treatment_levels if level not in observed]
            if absent:
                raise DistributionEstimationError(
                    "positivity violation: treatment levels "
                    f"{absent!r} are absent in stratum {stratum!r} of {strata!r}"
                )


@dataclass
class DistributionEstimator:
    """Configuration and entry point for homogeneous distribution estimation.

    axiomander:
        ensures: isinstance(result, DistributionEstimator)
        modifies: none
    """

    data: pd.DataFrame
    mode: Literal["continuous", "discrete"] = "discrete"
    backend: ContinuousBackend | DiscreteBackend | None = None
    bounds: Mapping[str, tuple[float, float]] | None = None
    profiler: EstimationProfiler | None = None
    marginalization: Literal["adaptive_quadrature", "fixed_quadrature"] = "adaptive_quadrature"
    legendre_degree: int = 16

    def evaluate(self, expression: Expression):
        """Evaluate one expression using this estimator's configured mode.

        Args:
            expression: y0 expression to evaluate.

        Returns:
            A discrete probability table or continuous callable density.

        axiomander:
            requires: isinstance(expression, Expression)
            ensures: result is a pandas.DataFrame if self.mode == 'discrete' else callable(result)
            modifies: none
        """
        return evaluate_probability_expression(
            expression,
            self.data,
            mode=self.mode,
            backend=self.backend,
            bounds=self.bounds,
            profiler=self.profiler,
            marginalization=self.marginalization,
            legendre_degree=self.legendre_degree,
        )


@overload
def evaluate_probability_expression(  # noqa: D418
    expression: Expression,
    data: pd.DataFrame,
    *,
    mode: Literal["discrete"] = "discrete",
    backend: DiscreteBackend | None = None,
    bounds: Mapping[str, tuple[float, float]] | tuple[float, float] | None = None,
    profiler: EstimationProfiler | None = None,
    marginalization: Literal["adaptive_quadrature", "fixed_quadrature"] = "adaptive_quadrature",
    legendre_degree: int = 16,
) -> pd.DataFrame:
    """Return the discrete probability table for an expression."""


@overload
def evaluate_probability_expression(  # noqa: D418
    expression: Expression,
    data: pd.DataFrame,
    *,
    mode: Literal["continuous"],
    backend: ContinuousBackend | None = None,
    bounds: Mapping[str, tuple[float, float]] | tuple[float, float] | None = None,
    profiler: EstimationProfiler | None = None,
    marginalization: Literal["adaptive_quadrature", "fixed_quadrature"] = "adaptive_quadrature",
    legendre_degree: int = 16,
) -> _CallableDensity:
    """Return a callable continuous density for an expression."""


@overload
def evaluate_probability_expression(  # noqa: D418
    expression: Expression,
    data: pd.DataFrame,
    *,
    mode: Literal["continuous", "discrete"],
    backend: ContinuousBackend | DiscreteBackend | None = None,
    bounds: Mapping[str, tuple[float, float]] | tuple[float, float] | None = None,
    profiler: EstimationProfiler | None = None,
    marginalization: Literal["adaptive_quadrature", "fixed_quadrature"] = "adaptive_quadrature",
    legendre_degree: int = 16,
) -> pd.DataFrame | _CallableDensity:
    """Return the table or density selected by the requested mode."""


def evaluate_probability_expression(
    expression: Expression,
    data: pd.DataFrame,
    *,
    mode: Literal["continuous", "discrete"] = "discrete",
    backend: ContinuousBackend | DiscreteBackend | None = None,
    bounds: Mapping[str, tuple[float, float]] | tuple[float, float] | None = None,
    profiler: EstimationProfiler | None = None,
    marginalization: Literal["adaptive_quadrature", "fixed_quadrature"] = "adaptive_quadrature",
    legendre_degree: int = 16,
):
    """Evaluate a normalized y0 expression as a table or density callable.

    Args:
        expression: y0 expression to evaluate.
        data: Observations or weighted probability rows.
        mode: ``"discrete"`` for a table or ``"continuous"`` for a density.
        backend: Optional continuous density backend.
        bounds: Integration bounds for continuous summation.
        profiler: Optional timing collector.
        marginalization: Integration strategy for continuous sums. ``"adaptive_quadrature"``
            uses SciPy's adaptive ``nquad`` integration; ``"fixed_quadrature"`` uses a
            tensor-product Gauss-Legendre grid. Only used for continuous density mode.
        legendre_degree: Number of Legendre nodes per integrated variable. Only used for continuous
            density mode.

    Returns:
        A probability DataFrame in discrete mode, otherwise a callable density.

    axiomander:
        requires: isinstance(expression, Expression); isinstance(data, pd.DataFrame); mode in {'discrete', 'continuous'}
        ensures: result is a pandas.DataFrame if mode == 'discrete' else callable(result)
        modifies: none
    """
    expression = normalize_expression(expression, profiler=profiler)
    if mode == "discrete":
        if isinstance(backend, (KDEpyKDE, SciPyGaussianKDE, SklearnKDE, StatsmodelsKDE)):
            raise TypeError("a continuous backend cannot be used in discrete mode")
        if backend is None:
            backend = PluginDiscreteBackend()
        discrete_backend = cast(DiscreteBackend, backend)
        with _measure(profiler, "discrete.evaluate", rows=len(data)):
            if callable(getattr(backend, "fit_network", None)):
                with _measure(profiler, "discrete.fit_network", rows=len(data)):
                    cast(Any, backend).fit_network(data)
            return _discrete_eval(expression, data, discrete_backend)
    if mode == "continuous":
        if marginalization not in {"adaptive_quadrature", "fixed_quadrature"}:
            raise ValueError("marginalization must be 'adaptive_quadrature' or 'fixed_quadrature'")
        legendre_degree = _validate_legendre_degree(legendre_degree)
        if isinstance(backend, (PluginDiscreteBackend, PgmpyDiscreteBackend)):
            raise TypeError("a discrete backend cannot be used in continuous mode")
        if backend is None:
            backend = KDEpyKDE()
        continuous_backend = cast(ContinuousBackend, backend)
        with _measure(profiler, "continuous.evaluate", rows=len(data)):
            return _continuous_eval(
                expression,
                data,
                continuous_backend,
                bounds,
                profiler,
                marginalization,
                legendre_degree,
            )
    raise ValueError("mode must be 'discrete' or 'continuous'")


def _variable_name(variable: str | Variable) -> str:
    """Return a string name from a string or y0 variable."""
    return variable.name if isinstance(variable, Variable) else variable


def _validate_bounds(bounds: tuple[float, float] | None) -> tuple[float, float]:
    """Validate ordered integration bounds, allowing either infinite endpoint."""
    if bounds is None:
        raise ValueError("outcome bounds are required for continuous expectation")
    if len(bounds) != 2 or np.any(np.isnan(bounds)):
        raise ValueError("outcome bounds must contain two non-NaN values")
    lower, upper = map(float, bounds)
    if lower >= upper:
        raise ValueError("outcome bounds must be increasing")
    return lower, upper


def _resolve_data_bounds(
    bounds: tuple[float, float], data: pd.DataFrame, variable: str
) -> tuple[float, float]:
    """Resolve infinite KDE endpoints to the observed finite data support."""
    lower, upper = bounds
    values = data[variable].to_numpy(dtype=float)
    if not np.isfinite(values).all() or values.size == 0:
        raise ValueError(f"continuous variable {variable!r} must contain finite values")
    if lower == -np.inf:
        lower = float(values.min())
    if upper == np.inf:
        upper = float(values.max())
    if not lower < upper:
        raise ValueError(f"continuous bounds for {variable!r} must span a non-empty range")
    return float(lower), float(upper)


def estimate_expectation(
    evaluated: pd.DataFrame | Callable[..., float | np.ndarray],
    outcome: str | Variable,
    *,
    bounds: tuple[float, float] | None = None,
    evaluation_values: Mapping[str, float] | None = None,
    profiler: EstimationProfiler | None = None,
    legendre_degree: int = 64,
) -> float:
    """Estimate an outcome expectation from an evaluated distribution.

    Args:
        evaluated: Probability table or callable density.
        outcome: Outcome column or variable.
        bounds: Continuous integration bounds.
        evaluation_values: Values for any remaining density variables.
        profiler: Optional timing collector.
        legendre_degree: Number of Legendre nodes used for quadrature.

    Returns:
        The normalized expected value of ``outcome``.

    ``evaluated`` must be a probability table or callable density returned by
    :func:`evaluate_probability_expression`. Continuous expectations use bounded
    numerical quadrature. Any free density variables other than ``outcome`` must
    be supplied in ``evaluation_values``.
    """
    outcome_name = _variable_name(outcome)
    if isinstance(evaluated, pd.DataFrame):
        if bounds is not None:
            raise ValueError("bounds are only valid for continuous densities")
        with _measure(profiler, "discrete.expectation", rows=len(evaluated)):
            table: pd.DataFrame = evaluated
            if evaluation_values:
                unknown = set(evaluation_values) - (set(table.columns) - {"prob"})
                if unknown:
                    raise ValueError(
                        f"evaluation values contain unknown variables: {sorted(unknown)}"
                    )
                for name, value in evaluation_values.items():
                    table = cast(pd.DataFrame, table[table[name] == value])
                if table.empty:
                    raise DistributionEstimationError(
                        "probability table has no mass at the requested evaluation values"
                    )
                mass = float(cast(Any, table["prob"].sum()))
                if not np.isfinite(mass) or mass <= 0:
                    raise DistributionEstimationError(
                        "probability table has no positive mass at the requested evaluation values"
                    )
                table = table.copy()
                table["prob"] /= mass
            return _discrete_expectation(cast(pd.DataFrame, table), outcome_name)
    if not callable(evaluated) or not hasattr(evaluated, "variables"):
        raise TypeError("evaluated must be a probability table or density callable")
    lower, upper = _validate_bounds(bounds)
    return _continuous_expectation(
        evaluated,
        outcome_name,
        bounds=(lower, upper),
        evaluation_values=evaluation_values,
        profiler=profiler,
        legendre_degree=legendre_degree,
    )


def _discrete_expectation(table: pd.DataFrame, outcome_name: str) -> float:
    """Calculate an expectation from a probability table.

    Args:
        table: Table containing the outcome and ``prob`` columns.
        outcome_name: Name of the outcome column.

    Returns:
        The probability-weighted outcome mean.
    """
    if outcome_name not in table:
        raise ValueError("identified expression does not contain the outcome")
    return float((table[outcome_name] * table["prob"]).sum())


def _continuous_expectation(
    density: Callable[..., float | np.ndarray],
    outcome_name: str,
    *,
    bounds: tuple[float, float],
    evaluation_values: Mapping[str, float] | None = None,
    profiler: EstimationProfiler | None = None,
    legendre_degree: int = 64,
) -> float:
    """Calculate an expectation with vectorized Gauss-Legendre quadrature.

    Args:
        density: Callable density with a ``variables`` tuple.
        outcome_name: Name of the integrated outcome variable.
        bounds: Finite or infinite integration bounds.
        evaluation_values: Fixed values for non-outcome variables.
        profiler: Optional timing collector.

    Returns:
        The density-normalized expected outcome.
    """
    lower, upper = bounds
    variables = tuple(cast(_DensityWithVariables, density).variables)
    if outcome_name not in variables:
        raise ValueError("identified expression does not contain the outcome")
    supplied = {} if evaluation_values is None else dict(evaluation_values)
    unexpected = set(supplied) - set(variables)
    if unexpected:
        raise ValueError(f"evaluation values contain unknown variables: {sorted(unexpected)}")
    remaining = set(variables) - {outcome_name}
    free_variables = remaining - set(supplied)

    from numpy.polynomial.legendre import leggauss

    nodes, node_weights = leggauss(_validate_legendre_degree(legendre_degree))
    if np.isfinite(lower) and np.isfinite(upper):
        midpoint = (lower + upper) / 2.0
        half_width = (upper - lower) / 2.0
        values = midpoint + half_width * nodes
        weights = half_width * node_weights
    elif not np.isfinite(lower) and not np.isfinite(upper):
        # Map (-1, 1) to the real line with x = tan(pi * u), u in (-1/2, 1/2).
        u = nodes / 2.0
        values = np.tan(np.pi * u)
        weights = node_weights * (np.pi / 2.0) / np.cos(np.pi * u) ** 2
    elif np.isfinite(lower):
        # Map (-1, 1) to [lower, inf) with x = lower + u / (1 - u).
        u = (nodes + 1.0) / 2.0
        values = lower + u / (1.0 - u)
        weights = node_weights / (2.0 * (1.0 - u) ** 2)
    else:
        # Map (-1, 1) to (-inf, upper] by reflecting the half-line mapping.
        u = (nodes + 1.0) / 2.0
        values = upper - (1.0 - u) / u
        weights = node_weights / (2.0 * u**2)
    with _measure(
        profiler,
        "continuous.expectation.quadrature",
        bounds=bounds,
        nodes=len(values),
    ):
        point = {outcome_name: values, **supplied}
        for free_variable in free_variables:
            point[free_variable] = values
        try:
            density_values = np.asarray(density(**point), dtype=float).reshape(-1)
        except (TypeError, ValueError):
            density_values = np.asarray(
                [
                    density(
                        **{
                            **supplied,
                            outcome_name: value,
                            **dict.fromkeys(free_variables, value),
                        }
                    )
                    for value in values
                ],
                dtype=float,
            )
    if density_values.shape != values.shape:
        raise DistributionEstimationError("density returned an unexpected number of values")
    if not np.isfinite(density_values).all() or (density_values < 0).any():
        raise DistributionEstimationError("density returned a non-finite or negative value")
    mass = float(np.sum(weights * density_values))
    result = float(np.sum(weights * values * density_values))
    if not np.isfinite(mass) or mass <= 0:
        raise DistributionEstimationError(
            "outcome density has no positive mass in the supplied bounds"
        )
    if not np.isfinite(result):
        raise DistributionEstimationError("outcome expectation is not finite")
    return float(result / mass)


def estimate_ate(
    expression: Expression,
    data: pd.DataFrame,
    treatment: str | Variable,
    outcome: str | Variable,
    treatment_levels: tuple[object, object],
    *,
    mode: Literal["continuous", "discrete"] = "discrete",
    backend: ContinuousBackend | DiscreteBackend | None = None,
    outcome_bounds: tuple[float, float] | None = None,
    profiler: EstimationProfiler | None = None,
    marginalization: Literal["adaptive_quadrature", "fixed_quadrature"] = "adaptive_quadrature",
    legendre_degree: int = 16,
) -> float:
    """Estimate an ATE as the difference between two interventional expectations.

    Args:
        expression: Interventional y0 expression for the outcome distribution.
        data: Observed data used for estimation.
        treatment: Treatment column or variable.
        outcome: Outcome column or variable.
        treatment_levels: Control and treatment values, in that order.
        mode: Discrete table or continuous density estimation mode.
        backend: Optional continuous density backend.
        outcome_bounds: Bounds for continuous outcome integration.
        profiler: Optional timing collector.
        marginalization: Integration strategy for continuous sums. ``"adaptive_quadrature"``
            uses SciPy's adaptive ``nquad`` integration; ``"fixed_quadrature"`` uses a
            tensor-product Gauss-Legendre grid.
        legendre_degree: Number of Legendre nodes used for both integrations.

    Returns:
        The expectation at the second treatment level minus the first.

    axiomander:
        requires: isinstance(expression, Expression); isinstance(data, pd.DataFrame); len(treatment_levels) == 2
        ensures: isinstance(result, float)
        modifies: none
    """
    if len(treatment_levels) != 2:
        raise ValueError("treatment_levels must contain exactly two values")
    treatment_name = _variable_name(treatment)
    outcome_name = _variable_name(outcome)
    if treatment_name not in data or outcome_name not in data:
        raise ValueError("treatment and outcome must be data columns")
    if mode == "discrete":
        evaluated = evaluate_probability_expression(
            expression,
            data,
            mode=mode,
            backend=backend,
            profiler=profiler,
            marginalization=marginalization,
            legendre_degree=legendre_degree,
        )
        if not isinstance(evaluated, pd.DataFrame):
            raise TypeError(
                f"Output of discrete probability evaluation should be dataframe not {type(evaluated)}."
            )
        if not isinstance(backend, PgmpyDiscreteBackend):
            _validate_discrete_treatment_positivity(
                expression, data, treatment_name, outcome_name, treatment_levels
            )
        estimates: list[float] = []
        for level in treatment_levels:
            if treatment_name in evaluated:
                subset = evaluated[evaluated[treatment_name] == level].copy()
                if subset.empty:
                    raise ValueError(f"no observations at treatment level {level!r}")
                mass = float(cast(Any, subset["prob"].sum()))
                if not np.isfinite(mass) or mass <= 0:
                    raise DistributionEstimationError(
                        f"identified distribution has no positive mass at treatment level {level!r}"
                    )
                subset["prob"] /= mass
            else:
                subset = evaluated
            estimates.append(
                estimate_expectation(cast(pd.DataFrame, subset), outcome, profiler=profiler)
            )
        return float(estimates[1] - estimates[0])
    if mode == "continuous":
        expression_bounds: dict[str, tuple[float, float]] = {
            outcome_name: _resolve_data_bounds(
                _validate_bounds(outcome_bounds), data, outcome_name
            ),
        }
        for name in _names(expression.get_variables()):
            if name == outcome_name:
                continue
            if name not in data:
                raise ValueError(f"missing required columns: {[name]}")
            variable_values = data[name].to_numpy(dtype=float)
            if (
                not np.isfinite(variable_values).all()
                or variable_values.min() >= variable_values.max()
            ):
                raise ValueError(f"continuous variable {name!r} must have finite variation")
            expression_bounds[name] = (float(variable_values.min()), float(variable_values.max()))
        evaluated = evaluate_probability_expression(
            expression,
            data,
            mode=mode,
            backend=backend,
            bounds=expression_bounds,
            profiler=profiler,
            marginalization=marginalization,
            legendre_degree=legendre_degree,
        )
        bounds = expression_bounds[outcome_name]
        extra_variables = tuple(
            name for name in evaluated.variables if name not in {outcome_name, treatment_name}
        )
        if extra_variables:
            raise ValueError(
                "continuous ATE requires expression marginalization to be one-dimensional "
                f"over {outcome_name!r} and {treatment_name!r}; "
                f"found extra variables {extra_variables!r}"
            )
        has_treatment = treatment_name in evaluated.variables
        values = []
        for level in treatment_levels:
            level_float = float(cast(Any, level))
            values.append(
                estimate_expectation(
                    evaluated,
                    outcome,
                    bounds=bounds,
                    evaluation_values=({treatment_name: level_float} if has_treatment else None),
                    profiler=profiler,
                    legendre_degree=legendre_degree,
                )
            )
        return float(values[1] - values[0])
    raise ValueError("mode must be 'discrete' or 'continuous'")
