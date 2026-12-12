"""Tests for discrete probability backend implementations."""

import sys
import types
from itertools import pairwise, product
from typing import cast

import numpy as np
import pandas as pd
import pytest
from y0.dsl import Fraction, P, Product, Sum, Variable
from y0.graph import NxMixedGraph

from nocap.estimation import (
    DistributionEstimationError,
    PgmpyDiscreteBackend,
    PluginDiscreteBackend,
    evaluate_probability_expression,
)
from nocap.estimation.distribution import (
    _factor_eval,
    _factor_to_table,
    _factorize_ancestral_marginal_fraction,
)


def test_plugin_backend_preserves_state_order_and_requested_variable_order() -> None:
    """Construct a factor with states and axes matching the requested order."""
    data = pd.DataFrame({"X": [1, 0, 1], "Y": ["b", "a", "a"]})

    factor = PluginDiscreteBackend().fit(data, ("Y", "X"))

    assert factor.variables == ["Y", "X"]
    assert factor.state_names == {"Y": ["b", "a"], "X": [1, 0]}


def test_plugin_backend_keeps_weighted_probability_semantics() -> None:
    """Aggregate repeated weighted rows into a normalized joint factor."""
    data = pd.DataFrame({"X": [0, 0, 1], "prob": [1.0, 2.0, 1.0]})

    table = cast(pd.DataFrame, evaluate_probability_expression(P("X"), data)).set_index("X")

    assert table.loc[0, "prob"] == pytest.approx(0.75)
    assert table.loc[1, "prob"] == pytest.approx(0.25)


def test_pgmpy_backend_fits_once_and_queries_expression(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fit a DAG once for an expression with multiple probability leaves."""
    module = types.ModuleType("nocap.acyclification")
    monkeypatch.setattr(
        module, "acyclification", lambda graph, acyclification_type="dag": graph, raising=False
    )
    monkeypatch.setitem(sys.modules, "nocap.acyclification", module)
    x, y, z = Variable("X"), Variable("Y"), Variable("Z")
    graph = NxMixedGraph.from_edges(nodes=[x, y, z], directed=[(x, y)])
    backend = PgmpyDiscreteBackend(graph)
    fit_calls = 0
    fit_network = backend.fit_network

    def counted_fit(data: pd.DataFrame) -> None:
        """Count network fits while invoking the original fitter."""
        nonlocal fit_calls
        fit_calls += 1
        fit_network(data)

    monkeypatch.setattr(backend, "fit_network", counted_fit)
    data = pd.DataFrame({"X": [0, 0, 1, 1], "Y": [0, 1, 1, 1], "Z": [1, 0, 1, 0]})

    result = cast(
        pd.DataFrame,
        evaluate_probability_expression(Product.safe([P("X"), P("Y")]), data, backend=backend),
    )

    assert fit_calls == 1
    assert backend.model is not None
    assert backend.model.check_model()
    assert "Z" in backend.model.nodes()
    assert set(result.columns) == {"X", "Y", "prob"}
    assert result["prob"].sum() == pytest.approx(1.0)


def test_pgmpy_backend_supports_belief_propagation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Use pgmpy's belief-propagation inference with the common query contract."""
    module = types.ModuleType("nocap.acyclification")
    monkeypatch.setattr(
        module, "acyclification", lambda graph, acyclification_type="dag": graph, raising=False
    )
    monkeypatch.setitem(sys.modules, "nocap.acyclification", module)
    x, y = Variable("X"), Variable("Y")
    graph = NxMixedGraph.from_edges(nodes=[x, y], directed=[(x, y)])
    data = pd.DataFrame({"X": [0, 0, 1, 1], "Y": [0, 1, 1, 1]})

    result = cast(
        pd.DataFrame,
        evaluate_probability_expression(
            P("Y"),
            data,
            backend=PgmpyDiscreteBackend(graph, inference_backend="belief_propagation"),
        ),
    )

    probabilities = result.set_index("Y")["prob"]
    assert probabilities.loc[0] == pytest.approx(0.25)
    assert probabilities.loc[1] == pytest.approx(0.75)


def test_pgmpy_ancestral_ratio_skips_belief_propagation_initialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use fitted CPDs without building BP's eager junction tree."""
    module = types.ModuleType("nocap.acyclification")
    monkeypatch.setattr(
        module, "acyclification", lambda graph, acyclification_type="dag": graph, raising=False
    )
    monkeypatch.setitem(sys.modules, "nocap.acyclification", module)
    x, y, z = Variable("X"), Variable("Y"), Variable("Z")
    graph = NxMixedGraph.from_edges(nodes=[x, y, z], directed=[(x, y), (y, z)])
    data = pd.DataFrame(
        {
            "X": [0, 0, 1, 1, 0, 1],
            "Y": [0, 1, 1, 1, 0, 0],
            "Z": [1, 0, 1, 1, 0, 0],
        }
    )
    backend = PgmpyDiscreteBackend(graph, inference_backend="belief_propagation")
    expression = Sum.safe(Fraction(P("X", "Y", "Z"), P("X", "Y")), "Y")

    result = evaluate_probability_expression(expression, data, backend=backend)

    assert backend.model is not None
    assert backend.model.check_model()
    assert backend._inference is None
    assert set(result.columns) == {"Z", "prob"}
    assert np.isfinite(result["prob"]).all()
    assert bool(result["prob"].ge(0).all())


def test_pgmpy_backend_uses_separate_marginal_for_single_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Use joint=False only where the requested result is a single-variable marginal."""
    module = types.ModuleType("nocap.acyclification")
    monkeypatch.setattr(
        module, "acyclification", lambda graph, acyclification_type="dag": graph, raising=False
    )
    monkeypatch.setitem(sys.modules, "nocap.acyclification", module)
    x, y = Variable("X"), Variable("Y")
    graph = NxMixedGraph.from_edges(nodes=[x, y], directed=[(x, y)])
    backend = PgmpyDiscreteBackend(graph)
    data = pd.DataFrame({"X": [0, 0, 1, 1], "Y": [0, 1, 1, 1]})
    fit_network = backend.fit_network
    query_joint_modes = []

    def fit_and_record_queries(observed_data: pd.DataFrame) -> None:
        """Fit once, then record requested pgmpy query return modes."""
        fit_network(observed_data)
        inference = backend._inference
        query = inference.query

        def record_query(*args, **kwargs):
            query_joint_modes.append(kwargs["joint"])
            return query(*args, **kwargs)

        inference.query = record_query

    monkeypatch.setattr(backend, "fit_network", fit_and_record_queries)

    marginal = backend.fit(data, ("Y",))
    joint = backend.fit(data, ("X", "Y"))

    assert marginal.variables == ["Y"]
    assert joint.variables == ["X", "Y"]
    assert query_joint_modes == [False, True]


def test_pgmpy_factorizes_summed_ancestral_marginal_ratio(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancel nested ancestral joints into local CPTs before summing variables."""
    module = types.ModuleType("nocap.acyclification")
    monkeypatch.setattr(
        module, "acyclification", lambda graph, acyclification_type="dag": graph, raising=False
    )
    monkeypatch.setitem(sys.modules, "nocap.acyclification", module)
    x, y, z = Variable("X"), Variable("Y"), Variable("Z")
    graph = NxMixedGraph.from_edges(nodes=[x, y, z], directed=[(x, y), (y, z)])
    data = pd.DataFrame(
        {
            "X": [0, 0, 1, 1, 1, 0],
            "Y": [0, 1, 1, 1, 0, 0],
            "Z": [1, 0, 1, 1, 0, 0],
        }
    )
    backend = PgmpyDiscreteBackend(graph)
    baseline = backend.fit_network
    joint_modes = []

    def fit_and_record_queries(observed_data: pd.DataFrame) -> None:
        """Track joint queries made after fitting the BN."""
        baseline(observed_data)
        inference = backend._inference
        query = inference.query

        def record_query(*args, **kwargs):
            joint_modes.append(kwargs["joint"])
            return query(*args, **kwargs)

        inference.query = record_query

    monkeypatch.setattr(backend, "fit_network", fit_and_record_queries)
    expression = Sum.safe(
        Fraction(
            Product.safe([P("X", "Y", "Z"), P("X", "Y")]),
            P("X", "Y"),
        ),
        "Y",
    )

    result = _factor_eval(expression, data, backend)

    assert set(result.variables) == {"X", "Z"}
    assert joint_modes == []
    inference = backend._inference
    backend._inference = None
    expected = backend.fit(data, ("X", "Z"))
    backend._inference = inference
    pd.testing.assert_frame_equal(
        _factor_to_table(result, ("X", "Z")), _factor_to_table(expected, ("X", "Z"))
    )


def test_pgmpy_backend_rejects_unknown_inference_backend() -> None:
    """Require inference backend names to be explicit and supported."""
    graph = NxMixedGraph.from_edges(nodes=[Variable("X")], directed=[])

    with pytest.raises(ValueError, match="inference_backend"):
        PgmpyDiscreteBackend(graph, inference_backend="unknown")  # type: ignore[arg-type]


@pytest.fixture
def ancestral_backend():
    """Fit a nonuniform chain with named, nonbinary states and an isolated root."""
    nodes = [Variable(name) for name in ("A", "B", "C", "U")]
    graph = NxMixedGraph.from_edges(
        nodes=nodes, directed=[(nodes[0], nodes[1]), (nodes[1], nodes[2])]
    )
    rows = []
    for a, b, c, u in product(("high", "low"), (2, 0, 1), (True, False), ("on", "off")):
        rows.extend([(a, b, c, u)] * (1 + b + (a == "high") + 2 * c))
    data = pd.DataFrame(rows, columns=[node.name for node in nodes])
    backend = PgmpyDiscreteBackend(graph)
    backend.fit_network(data)
    return data, backend


class _DirectInferenceBackend:
    """Use the general evaluator with the very same fitted pgmpy distribution."""

    def __init__(self, backend):
        self.backend = backend

    def fit(self, data, variables):
        return self.backend.fit(data, variables)


@pytest.mark.parametrize(
    "expression",
    [
        Fraction(P("A", "B", "C"), P("A", "B")),
        Fraction(P("A", "B", "C", "U"), P("U")),
        Product((Fraction(P("A", "B"), P("A")), Fraction(P("A", "B", "C"), P("A", "B")), P("A"))),
        Sum.safe(
            Product(
                (Fraction(P("A", "B"), P("A")), Fraction(P("A", "B", "C"), P("A", "B")), P("A"))
            ),
            ["A", "B"],
        ),
        Sum.safe(Fraction(P("A", "B", "C"), P("A", "B")), ["A", "B"]),
        Sum.safe(Fraction(Product.safe([P("A", "B"), P("A", "C", "B")]), P("A", "B")), "B"),
        Fraction(P("A", "B", "C"), Fraction(P("A", "B"), P("A"))),
        Sum.safe(Fraction(P("A", "B", "C", "U"), P("U")), "U"),
        Sum.safe(Fraction(P("A", "B", "C"), P("A")), ["B", "C", "absent"]),
        Sum.safe(
            Product((Sum.safe(Fraction(P("A", "B", "U"), P("U")), "B"), P("C"))),
            ["A", "U"],
        ),
    ],
)
def test_ancestral_ratios_match_direct_inference(ancestral_backend, expression, monkeypatch):
    """Cancel CPTs before multiplying, preserving states and sum multiplicities."""
    data, backend = ancestral_backend
    expected = _factor_eval(expression, data, _DirectInferenceBackend(backend))

    query = backend._inference.query

    def reject_query(*args, **kwargs):
        assert len(kwargs["variables"]) == 1, "ancestral ratio must not query a joint marginal"
        return query(*args, **kwargs)

    monkeypatch.setattr(backend._inference, "query", reject_query)
    actual = _factor_eval(expression, data, backend)
    names = tuple(sorted(expected.variables))
    pd.testing.assert_frame_equal(
        _factor_to_table(actual, names), _factor_to_table(expected, names)
    )


@pytest.mark.parametrize(
    "expression",
    [
        Fraction(P("B", "C"), P("B")),  # Neither set is ancestral.
        Fraction(P("A", "B", "C"), P("B")),  # Only numerator is ancestral.
        Fraction(P("A", "B"), P("A", "U")),  # Ancestral, but not nested.
        Fraction(P("B", "C"), P("A")),  # Only denominator is ancestral.
        Fraction(P(Variable("C") | Variable("B")), P("A")),
    ],
)
def test_nonancestral_or_nonnested_ratios_fall_back(ancestral_backend, expression, monkeypatch):
    """Reject invalid structural identities and retain pgmpy inference results."""
    data, backend = ancestral_backend
    expected = _factor_eval(expression, data, _DirectInferenceBackend(backend))
    assert _factorize_ancestral_marginal_fraction(expression, data, backend) is None
    queries = []
    query = backend._inference.query

    def record_query(*args, **kwargs):
        queries.append(kwargs["variables"])
        return query(*args, **kwargs)

    monkeypatch.setattr(backend._inference, "query", record_query)
    actual = _factor_eval(expression, data, backend)
    assert queries
    names = tuple(sorted(expected.variables))
    pd.testing.assert_frame_equal(
        _factor_to_table(actual, names), _factor_to_table(expected, names)
    )


def test_ancestral_zero_mass_divisor_is_not_cancelled(ancestral_backend):
    """Preserve zero-over-zero cells instead of replacing them with positive CPTs."""
    data, backend = ancestral_backend
    cpd = backend.model.get_cpds("B")
    cpd.values[:, 0] = [1.0, 0.0, 0.0]
    expression = Sum.safe(Fraction(P("A", "B", "C"), P("A", "B")), "B")
    assert _factorize_ancestral_marginal_fraction(expression, data, backend) is None
    actual = _factor_eval(expression, data, backend)
    expected = _factor_eval(expression, data, _DirectInferenceBackend(backend))
    names = tuple(sorted(expected.variables))
    pd.testing.assert_frame_equal(
        _factor_to_table(actual, names), _factor_to_table(expected, names)
    )


def test_ancestral_fallback_preserves_errors(ancestral_backend):
    """Keep unknown-variable and zero-denominator exceptions in the general path."""
    data, backend = ancestral_backend
    with pytest.raises(ValueError, match="missing from pgmpy model"):
        _factor_eval(Fraction(P("missing", "A"), P("A")), data, backend)
    backend.model.get_cpds("U").values[:] = [1.0, 0.0]
    with pytest.raises(DistributionEstimationError, match="zero denominator"):
        _factor_eval(Fraction(P("A"), P("U")), data, backend)


def test_plugin_does_not_use_ancestral_optimization(monkeypatch):
    """Keep empirical evaluation independent of the BN-only rewrite."""
    from nocap.estimation import distribution

    def reject_optimization(*args, **kwargs):
        pytest.fail("plugin evaluation must not enter pgmpy optimization")

    monkeypatch.setattr(distribution, "_factorize_ancestral_marginal_fraction", reject_optimization)
    data = pd.DataFrame({"A": [0, 0, 1, 1], "B": [0, 1, 0, 1]})
    table = evaluate_probability_expression(Fraction(P("A", "B"), P("A")), data)
    probabilities_by_a = np.asarray(cast(pd.Series, table.groupby("A")["prob"].sum()))
    np.testing.assert_allclose(probabilities_by_a, 1.0)


def test_long_chain_eliminates_before_multiplication(monkeypatch):
    """A large joint ratio needs only width-three buckets in a binary chain."""
    from pgmpy.factors.discrete import DiscreteFactor

    nodes = [Variable(f"X{i:02d}") for i in range(40)]
    graph = NxMixedGraph.from_edges(nodes=nodes, directed=list(pairwise(nodes)))
    samples = np.random.default_rng(42).integers(0, 2, size=(64, len(nodes)))
    data = pd.DataFrame(samples, columns=[node.name for node in nodes])
    backend = PgmpyDiscreteBackend(graph, method="Bayesian")
    backend.fit_network(data)
    expression = Sum.safe(Fraction(P(*nodes), P(nodes[0])), nodes[1:-1])
    expected = backend.fit(data, (nodes[0].name, nodes[-1].name))
    expected.divide(backend.fit(data, (nodes[0].name,)), inplace=True)
    multiply = DiscreteFactor.product
    scopes = []

    def guarded_product(self, other, inplace=True):
        size = len(set(self.variables) | set(other.variables))
        scopes.append(size)
        assert size <= 3
        return multiply(self, other, inplace=inplace)

    def reject_query(*args, **kwargs):
        pytest.fail("chain elimination must not query its 40-variable joint")

    monkeypatch.setattr(DiscreteFactor, "product", guarded_product)
    monkeypatch.setattr(backend._inference, "query", reject_query)
    actual = _factor_eval(expression, data, backend)
    assert scopes
    names = (nodes[0].name, nodes[-1].name)
    pd.testing.assert_frame_equal(
        _factor_to_table(actual, names), _factor_to_table(expected, names)
    )


def test_pgmpy_backend_accepts_numpy_boolean_states(monkeypatch: pytest.MonkeyPatch) -> None:
    """Accept NumPy boolean states from latent binary simulation data."""
    module = types.ModuleType("nocap.acyclification")
    monkeypatch.setattr(
        module, "acyclification", lambda graph, acyclification_type="dag": graph, raising=False
    )
    monkeypatch.setitem(sys.modules, "nocap.acyclification", module)
    x, y = Variable("X"), Variable("Y")
    graph = NxMixedGraph.from_edges(nodes=[x, y], directed=[(x, y)])
    data = pd.DataFrame({"X": [False, False, True, True], "Y": [False, True, True, True]})

    result = cast(
        pd.DataFrame,
        evaluate_probability_expression(P("Y"), data, backend=PgmpyDiscreteBackend(graph)),
    )

    assert set(result["Y"]) == {False, True}
    assert result["prob"].sum() == pytest.approx(1.0)


def test_pgmpy_backend_rejects_weighted_data_and_non_em_latents(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject inputs and estimator choices incompatible with full-network fitting."""
    module = types.ModuleType("nocap.acyclification")
    monkeypatch.setattr(
        module, "acyclification", lambda graph, acyclification_type="dag": graph, raising=False
    )
    monkeypatch.setitem(sys.modules, "nocap.acyclification", module)
    x, y = Variable("X"), Variable("Y")
    graph = NxMixedGraph.from_edges(nodes=[x, y], undirected=[(x, y)])
    data = pd.DataFrame({"X": [0, 1], "Y": [1, 0]})

    with pytest.raises(ValueError, match="weighted 'prob'"):
        PgmpyDiscreteBackend(graph).fit_network(data.assign(prob=1.0))
    with pytest.raises(ValueError, match="require method='EM'"):
        PgmpyDiscreteBackend(graph, method="MLE").fit_network(data)


def test_pgmpy_backend_fits_bidirected_latent_parents_with_em(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Expand a bidirected edge to a latent parent and fit it using EM."""
    module = types.ModuleType("nocap.acyclification")
    module.__dict__["acyclification"] = lambda graph, acyclification_type="dag": graph
    monkeypatch.setitem(sys.modules, "nocap.acyclification", module)
    x, y = Variable("X"), Variable("Y")
    graph = NxMixedGraph.from_edges(nodes=[x, y], undirected=[(x, y)])
    data = pd.DataFrame({"X": [0, 0, 1, 1, 0, 1], "Y": [0, 1, 1, 0, 0, 1]})
    data.attrs["metadata"] = np.array([1, 2, 3])
    backend = PgmpyDiscreteBackend(
        graph,
        method="EM",
        estimator_kwargs={"max_iter": 2, "show_progress": False},
    )

    result = cast(pd.DataFrame, evaluate_probability_expression(P("X", "Y"), data, backend=backend))

    assert backend.model is not None
    assert len(backend.model.latents) == 1
    assert backend.model.check_model()
    assert result["prob"].sum() == pytest.approx(1.0)
    np.testing.assert_array_equal(data.attrs["metadata"], [1, 2, 3])
