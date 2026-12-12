"""Full E. coli topology smoke regression, not biological validation."""

from pathlib import Path
from typing import cast

import networkx as nx
import numpy as np
import pandas as pd
import pytest
from pgmpy.factors.discrete import DiscreteFactor, TabularCPD
from pgmpy.inference import VariableElimination
from pgmpy.models import DiscreteBayesianNetwork
from y0.dsl import Fraction, Probability, Product, Sum, Variable
from y0.graph import NxMixedGraph

from nocap.cyclic_id import identify_causal_query
from nocap.estimation import PgmpyDiscreteBackend, evaluate_probability_expression
from nocap.estimation.distribution import normalize_expression


def test_full_ecoli_background_discrete_smoke(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fit the real graph and evaluate huge symbolic marginals without materializing them."""
    graph_path = (
        Path(__file__).resolve().parents[1]
        / "notebooks/Ecoli_Analysis_Notebooks/ecoli_full_network_no_small_rna.graphml"
    )
    graph = nx.DiGraph(nx.read_graphml(graph_path))
    background = dict.fromkeys(
        ("gadE", "gadX", "fur", "rpoH", "rpoD", "nac", "crp", "fliZ", "arcA"), 0
    )
    assert set(background) <= set(graph)
    # Match validate_cyclic_effect_discrete.py: fixed background nodes are removed,
    # not retained as constant observed columns in the estimation graph.
    graph.remove_nodes_from(background)
    assert len(graph) == 2967

    expression = identify_causal_query(graph, interventions={"rpoS"}, outcomes={"soxS"})
    normalized = normalize_expression(expression)
    assert isinstance(normalized, Sum)
    assert len(normalized.ranges) == 17
    assert isinstance(normalized.expression, Fraction)
    leaves = []
    for side in (normalized.expression.numerator, normalized.expression.denominator):
        assert isinstance(side, Product)
        assert all(isinstance(term, Probability) and not term.parents for term in side.expressions)
        leaves.extend(side.expressions)
    assert max(len(term.children) for term in leaves) >= 1000

    nodes = sorted(graph)
    mixed_graph = NxMixedGraph.from_edges(
        nodes=[Variable(node) for node in nodes],
        directed=[(Variable(source), Variable(target)) for source, target in graph.edges],
    )
    # Arbitrary synthetic observations exercise fitting, not a biological model.
    # Both states are guaranteed for every gene despite the tiny sample size.
    samples = np.random.default_rng(2026).integers(0, 2, size=(32, len(nodes)))
    samples[0, :] = 0
    samples[1, :] = 1
    data = pd.DataFrame(samples, columns=nodes)
    backend = PgmpyDiscreteBackend(
        mixed_graph,
        method="Bayesian",
        estimator_kwargs={"prior_type": "dirichlet", "pseudo_counts": 1, "n_jobs": 1},
    )
    fit_network = backend.fit_network
    fit_calls = 0

    def counted_fit(observed_data: pd.DataFrame) -> None:
        nonlocal fit_calls
        fit_calls += 1
        fit_network(observed_data)

    query_scopes = []
    fit = backend.fit

    def guarded_fit(observed_data, variables):
        variables = tuple(variables)
        query_scopes.append(variables)
        assert len(variables) <= 20, "attempted to query a giant ancestral marginal"
        return fit(observed_data, variables)

    product_scopes = []
    product = DiscreteFactor.product

    def guarded_product(self, other, inplace=True):
        scope = set(self.variables)
        if isinstance(other, DiscreteFactor):
            scope.update(other.variables)
        product_scopes.append(len(scope))
        # Binary factors: at most 2**20 entries (8 MiB of float64 values).
        assert len(scope) <= 20, "attempted to materialize an oversized factor product"
        return product(self, other, inplace=inplace)

    monkeypatch.setattr(backend, "fit_network", counted_fit)
    monkeypatch.setattr(backend, "fit", guarded_fit)
    monkeypatch.setattr(DiscreteFactor, "product", guarded_product)

    result = evaluate_probability_expression(expression, data, backend=backend)

    assert fit_calls == 1
    assert backend.model is not None
    model = cast(DiscreteBayesianNetwork, backend.model)
    assert set(model.nodes()) == set(graph)
    assert max(degree for _, degree in model.in_degree()) == 17
    cpds = [cast(TabularCPD | None, model.get_cpds(node)) for node in model.nodes()]
    assert all(cpd is not None and np.all(cpd.values > 0) for cpd in cpds)
    assert query_scopes == []
    assert product_scopes
    assert isinstance(result, pd.DataFrame)
    assert set(result.columns) == {"rpoS", "soxS", "prob"}
    assert len(result) == 4
    assert set(map(tuple, result[["rpoS", "soxS"]].to_numpy())) == {
        (0, 0), (0, 1), (1, 0), (1, 1)
    }
    assert np.isfinite(result["prob"]).all()
    assert result["prob"].between(0, 1).all()
    treatment_masses = cast(pd.Series, result.groupby("rpoS")["prob"].sum())
    np.testing.assert_allclose(np.asarray(treatment_masses), [1.0, 1.0])

    # Independent oracle: truncate incoming treatment edges, discard irrelevant
    # nodes, and run pgmpy inference on the remaining fitted CPDs without refitting.
    intervened = cast(DiscreteBayesianNetwork, model.do(["rpoS"]))
    relevant = nx.ancestors(intervened, "soxS") | {"rpoS", "soxS"}
    truncated = DiscreteBayesianNetwork(intervened.subgraph(relevant).edges())
    truncated.add_nodes_from(relevant)
    truncated.add_cpds(
        *(cast(TabularCPD, intervened.get_cpds(node)).copy() for node in relevant)
    )
    assert len(truncated) == 19  # 18 surviving CPDs plus the fixed treatment.
    assert truncated.check_model()
    inference = VariableElimination(truncated)
    actual = result.set_index(["rpoS", "soxS"])["prob"]
    for treatment in (0, 1):
        expected = cast(
            DiscreteFactor,
            inference.query(
                variables=["soxS"], evidence={"rpoS": treatment}, show_progress=False
            ),
        )
        for outcome in (0, 1):
            assert actual.loc[treatment, outcome] == pytest.approx(
                expected.get_value(soxS=outcome), rel=1e-10, abs=1e-12
            )
