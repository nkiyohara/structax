"""Multi-axis linear maps as canonical contractions of typed generators."""

from ..backends import register_kinds
from .diff import hvp_hypergraph, jvp_hypergraph, punch_hole, vjp_hypergraph, wire_vjp
from .einsum import as_operator, einsum, mean, sum
from .evaluate import evaluate_dense
from .generators import Factor, Spider
from .hypergraph import OpenHypergraph, diag, spider
from .norms import norm_bound
from .space import Axis, Signature, Space
from .topology import Bond, Component, Connectivity

register_kinds(Factor, Spider, OpenHypergraph)

compose = OpenHypergraph.compose
tensor = OpenHypergraph.tensor
diagonal = OpenHypergraph.diagonal
trace = OpenHypergraph.trace
partial_trace = OpenHypergraph.partial_trace
axis_sum = OpenHypergraph.axis_sum
hadamard = OpenHypergraph.hadamard
rowwise_kron = OpenHypergraph.rowwise_kron
batch_diagonal = OpenHypergraph.batch_diagonal

__all__ = [
    "Axis",
    "Bond",
    "Component",
    "Connectivity",
    "Factor",
    "OpenHypergraph",
    "Signature",
    "Space",
    "Spider",
    "as_operator",
    "axis_sum",
    "batch_diagonal",
    "compose",
    "diag",
    "diagonal",
    "einsum",
    "evaluate_dense",
    "hadamard",
    "hvp_hypergraph",
    "jvp_hypergraph",
    "norm_bound",
    "partial_trace",
    "punch_hole",
    "rowwise_kron",
    "spider",
    "mean",
    "sum",
    "tensor",
    "trace",
    "vjp_hypergraph",
    "wire_vjp",
]
