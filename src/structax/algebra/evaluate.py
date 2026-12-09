"""Dense reference contraction for small incidence tables."""

from string import ascii_letters

from array_api_compat import array_namespace

from .. import kernels


def evaluate_dense(graph):
    """Return the tensor in codomain-then-domain order, including repeated free legs."""
    arrays = [factor.entries() for factor in graph._generators]
    operands = [factor.ports for factor in graph._generators]
    for w, wire in enumerate(graph.wires):
        if wire.weight is not None:
            arrays.append(wire.entries())
            operands.append((w,))

    like = arrays[0] if arrays else kernels.constant(value=1, dtype="real")
    xp = array_namespace(like)
    dtype = xp.result_type(*(x.dtype for x in arrays)) if arrays else like.dtype
    options = dict(dtype=dtype, device=getattr(like, "device", None))
    arrays = [xp.astype(x, dtype, copy=False) for x in arrays]
    output = []
    fresh = len(graph.wires)
    for w in graph.output_ports + graph.input_ports:
        size = graph.wires[w].axis.size
        if w in output:
            operands.append((w, fresh))
            arrays.append(xp.eye(size, **options))
            output.append(fresh)
            fresh += 1
        else:
            output.append(w)
    seen = {w for legs in operands for w in legs}
    for w in dict.fromkeys(output):
        if w not in seen:
            arrays.append(xp.ones((graph.wires[w].axis.size,), **options))
            operands.append((w,))

    if fresh > len(ascii_letters):
        raise ValueError("the dense reference evaluator supports at most 52 distinct indices")
    if not arrays:
        return like * graph.coefficient

    def labels(legs):
        return "".join(ascii_letters[w] for w in legs)

    equation = ",".join(map(labels, operands)) + "->" + labels(output)
    result = xp.einsum(equation, *arrays)
    return result if graph.coefficient == 1 else result * graph.coefficient


def permute_action(x, dims, axes):
    grid = kernels.reshape(x, shape=(*dims, *x.shape[1:]))
    return kernels.reshape(
        kernels.moveaxis(grid, source=axes, destination=tuple(range(len(axes)))), shape=x.shape
    )
