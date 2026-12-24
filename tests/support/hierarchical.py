import numpy as np

import structax as stx
from structax.families.hierarchical.rules import rules as hierarchical_rules


def random_array(rng, shape, dtype):
    x = rng.normal(size=shape)
    if np.dtype(dtype).kind == "c":
        x = x + 1j * rng.normal(size=shape)
    return x.astype(dtype) / 8


def make_hodlr(levels, dtype, *, general=False, nonuniform=False, leaf_size=3):
    rng = np.random.default_rng(14)

    def entries(shape):
        return random_array(rng, shape, dtype)

    count = 2**levels
    sizes = tuple(leaf_size + (i % 3 if nonuniform else 0) for i in range(count))
    blocks = []
    for n in sizes:
        d = entries((n, n))
        blocks.append(np.eye(n, dtype=dtype) * 4 + (d if general else (d + d.conj().T)))
    dense = blocks
    off_diagonal = []
    for level in range(levels):
        nodes, parents = [], []
        for i, (dl, dr) in enumerate(zip(dense[::2], dense[1::2], strict=True)):
            m, n = len(dl), len(dr)
            rank = (level + i) % 3 if nonuniform else 1
            u, v = entries((m, rank)), entries((n, rank))
            upper = u @ v.conj().T
            if general:
                u2, v2 = entries((n, rank + 1)), entries((m, rank + 1))
                lower = u2 @ v2.conj().T
                nodes.append(((u, v), (u2, v2)))
            else:
                lower = upper.conj().T
                nodes.append((u, v))
            parents.append(np.block([[dl, upper], [lower, dr]]))
        dense = parents
        off_diagonal.append(tuple(nodes))
    props = () if general else (stx.positive_definite,)
    return (tuple(blocks), tuple(off_diagonal), *props), dense[0]


def make_hss(levels, dtype, *, general=False, nonuniform=False, leaf_size=3):
    rng = np.random.default_rng(19)

    def entries(shape):
        return random_array(rng, shape, dtype)

    sizes = tuple(leaf_size + (i % 2 if nonuniform else 0) for i in range(2**levels))
    ds, us, vs = [], [], []
    for i, n in enumerate(sizes):
        d = entries((n, n))
        ds.append(np.eye(n, dtype=dtype) * 3 + (d if general else (d + d.conj().T)))
        us.append(entries((n, i % 3 if nonuniform else 1)))
        vs.append(entries((n, (i + 2) % 3 if nonuniform else 1)) if general else us[-1])
    dense, u, v = ds, us, vs
    bs, rs, ws = [], [], []
    for level in range(levels):
        generators, rt, wt, next_u, next_v, parents = [], [], [], [], [], []
        for i in range(0, len(dense), 2):
            dl, dr = dense[i : i + 2]
            ul, ur = u[i : i + 2]
            vl, vr = v[i : i + 2]
            b = entries((ul.shape[1], vr.shape[1]))
            c = entries((ur.shape[1], vl.shape[1])) if general else b.conj().T
            generators.append((b, c) if general else b)
            parents.append(
                np.block(
                    [
                        [dl, ul @ b @ vr.conj().T],
                        [ur @ c @ vl.conj().T, dr],
                    ]
                )
            )
            if level + 1 < levels:
                ru = (level + i + 2) % 3 if nonuniform else 1
                rv = (level + i + 1) % 3 if general and nonuniform else ru
                rl, rr = entries((ul.shape[1], ru)), entries((ur.shape[1], ru))
                wl, wr = (
                    (entries((vl.shape[1], rv)), entries((vr.shape[1], rv)))
                    if general
                    else (rl, rr)
                )
                rt.append((rl, rr))
                wt.append((wl, wr))
                next_u.append(np.concatenate((ul @ rl, ur @ rr)))
                next_v.append(np.concatenate((vl @ wl, vr @ wr)))
        dense, u, v = parents, next_u, next_v
        bs.append(tuple(generators))
        if level + 1 < levels:
            rs.append(tuple(rt))
            ws.append(tuple(wt))
    return (
        tuple(ds),
        tuple(us),
        tuple(vs) if general else None,
        tuple(bs),
        tuple(rs),
        tuple(ws) if general else None,
    ), dense[0]


def build_hierarchy(builder, data):
    """Bind the numeric fixture after backend conversion."""
    if builder is stx.structures.hss:
        ds, us, vs, bs, rs, ws = data
        return builder(ds, us, v_bases=vs, b_generators=bs, r_transfers=rs, w_transfers=ws)
    return builder(*data)


LIMITS = stx.Limits(max_dense_entries=0)

RULES = stx.api.default_rules.extend(
    *(rule for rule in hierarchical_rules if rule not in stx.api.default_rules.rules)
)
