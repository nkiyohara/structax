"""Native PyTorch Hermitian band eigensolver.

Every step is a tensor operation on the input's device, so the kernel runs under
`torch.compile(fullgraph=True)`, `torch.func.vmap` and on accelerators. No host
conversion and no SciPy routine takes part.
"""

import torch

from .torch_loops import while_loop

# One sweep evaluates this many inertia counts, shared by all brackets.
_SWEEP_SHIFTS = 2048
_MAX_SECTIONS = 15
_INVERSE_ITERATIONS = 6


def _band_columns(ab):
    """Lower band columns with the unused tail of every row cleared."""
    rows, n = ab.shape
    offsets = torch.arange(rows, device=ab.device)[:, None]
    columns = torch.arange(n, device=ab.device)[None, :]
    return torch.where(offsets + columns < n, ab, 0)


def _cross_terms(width, device):
    """Positions of L[j+o, j-k] in the window of the previous `width` columns."""
    back = torch.arange(1, width + 1, device=device)[:, None]
    offset = torch.arange(1, width + 1, device=device)[None, :]
    reach = back + offset
    return (reach - 1).clamp(max=width - 1), reach <= width


def _factor(bands, shifts, floor, *, keep):
    """Band LDLᴴ factors of A - shift I for a batch of shifts.

    Returns the count of negative pivots per shift, and the packed factors
    (shifts, width + 1, n) when `keep` is set. A pivot below `floor` becomes
    -floor, the left limit of the Sturm sequence at one of its poles.
    """
    width = bands.shape[0] - 1
    n = bands.shape[1]
    count = len(shifts)
    diagonal = bands[0].real
    pivots = diagonal.new_zeros((count, width))
    links = bands.new_zeros((count, width, width))
    position, inside = _cross_terms(width, bands.device)
    position = position.expand(count, width, width)
    nearest = torch.arange(width, device=bands.device)
    negative = torch.zeros(count, dtype=torch.int64, device=bands.device)
    packed = []
    for j in range(n):
        # links[:, k - 1, o - 1] holds L[j - k + o, j - k].
        row = links[:, nearest, nearest]
        weighted = row.conj() * pivots
        pivot = diagonal[j] - shifts - (row * weighted).real.sum(dim=1)
        pivot = torch.where(pivot.abs() < floor, -floor, pivot)
        negative = negative + (pivot < 0)
        cross = torch.where(inside, links.gather(2, position), 0)
        column = (bands[1:, j] - (cross * weighted[:, :, None]).sum(dim=1)) / pivot[:, None]
        if keep:
            packed.append(torch.cat((pivot[:, None].to(column.dtype), column), dim=1))
        pivots = torch.cat((pivot[:, None], pivots[:, :-1]), dim=1)
        links = torch.cat((column[:, None, :], links[:, :-1, :]), dim=1)
    return negative, torch.stack(packed, dim=2) if keep else None


def _eigenvalues(bands, radius, scale, eps):
    """Sturm multisection: every bracket narrows by its own inertia counts."""
    n = bands.shape[1]
    real = bands.real.dtype
    diagonal = bands[0].real
    floor = eps**2 * scale
    sections = max(1, min(_MAX_SECTIONS, _SWEEP_SHIFTS // n))
    bits = 64 if torch.finfo(real).bits >= 64 else 40
    sweeps = 1
    while (sections + 1) ** sweeps < 2**bits:
        sweeps += 1
    rows = torch.arange(n, device=bands.device)
    fractions = torch.arange(1, sections + 1, device=bands.device, dtype=real) / (sections + 1)
    margin = eps * scale * n
    low = (diagonal - radius).min() - margin + torch.zeros(n, dtype=real, device=bands.device)
    high = (diagonal + radius).max() + margin + torch.zeros(n, dtype=real, device=bands.device)

    def narrow(state):
        step, low, high = state
        points = low[:, None] + (high - low)[:, None] * fractions
        negative, _ = _factor(bands, points.reshape(-1), floor, keep=False)
        below = (negative.reshape(n, sections) <= rows[:, None]).to(torch.int64)
        # A prefix keeps each bracket consistent if rounding breaks monotonicity.
        passed = below.cumprod(dim=1).sum(dim=1, keepdim=True)
        ladder = torch.cat((low[:, None], points, high[:, None]), dim=1)
        return step + 1, ladder.gather(1, passed)[:, 0], ladder.gather(1, passed + 1)[:, 0]

    start = torch.zeros((), dtype=torch.int64, device=bands.device)
    _, low, high = while_loop(lambda state: state[0] < sweeps, narrow, (start, low, high))
    return low + (high - low) / 2


def _solve(packed, rhs):
    """Solve L D Lᴴ x = rhs for every packed factor; `rhs` holds one row each."""
    count, rows, n = packed.shape
    width = rows - 1
    window = rhs.new_zeros((count, width))
    forward = []
    for j in range(n):
        # The row of L at j reads column j - k at offset k.
        row = torch.stack(
            [packed[:, k, j - k] if j >= k else rhs.new_zeros(count) for k in range(1, width + 1)],
            dim=1,
        )
        value = rhs[:, j] - (row * window).sum(dim=1)
        forward.append(value)
        window = torch.cat((value[:, None], window[:, :-1]), dim=1)
    scaled = torch.stack(forward, dim=1) / packed[:, 0, :]
    window = rhs.new_zeros((count, width))
    backward = []
    for j in range(n - 1, -1, -1):
        value = scaled[:, j] - (packed[:, 1:, j].conj() * window).sum(dim=1)
        backward.append(value)
        window = torch.cat((value[:, None], window[:, :-1]), dim=1)
    backward.reverse()
    return torch.stack(backward, dim=1)


def _eigenvectors(bands, values, scale, eps):
    """Simultaneous inverse iteration, orthonormalized in eigenvalue order."""
    n = bands.shape[1]
    _, packed = _factor(bands, values + 4 * eps * scale, eps**2 * scale, keep=True)
    rows = torch.arange(n, device=bands.device)
    start = torch.cos(((rows[:, None] + 1) * (rows[None, :] + 1)).to(values.dtype))
    basis = (start + torch.eye(n, dtype=values.dtype, device=bands.device)).to(bands.dtype)
    for _ in range(_INVERSE_ITERATIONS):
        # Column j of Q stays in the span of the first j + 1 iterates, so
        # clustered and exactly repeated eigenvalues keep orthogonal vectors.
        basis, _ = torch.linalg.qr(_solve(packed, basis.T).T)
    return basis


def hermitian_banded_eigh(ab, *, vectors=False):
    """Compact LDLᴴ inertia multisection and simultaneous inverse iteration.

    `ab[i, j]` holds A[j + i, j]. No dense coefficient is assembled; only a
    requested eigenbasis has quadratic storage.
    """
    if not (ab.is_floating_point() or ab.is_complex()):
        ab = ab.to(torch.get_default_dtype())
    n = ab.shape[1]
    width = ab.shape[0] - 1
    real = ab.real.dtype
    finite = torch.isfinite(ab).all()
    bands = _band_columns(torch.where(finite, ab, 0))
    diagonal = bands[0].real
    eps = torch.finfo(real).eps
    if width == 0 or n == 0:
        order = torch.argsort(diagonal, stable=True)
        values = diagonal[order]
        basis = torch.eye(n, dtype=ab.dtype, device=ab.device)[:, order] if vectors else None
    else:
        # Normalize before squaring the pivot tolerance and computing norms.
        peak = bands.abs().max()
        bands = bands / torch.where(peak > 0, peak, 1)
        diagonal = bands[0].real
        radius = torch.zeros(n, dtype=real, device=ab.device)
        for offset in range(1, width + 1):
            edge = bands[offset, : n - offset].abs()
            radius = radius + torch.nn.functional.pad(edge, (0, offset))
            radius = radius + torch.nn.functional.pad(edge, (offset, 0))
        scale = (diagonal.abs() + radius).max().clamp(min=1)
        values = _eigenvalues(bands, radius, scale, eps)
        if vectors:
            basis = _eigenvectors(bands, values, scale, eps)
            basis = torch.where(peak == 0, torch.eye(n, dtype=ab.dtype, device=ab.device), basis)
        values = values * peak
    values = torch.where(finite, values, float("nan"))
    if not vectors:
        return values
    return values, torch.where(finite, basis, float("nan"))
