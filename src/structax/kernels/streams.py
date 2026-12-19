"""Stable fold-in tags. The unmodified root is reserved for Gaussian sampling.

Keep tags well above split indices (JAX split can use fold_in internally).
Equivalent queries and their derivatives must use the same tag. In particular,
trace and diagonal intentionally share a sketch within each fusion family.
"""

STUDENT_T = 0x53540001
STATE_SPACE = 0x53540002
BRIDGE = 0x53540003

HUTCHINSON = 0x53540101
HUTCH_PP = 0x53540102
EXCHANGEABLE = 0x53540103
SLQ = 0x53540104

KRYLOV = 0x53540201
RANDOMIZED_SVD = 0x53540202
NYSTROM = 0x53540203
PRECONDITIONER = 0x53540204
ADAPTIVE_NYSTROM = 0x53540205
COLUMNS = 0x53540206
CUR = 0x53540207
HODLR = 0x53540208
HSS = 0x53540209
SPARSE_SKETCH = 0x5354020A
