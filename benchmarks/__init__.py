"""Benchmarks of Structax against dense JAX, on synthetic matrices.

    uv run python -m benchmarks.run --sizes 500 2000 --repeat 5

Each case builds the same quantities twice, from a structured expression and from the
dense matrix, and reports for both the time to plan, to compile under `jit`, and to
run, the peak memory, and the largest error. A case too large to form densely reports
Structax alone. Nothing here is imported by the library.
"""
