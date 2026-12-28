"""Static basis storage shared by Krylov recurrences and their cost models."""


def krylov_width(
    shape: tuple[int, ...],
    *,
    solver: str,
    max_iterations: int,
    restart: int = 30,
    history_size: int = 30,
) -> int:
    """Count directions per independent solve, or across the entire block."""
    n = shape[0]
    if len(shape) == 2:
        if solver == "block_cg":
            return n
        if solver == "block_gmres":
            # Each outer step can append at most one direction per RHS.
            return min(n, min(restart, max_iterations) * shape[1])
    if solver in ("gmres", "flexible_gmres", "block_gmres"):
        return min(restart, max_iterations, n)
    if solver == "flexible_cg":
        # The traced circular buffer needs a valid modulus even for zero steps.
        return min(history_size, max(1, max_iterations), max(1, n))
    return 1
