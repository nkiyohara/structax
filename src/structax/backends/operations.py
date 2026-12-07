"""Array operations for composite backend routines.

These adapters bind directly to one backend table and never dispatch or register.
"""


class Operations:
    def __init__(self, routines):
        self.routines = routines

    def __getattr__(self, name):
        return self.routines[name]

    def concatenate(self, arrays, *, axis=0):
        return self.routines["concatenate"](*arrays, axis=axis)

    def zeros(self, shape, *, dtype, like=None):
        return self.routines["zeros"](like, shape=shape, dtype=dtype)

    def ones(self, shape, *, dtype, like=None):
        return self.routines["ones"](like, shape=shape, dtype=dtype)
