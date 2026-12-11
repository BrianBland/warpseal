"""Run every symbolic counterexample query; unknown/timeout is a failure."""
from time import monotonic
import z3 as z


def prove(goal, *premises):
    s = z.Solver(); s.set(timeout=60000)
    s.add(*premises, z.Not(goal))
    r = s.check()
    if r != z.unsat:
        raise RuntimeError(f'{r}: {s.model() if r == z.sat else s.reason_unknown()}')


def timed(name, fn):
    start = monotonic(); fn()
    print(f'UNSAT {name:30} {monotonic()-start:.3f}s', flush=True)


if __name__ == '__main__':
    import field
    import scalars
    import finalizer
    field.run()
    scalars.run()
    finalizer.run()
