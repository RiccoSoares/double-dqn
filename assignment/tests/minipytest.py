"""A tiny stand-in for the parts of pytest the assignment tests use (the shared interpreter has no
pytest, and the research rules forbid installing packages into it). Run the tests with

    python -m assignment.tests.run            # all
    python -m assignment.tests.run seqmdp     # files whose name contains 'seqmdp'
"""


class _Mark:
    @staticmethod
    def parametrize(argname, values):
        def deco(fn):
            fn._params = (argname, list(values))
            return fn
        return deco


mark = _Mark()


def raises(exc):
    class _Ctx:
        def __enter__(self):
            return self

        def __exit__(self, et, ev, tb):
            if et is None:
                raise AssertionError(f'did not raise {exc}')
            return issubclass(et, exc)
    return _Ctx()
