"""Run the assignment tests without pytest: python -m assignment.tests.run [substring ...]."""
import torch  # noqa: F401
import assignment.maps  # noqa: F401

import importlib
import inspect
import sys
import tempfile
import time
import traceback
from pathlib import Path


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    here = Path(__file__).resolve().parent
    files = sorted(p for p in here.glob('test_*.py') if not argv or any(a in p.name for a in argv))
    failed, passed = [], 0
    for f in files:
        mod = importlib.import_module(f'assignment.tests.{f.stem}')
        for name, fn in inspect.getmembers(mod, inspect.isfunction):
            if not name.startswith('test_') or fn.__module__ != mod.__name__:
                continue
            params = getattr(fn, '_params', None)
            cases = [(None, None)] if params is None else [(params[0], v) for v in params[1]]
            for argname, value in cases:
                label = f'{f.stem}::{name}' + ('' if argname is None else f'[{value}]')
                kwargs = {} if argname is None else {argname: value}
                t0 = time.perf_counter()
                try:
                    if 'tmp_path' in inspect.signature(fn).parameters:
                        with tempfile.TemporaryDirectory() as d:
                            fn(tmp_path=Path(d), **kwargs)
                    else:
                        fn(**kwargs)
                    passed += 1
                    print(f'PASS {label} ({time.perf_counter() - t0:.1f}s)', flush=True)
                except Exception:
                    failed.append(label)
                    print(f'FAIL {label}', flush=True)
                    traceback.print_exc()
    print(f'\n{passed} passed, {len(failed)} failed')
    for lab in failed:
        print('  FAILED', lab)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
