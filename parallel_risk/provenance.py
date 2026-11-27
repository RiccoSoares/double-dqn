"""Code provenance for result files: the commit, branch and working-tree state that produced them.

Every experiment entry point records `code_provenance()` under the key 'code' in the results
JSON it writes (roadmap item 0.3) and prints `warn_if_dirty`'s line when tracked files differ
from the commit, so a result can be traced back to the code that computed it.

A long run also takes a `code_fingerprint()` when it starts and calls `check_code_unchanged`
before it starts new worker processes: a spawned worker imports the code as it is on disk at
that moment, not as the run started with it, so an edit or a checkout in the run's tree during
the run would otherwise reach its later workers unrecorded (registry B15). Only a change of
that code stops a run; a commit that leaves it as it was (e.g. of run outputs) is noted.

A chain script takes the fingerprint once, when it starts (experiments/chain_guard.sh runs
`python parallel_risk/provenance.py chain-start`), and exports it as CHAIN_CODE_FINGERPRINT;
every tool it starts calls `check_chain_code` first, so a stage started hours later stops
instead of running code the chain did not start with.
"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Optional

REPO = Path(__file__).resolve().parents[1]
MAX_DIRTY_FILES = 50
CHAIN_ENV = 'CHAIN_CODE_FINGERPRINT'
NO_GIT = {'commit': None, 'branch': None, 'dirty': None, 'dirty_files': None}


def _git(repo, git: str, *args) -> str:
    env = {**os.environ, 'GIT_OPTIONAL_LOCKS': '0'}   # a status refresh must not lock the index
    return subprocess.run([git, *args], cwd=str(repo or REPO), env=env, capture_output=True,
                          check=True, timeout=60, encoding='utf-8', errors='replace').stdout


def _is_checkout_root(repo, git: str) -> bool:
    """Whether `repo` is the top folder of a git checkout. A folder inside one (e.g. a copied
    tree under an ignored .claude/) is not: git would answer for the enclosing checkout."""
    try:
        return _git(repo, git, 'rev-parse', '--show-prefix').strip() == ''
    except Exception:
        return False


def code_provenance(repo=None, git: str = 'git') -> Dict:
    """{'commit', 'branch', 'dirty', 'dirty_files'} of the git checkout at `repo` (default: this one).

    commit: the full hash of HEAD; branch: its branch name ('HEAD' when detached); dirty:
    whether a tracked file differs from HEAD, staged or not (`git status --porcelain
    --untracked-files=no`, so untracked run outputs and logs never count); dirty_files: those
    paths, at most MAX_DIRTY_FILES of them. Every field is None when git is missing or fails
    (not a checkout, no commit yet), and when `repo` is a folder inside a checkout rather than
    its top (a copy there is not what that checkout's commit holds). Never raises.
    """
    if not _is_checkout_root(repo, git):
        return dict(NO_GIT)
    try:
        commit = _git(repo, git, 'rev-parse', 'HEAD').strip()
        branch = _git(repo, git, 'rev-parse', '--abbrev-ref', 'HEAD').strip()
        status = _git(repo, git, 'status', '--porcelain', '--untracked-files=no')
    except Exception:
        return dict(NO_GIT)
    # Porcelain lines are 'XY path', or 'XY old -> new' for a rename.
    paths = [line[3:].split(' -> ')[-1] for line in status.splitlines() if line.strip()]
    return {'commit': commit, 'branch': branch, 'dirty': bool(paths), 'dirty_files': paths[:MAX_DIRTY_FILES]}


def warn_if_dirty(code: Dict) -> None:
    """Print one warning line when `code` (a `code_provenance` dict) has uncommitted tracked changes."""
    if code.get('dirty'):
        files = code['dirty_files']
        shown = ', '.join(files[:3]) + (', ...' if len(files) > 3 else '')
        print(f"WARNING: tracked files differ from commit {code['commit'][:12]} on {code['branch']} "
              f"({len(files)}{'+' if len(files) >= MAX_DIRTY_FILES else ''}: {shown}); "
              f"recorded as dirty under 'code'", flush=True)


def source_digest(repo=None, git: str = 'git') -> Optional[str]:
    """SHA-256 of the code a worker process can import from the checkout at `repo` (default: this one).

    Covers every file under parallel_risk/, tracked or not (a new module or map file there can
    be picked up), and the .py files under experiments/ that git tracks (outside a checkout:
    all of them), by relative path and content; __pycache__ and hidden folders are left out.
    An untracked script under experiments/ (an analysis or plotting script) is not imported by
    the experiments' workers, so it does not count. None when a file cannot be read, e.g. a
    tracked one that was deleted.
    """
    root = Path(repo or REPO)
    files = []
    for folder, subfolders, names in os.walk(root / 'parallel_risk'):
        subfolders[:] = [d for d in subfolders if d != '__pycache__' and not d.startswith('.')]
        files += [Path(folder) / n for n in names if not n.endswith('.pyc')]
    scripts = None
    if _is_checkout_root(root, git):
        try:
            scripts = [root / p for p in _git(root, git, 'ls-files', '-z', '--', 'experiments').split('\0')
                       if p.endswith('.py')]
        except Exception:
            scripts = None
    if scripts is None:
        scripts = []
        for folder, subfolders, names in os.walk(root / 'experiments'):
            subfolders[:] = [d for d in subfolders if d != '__pycache__' and not d.startswith('.')]
            scripts += [Path(folder) / n for n in names if n.endswith('.py')]
    files += scripts
    h = hashlib.sha256()
    try:
        for path in sorted(files, key=lambda p: p.relative_to(root).as_posix()):
            h.update(path.relative_to(root).as_posix().encode('utf-8') + b'\0')
            h.update(path.read_bytes() + b'\0')
    except OSError:
        return None
    return h.hexdigest()


def code_fingerprint(repo=None, git: str = 'git') -> Dict:
    """{'commit', 'sources_sha256'}: the checkout's HEAD (None without git) and its `source_digest`."""
    return {'commit': code_provenance(repo, git)['commit'], 'sources_sha256': source_digest(repo, git)}


def fingerprint_changes(start: Dict, now: Dict) -> List[str]:
    """How the code `now` differs from `start` (both `code_fingerprint` dicts), in words; [] if it does not.

    Only the code counts (`source_digest`): a commit that leaves it as it was, e.g. one of run
    outputs, is not a change.
    """
    if now.get('sources_sha256') is not None and now.get('sources_sha256') == start.get('sources_sha256'):
        return []
    changes = ['the files under parallel_risk/ or the tracked .py files under experiments/ changed']
    if now.get('commit') != start.get('commit'):
        changes.append(f"the commit is {str(now.get('commit'))[:12]}, not {str(start.get('commit'))[:12]}")
    return changes


class CodeChanged(SystemExit):
    """Raised by `check_code_unchanged`; uncaught, it stops the process with its message and exit code 1."""


_noted_commits = set()


def check_code_unchanged(start: Dict, where: str, repo=None, git: str = 'git',
                         since: str = 'this run started') -> None:
    """Stop the run (raise CodeChanged) if the checkout's code differs from `start`.

    `start` is the `code_fingerprint` the run took when it began; `where` names what the run was
    about to do (e.g. 'the self-play workers of iteration 12'), for the message. A commit that
    left the code as it was is noted once on stderr, and the run goes on.
    """
    now = code_fingerprint(repo, git)
    changes = fingerprint_changes(start, now)
    if changes:
        raise CodeChanged(
            f"ERROR: stopping before {where}: the code in {Path(repo or REPO)} changed since {since} "
            f"({'; '.join(changes)}). Processes started now would import the changed code, which "
            f"the results would not record. Launch long runs from a pinned worktree that nobody "
            f"edits; to go on, restore the code the run started with and relaunch or continue it.")
    if now.get('commit') != start.get('commit') and now.get('commit') not in _noted_commits:
        _noted_commits.add(now.get('commit'))
        print(f"note: the commit moved from {str(start.get('commit'))[:12]} to {str(now.get('commit'))[:12]} "
              f"since {since}, but the code is the same; going on", file=sys.stderr, flush=True)


def chain_fingerprint(repo=None) -> Optional[Dict]:
    """The fingerprint the chain script that started this process took at its launch, or None.

    Read from CHAIN_CODE_FINGERPRINT (experiments/chain_guard.sh exports it); None outside a
    chain, or when the chain ran in another tree.
    """
    raw = os.environ.get(CHAIN_ENV)
    if not raw:
        return None
    try:
        recorded = json.loads(raw)
        same_tree = os.path.normcase(str(Path(recorded['repo']).resolve())) == \
            os.path.normcase(str(Path(repo or REPO).resolve()))
    except (ValueError, KeyError, TypeError, OSError):
        return None
    return recorded if same_tree else None


def check_chain_code(where: str, repo=None, git: str = 'git') -> None:
    """Stop (raise CodeChanged) if the code changed since the chain that started this process was launched.

    Every tool a chain starts calls it first; outside a chain it does nothing.
    """
    start = chain_fingerprint(repo)
    if start is not None:
        check_code_unchanged(start, where, repo, git, since='the chain that started it was launched')


def main(argv=None) -> int:
    """`chain-start NAME`, for experiments/chain_guard.sh: print the fingerprint the chain exports.

    A chain started by another chain of the same tree keeps the fingerprint it inherited, after
    checking that the code is still that one (exit 1 with the message if not).
    """
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2 or argv[0] != 'chain-start':
        print('usage: python parallel_risk/provenance.py chain-start NAME', file=sys.stderr)
        return 2
    try:
        check_chain_code(f'the chain {argv[1]}')
    except CodeChanged as e:
        print(e, file=sys.stderr)
        return 1
    inherited = chain_fingerprint()
    print(json.dumps(inherited if inherited is not None else {'repo': str(REPO), **code_fingerprint()}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
