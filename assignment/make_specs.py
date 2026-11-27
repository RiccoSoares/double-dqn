"""Write the tournament spec with pinned SHA-256s (SPEC.md §10.1).

    python -m assignment.make_specs --q-models assignment/results/models/q --ppo-models assignment/results/models/ppo \
        --out assignment/results/tournament/spec.json

Q agents: every <algo>_s<seed>.pt in --q-models (type 'qnet', greedy). PPO agents: every
ppo_s<seed>.pt / ppo_eq_s<seed>.pt in --ppo-models (type 'policy', stochastic, already padded
to R=5). Plus seq_random, heuristic and masked_random (the anchor).
"""
import torch  # noqa: F401
import assignment.maps  # noqa: F401

import argparse
import json
import re
from pathlib import Path

from experiments.round_robin import sha256_of
from assignment.config import K, MAX_TURNS
from assignment.tournament import code_sha256


def _key(p):
    m = re.match(r'([a-z_]+?)_s(\d+)$', p.stem)
    return (m.group(1), int(m.group(2))) if m else (p.stem, 0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--q-models', required=True)
    ap.add_argument('--ppo-models', default=None)
    ap.add_argument('--out', required=True)
    ap.add_argument('--no-references', action='store_true')
    ap.add_argument('--q-epsilon', type=float, default=None,
                    help='epsilon of every qnet agent (the draw pass of SPEC 10.3 uses 0.05); default greedy')
    args = ap.parse_args(argv)
    code = code_sha256()
    agents = []
    for p in sorted(Path(args.q_models).glob('*.pt'), key=_key):
        a = {'name': p.stem, 'type': 'qnet', 'checkpoint': p.as_posix(), 'sha256': sha256_of(p), 'code_sha256': code}
        if args.q_epsilon is not None:
            a['epsilon'] = args.q_epsilon
        agents.append(a)
    if args.ppo_models:
        for p in sorted(Path(args.ppo_models).glob('*.pt'), key=_key):
            agents.append({'name': p.stem, 'type': 'policy', 'checkpoint': p.as_posix(), 'sha256': sha256_of(p),
                           'deterministic': False})
    if not args.no_references:
        agents += [{'name': 'seq_random', 'type': 'seq_random', 'code_sha256': code},
                   {'name': 'heuristic', 'type': 'heuristic', 'code_sha256': code},
                   {'name': 'masked_random', 'type': 'masked_random'}]
    spec = {'action_budget': K, 'max_turns': MAX_TURNS, 'agents': agents}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(spec, indent=1))
    print(f'wrote {out}: {len(agents)} agents')


if __name__ == '__main__':
    main()
