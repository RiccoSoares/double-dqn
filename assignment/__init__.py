"""DQN / Double DQN assignment on parallel-risk-gym (branch assignment/ddqn).

Everything for the university assignment lives in this package; research code is
only imported. Run entry points from the worktree root as modules, e.g.

    python -m assignment.train_q --algo dqn --seed 1 --out-dir assignment/runs/q/dqn_s1

Entry points import torch before anything from parallel_risk (importing the PPO
trainer chain first failed with WinError 1114 on this machine) and then
assignment.maps, at module top level, so spawned worker processes (which re-import
the main module as __mp_main__) see the assignment's maps.

See assignment/SPEC.md for the specification.
"""
