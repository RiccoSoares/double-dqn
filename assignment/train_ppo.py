"""PPO arm (SPEC.md §8): the research trainer, unchanged, on the assignment's maps.

    python -m assignment.train_ppo --map-names a_tri_3,...,triangle_6 --k-values 5 --num-iterations 1000 \
        --num-workers 12 --seed 1 --max-turns 100 --eval-interval 0 --save-intermediate \
        --checkpoint-interval 10 --output-dir assignment/runs/ppo/s1

This launcher only exists so the spawned rollout workers see the assignment's maps:
they re-import this module as __mp_main__, which imports assignment.maps at top level.
"""
import torch  # noqa: F401  (first: importing the PPO chain before torch failed with WinError 1114)
import assignment.maps  # noqa: F401  (registers the 5 new maps, in the workers too)

from experiments import k_sweep_ppo

if __name__ == '__main__':
    k_sweep_ppo.main()      # reads sys.argv
