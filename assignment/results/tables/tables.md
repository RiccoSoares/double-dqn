# T1: overestimation at the final checkpoint

| algorithm | map | V_hat (mean max Q, j=0) [95% t CI over seeds] | V (mean G) | Delta | win vs seq_random |
|---|---|---|---|---|---|
| DQN | a_tri_3 | +0.963 [+0.884, +1.041] | +0.504 [+0.053, +0.955] | +0.459 [+0.063, +0.854] | 0.83 |
| DQN | a_line_3 | +0.848 [+0.731, +0.966] | +0.312 [-0.118, +0.741] | +0.537 [+0.217, +0.856] | 0.77 |
| DQN | a_ring_4 | +0.992 [+0.875, +1.108] | +0.342 [-0.244, +0.929] | +0.649 [+0.138, +1.161] | 0.78 |
| DQN | a_line_4 | +0.974 [+0.821, +1.126] | +0.240 [-0.382, +0.863] | +0.733 [+0.222, +1.244] | 0.68 |
| DQN | a_bowtie_5 | +1.017 [+0.871, +1.163] | +0.262 [-0.303, +0.828] | +0.755 [+0.292, +1.217] | 0.69 |
| DQN | ring_6 | +0.975 [+0.815, +1.135] | +0.127 [-0.489, +0.743] | +0.848 [+0.347, +1.349] | 0.53 |
| DQN | simple_6 | +1.000 [+0.814, +1.187] | +0.039 [-0.418, +0.496] | +0.961 [+0.617, +1.306] | 0.51 |
| DQN | triangle_6 | +0.989 [+0.828, +1.150] | +0.319 [-0.256, +0.893] | +0.670 [+0.208, +1.133] | 0.79 |
| DQN | all maps (equal weights) | +0.970 [+0.834, +1.106] | +0.268 [-0.246, +0.783] | +0.702 [+0.287, +1.117] | 0.70 |
| DQN | all maps, weighted by states (sensitivity) | | | +0.784 [+0.383, +1.184] | |
| DQN | held-out states S_ref (240, Monte Carlo 64 rollouts) | | | Delta_ref +0.637 [+0.346, +0.928] | |
| DDQN | a_tri_3 | +0.915 [+0.889, +0.941] | +0.895 [+0.844, +0.945] | +0.021 [-0.023, +0.065] | 0.98 |
| DDQN | a_line_3 | +0.831 [+0.766, +0.897] | +0.766 [+0.634, +0.899] | +0.065 [-0.035, +0.165] | 0.95 |
| DDQN | a_ring_4 | +0.943 [+0.917, +0.970] | +0.930 [+0.904, +0.956] | +0.013 [-0.007, +0.033] | 1.00 |
| DDQN | a_line_4 | +0.957 [+0.944, +0.970] | +0.947 [+0.928, +0.965] | +0.010 [-0.008, +0.028] | 1.00 |
| DDQN | a_bowtie_5 | +0.964 [+0.945, +0.983] | +0.938 [+0.896, +0.980] | +0.026 [-0.009, +0.061] | 1.00 |
| DDQN | ring_6 | +0.939 [+0.908, +0.970] | +0.906 [+0.866, +0.945] | +0.033 [+0.019, +0.048] | 1.00 |
| DDQN | simple_6 | +0.943 [+0.898, +0.988] | +0.876 [+0.795, +0.956] | +0.067 [+0.029, +0.106] | 0.98 |
| DDQN | triangle_6 | +0.944 [+0.917, +0.971] | +0.927 [+0.893, +0.962] | +0.016 [-0.013, +0.045] | 0.99 |
| DDQN | all maps (equal weights) | +0.930 [+0.908, +0.951] | +0.898 [+0.878, +0.918] | +0.032 [+0.009, +0.054] | 0.99 |
| DDQN | all maps, weighted by states (sensitivity) | | | +0.033 [+0.014, +0.053] | |
| DDQN | held-out states S_ref (240, Monte Carlo 64 rollouts) | | | Delta_ref +0.087 [+0.049, +0.126] | |

# Hypothesis tests (paired by seed)

| test | statistic | mean [95% t CI] | positive | p (exact Wilcoxon, one-sided) |
|---|---|---|---|---|
| H1a | Delta_DQN - Delta_DDQN, visited states | +0.670 [+0.257, +1.083] | 6/6 | 0.0156 |
| H1b | Delta_ref,DQN - Delta_ref,DDQN, held-out states | +0.550 [+0.256, +0.845] | 6/6 | 0.0156 |
| H2 | Delta_DQN > 0 (visited / held-out) | +0.702 / +0.637 | | 0.0156 / 0.0156 |
| H3 | win rate DDQN - DQN vs seq_random | +0.291 [-0.059, +0.640] | | (two-sided t CI) |

# T2: final results against the fixed opponents (mean over seeds and training maps; DQN/DDQN greedy, PPO stochastic)

| algorithm | opponent | win | draw | loss | turns | rejected orders |
|---|---|---|---|---|---|---|
| DQN | seq_random | 0.70 | 0.03 | 0.27 | 24.3 | 0.055 |
| DQN | masked_random | 0.76 | 0.07 | 0.17 | 27.1 | 0.055 |
| DQN | heuristic | 0.05 | 0.00 | 0.95 | 10.6 | 0.162 |
| DDQN | seq_random | 0.99 | 0.00 | 0.01 | 6.1 | 0.069 |
| DDQN | masked_random | 1.00 | 0.00 | 0.00 | 5.2 | 0.080 |
| DDQN | heuristic | 0.30 | 0.02 | 0.68 | 12.7 | 0.129 |
| PPO (final, stochastic) | seq_random | 1.00 | 0.00 | 0.00 | 6.3 | 0.546 |
| PPO (eq, iteration 120, stochastic) | seq_random | 0.90 | 0.01 | 0.09 | 19.6 | 0.485 |
| PPO (final, stochastic) | masked_random | 1.00 | 0.00 | 0.00 | 5.7 | 0.544 |
| PPO (eq, iteration 120, stochastic) | masked_random | 1.00 | 0.00 | 0.00 | 13.4 | 0.458 |
| PPO (final, stochastic) | heuristic | 0.46 | 0.01 | 0.53 | 16.3 | 0.593 |
| PPO (eq, iteration 120, stochastic) | heuristic | 0.01 | 0.00 | 0.98 | 10.1 | 0.575 |
