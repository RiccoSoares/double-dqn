# Tournament T1 (the 8 training maps)

16800 games.

## T3: Bradley-Terry ratings (Elo units, masked_random = 0)

| group | algorithm | rating [95% CI] | per seed |
|---|---|---|---|
| all | DQN | +419 [+44, +795] (t, seeds) | s1 -172, s2 +373, s3 +580, s4 +760, s5 +749, s6 +225 |
| all | Double DQN | +874 [+848, +901] (t, seeds) | s1 +893, s2 +893, s3 +846, s4 +905, s5 +852, s6 +857 |
| all | PPO (eq. budget) | +559 [+532, +585] (t, seeds) | s1 +550, s2 +556, s3 +571 |
| all | PPO (final) | +1046 [+1003, +1088] (t, seeds) | s1 +1064, s2 +1031, s3 +1042 |
| all | heuristic | +1071 [+1038, +1109] (bootstrap) | |
| all | seq_random | +183 [+148, +224] (bootstrap) | |
| all | masked_random | +0 [+0, +0] (bootstrap) | |

| group | H3: rating Double DQN - DQN, paired by seed [95% t CI] | per seed |
|---|---|---|
| all | +455 [+73, +837] | s1 +1065, s2 +520, s3 +266, s4 +145, s5 +103, s6 +632 |

## T4 (all): score of the row against the column (draw = 1/2) [95% Wilson CI]

| | DQN | Double DQN | PPO (eq. budget) | PPO (final) | heuristic | seq_random | masked_random |
|---|---|---|---|---|---|---|---|
| DQN | — | 0.14 [0.12, 0.15] | 0.42 [0.40, 0.45] | 0.07 [0.06, 0.09] | 0.05 [0.03, 0.07] | 0.71 [0.67, 0.75] | 0.80 [0.76, 0.83] |
| Double DQN | 0.86 [0.85, 0.88] | — | 0.85 [0.83, 0.86] | 0.26 [0.24, 0.28] | 0.26 [0.22, 0.30] | 0.99 [0.98, 1.00] | 1.00 [0.99, 1.00] |
| PPO (eq. budget) | 0.58 [0.55, 0.60] | 0.15 [0.14, 0.17] | — | 0.05 [0.04, 0.07] | 0.01 [0.01, 0.04] | 0.90 [0.86, 0.94] | 1.00 [0.98, 1.00] |
| PPO (final) | 0.93 [0.91, 0.94] | 0.74 [0.72, 0.76] | 0.95 [0.93, 0.96] | — | 0.47 [0.41, 0.53] | 1.00 [0.98, 1.00] | 1.00 [0.98, 1.00] |
| heuristic | 0.95 [0.93, 0.97] | 0.74 [0.70, 0.78] | 0.99 [0.96, 0.99] | 0.53 [0.47, 0.59] | — | 1.00 [0.95, 1.00] | 1.00 [0.95, 1.00] |
| seq_random | 0.29 [0.25, 0.33] | 0.01 [0.00, 0.02] | 0.10 [0.06, 0.14] | 0.00 [0.00, 0.02] | 0.00 [0.00, 0.05] | — | 0.80 [0.70, 0.87] |
| masked_random | 0.20 [0.17, 0.24] | 0.00 [0.00, 0.01] | 0.00 [0.00, 0.02] | 0.00 [0.00, 0.02] | 0.00 [0.00, 0.05] | 0.20 [0.13, 0.30] | — |

Learned vs learned agents: 12240 games, draw rate 0.03, mean length 15.9 turns.

## T5: orders per agent (every turn but the last of each game)

| group | algorithm | agents | orders per turn | rejected orders | troops per move order |
|---|---|---|---|---|---|
| all | DQN | 6 | 4.08 | 0.055 | 13.8 |
| all | Double DQN | 6 | 3.13 | 0.071 | 7.9 |
| all | PPO (eq. budget) | 3 | 5.00 | 0.500 | 7.2 |
| all | PPO (final) | 3 | 5.00 | 0.549 | 9.6 |
| all | heuristic | 1 | 1.71 | 0.031 | 16.6 |
| all | seq_random | 1 | 3.69 | 0.082 | 4.6 |
| all | masked_random | 1 | 5.00 | 0.345 | 3.5 |

# Tournament T2 (the 18 larger maps)

37800 games.

## T3: Bradley-Terry ratings (Elo units, masked_random = 0)

| group | algorithm | rating [95% CI] | per seed |
|---|---|---|---|
| all | DQN | +69 [-11, +149] (t, seeds) | s1 -40, s2 +37, s3 +71, s4 +177, s5 +130, s6 +39 |
| all | Double DQN | +165 [+90, +240] (t, seeds) | s1 +249, s2 +168, s3 +166, s4 +139, s5 +46, s6 +223 |
| all | PPO (eq. budget) | +176 [+127, +224] (t, seeds) | s1 +157, s2 +196, s3 +175 |
| all | PPO (final) | +381 [+180, +582] (t, seeds) | s1 +378, s2 +464, s3 +302 |
| all | heuristic | +1046 [+1004, +1099] (bootstrap) | |
| all | seq_random | +59 [+54, +65] (bootstrap) | |
| all | masked_random | +0 [+0, +0] (bootstrap) | |
| small (6-12) | DQN | +161 [+38, +283] (t, seeds) | s1 -38, s2 +116, s3 +175, s4 +290, s5 +257, s6 +163 |
| small (6-12) | Double DQN | +427 [+318, +536] (t, seeds) | s1 +563, s2 +404, s3 +427, s4 +378, s5 +271, s6 +518 |
| small (6-12) | PPO (eq. budget) | +240 [+183, +296] (t, seeds) | s1 +217, s2 +263, s3 +239 |
| small (6-12) | PPO (final) | +557 [+446, +668] (t, seeds) | s1 +568, s2 +596, s3 +508 |
| small (6-12) | heuristic | +1042 [+998, +1093] (bootstrap) | |
| small (6-12) | seq_random | +132 [+117, +147] (bootstrap) | |
| small (6-12) | masked_random | +0 [+0, +0] (bootstrap) | |
| medium (16-22) | DQN | +34 [-31, +99] (t, seeds) | s1 -38, s2 +8, s3 +29, s4 +129, s5 +82, s6 -6 |
| medium (16-22) | Double DQN | +67 [-4, +139] (t, seeds) | s1 +144, s2 +79, s3 +66, s4 +45, s5 -50, s6 +121 |
| medium (16-22) | PPO (eq. budget) | +168 [+125, +212] (t, seeds) | s1 +151, s2 +186, s3 +168 |
| medium (16-22) | PPO (final) | +321 [+68, +575] (t, seeds) | s1 +333, s2 +417, s3 +214 |
| medium (16-22) | heuristic | +1039 [+1004, +1060] (bootstrap) | |
| medium (16-22) | seq_random | +46 [+39, +53] (bootstrap) | |
| medium (16-22) | masked_random | +0 [+0, +0] (bootstrap) | |
| large (28-30) | DQN | +46 [-38, +130] (t, seeds) | s1 -54, s2 +18, s3 +50, s4 +172, s5 +95, s6 -6 |
| large (28-30) | Double DQN | +54 [+3, +105] (t, seeds) | s1 +100, s2 +68, s3 +62, s4 +46, s5 -37, s6 +86 |
| large (28-30) | PPO (eq. budget) | +138 [+79, +197] (t, seeds) | s1 +115, s2 +162, s3 +137 |
| large (28-30) | PPO (final) | +317 [+48, +586] (t, seeds) | s1 +245, s2 +442, s3 +265 |
| large (28-30) | heuristic | +860 [+852, +869] (bootstrap) | |
| large (28-30) | seq_random | +7 [-3, +18] (bootstrap) | |
| large (28-30) | masked_random | +0 [+0, +0] (bootstrap) | |

| group | H3: rating Double DQN - DQN, paired by seed [95% t CI] | per seed |
|---|---|---|
| all | +96 [-50, +242] | s1 +289, s2 +130, s3 +95, s4 -39, s5 -84, s6 +184 |
| small (6-12) | +266 [+48, +484] | s1 +600, s2 +288, s3 +251, s4 +88, s5 +14, s6 +355 |
| medium (16-22) | +33 [-94, +161] | s1 +182, s2 +72, s3 +37, s4 -85, s5 -132, s6 +127 |
| large (28-30) | +8 [-114, +131] | s1 +155, s2 +50, s3 +12, s4 -126, s5 -133, s6 +92 |

## T4 (all): score of the row against the column (draw = 1/2) [95% Wilson CI]

| | DQN | Double DQN | PPO (eq. budget) | PPO (final) | heuristic | seq_random | masked_random |
|---|---|---|---|---|---|---|---|
| DQN | — | 0.39 [0.38, 0.41] | 0.33 [0.31, 0.34] | 0.16 [0.14, 0.17] | 0.00 [0.00, 0.00] | 0.49 [0.46, 0.52] | 0.57 [0.54, 0.60] |
| Double DQN | 0.61 [0.59, 0.62] | — | 0.53 [0.51, 0.54] | 0.28 [0.26, 0.29] | 0.01 [0.01, 0.02] | 0.59 [0.56, 0.62] | 0.63 [0.61, 0.66] |
| PPO (eq. budget) | 0.67 [0.66, 0.69] | 0.47 [0.46, 0.49] | — | 0.16 [0.14, 0.18] | 0.00 [0.00, 0.01] | 0.81 [0.78, 0.84] | 0.91 [0.89, 0.93] |
| PPO (final) | 0.84 [0.83, 0.86] | 0.72 [0.71, 0.74] | 0.84 [0.82, 0.86] | — | 0.01 [0.01, 0.03] | 0.89 [0.86, 0.91] | 0.91 [0.88, 0.93] |
| heuristic | 1.00 [1.00, 1.00] | 0.99 [0.98, 0.99] | 1.00 [0.99, 1.00] | 0.99 [0.97, 0.99] | — | 1.00 [0.98, 1.00] | 1.00 [0.98, 1.00] |
| seq_random | 0.51 [0.48, 0.54] | 0.41 [0.38, 0.44] | 0.19 [0.16, 0.22] | 0.11 [0.09, 0.14] | 0.00 [0.00, 0.02] | — | 0.66 [0.58, 0.72] |
| masked_random | 0.43 [0.40, 0.46] | 0.37 [0.34, 0.39] | 0.09 [0.07, 0.11] | 0.09 [0.07, 0.12] | 0.00 [0.00, 0.02] | 0.34 [0.28, 0.42] | — |

Learned vs learned agents: 27540 games, draw rate 0.52, mean length 66.4 turns.

## T4 (small (6-12)): score of the row against the column (draw = 1/2) [95% Wilson CI]

| | DQN | Double DQN | PPO (eq. budget) | PPO (final) | heuristic | seq_random | masked_random |
|---|---|---|---|---|---|---|---|
| DQN | — | 0.22 [0.20, 0.24] | 0.39 [0.36, 0.42] | 0.09 [0.07, 0.11] | 0.00 [0.00, 0.01] | 0.52 [0.46, 0.57] | 0.66 [0.61, 0.70] |
| Double DQN | 0.78 [0.76, 0.80] | — | 0.77 [0.74, 0.79] | 0.39 [0.36, 0.42] | 0.03 [0.02, 0.05] | 0.77 [0.72, 0.81] | 0.84 [0.80, 0.87] |
| PPO (eq. budget) | 0.61 [0.58, 0.64] | 0.23 [0.21, 0.26] | — | 0.06 [0.04, 0.08] | 0.00 [0.00, 0.02] | 0.86 [0.80, 0.90] | 0.99 [0.96, 1.00] |
| PPO (final) | 0.91 [0.89, 0.93] | 0.61 [0.58, 0.64] | 0.94 [0.92, 0.96] | — | 0.04 [0.02, 0.08] | 0.97 [0.94, 0.99] | 0.98 [0.94, 0.99] |
| heuristic | 1.00 [0.99, 1.00] | 0.97 [0.95, 0.98] | 1.00 [0.98, 1.00] | 0.96 [0.92, 0.98] | — | 1.00 [0.94, 1.00] | 1.00 [0.94, 1.00] |
| seq_random | 0.48 [0.43, 0.54] | 0.23 [0.19, 0.28] | 0.14 [0.10, 0.20] | 0.03 [0.01, 0.06] | 0.00 [0.00, 0.06] | — | 0.88 [0.77, 0.94] |
| masked_random | 0.34 [0.30, 0.39] | 0.16 [0.13, 0.20] | 0.01 [0.00, 0.04] | 0.02 [0.01, 0.06] | 0.00 [0.00, 0.06] | 0.12 [0.06, 0.23] | — |

Learned vs learned agents: 9180 games, draw rate 0.28, mean length 43.2 turns.

## T4 (medium (16-22)): score of the row against the column (draw = 1/2) [95% Wilson CI]

| | DQN | Double DQN | PPO (eq. budget) | PPO (final) | heuristic | seq_random | masked_random |
|---|---|---|---|---|---|---|---|
| DQN | — | 0.48 [0.46, 0.49] | 0.28 [0.26, 0.30] | 0.19 [0.17, 0.21] | 0.00 [0.00, 0.01] | 0.45 [0.40, 0.49] | 0.52 [0.48, 0.56] |
| Double DQN | 0.52 [0.51, 0.54] | — | 0.41 [0.38, 0.43] | 0.24 [0.22, 0.26] | 0.00 [0.00, 0.01] | 0.49 [0.45, 0.54] | 0.53 [0.49, 0.57] |
| PPO (eq. budget) | 0.72 [0.70, 0.74] | 0.59 [0.57, 0.62] | — | 0.21 [0.18, 0.24] | 0.00 [0.00, 0.01] | 0.80 [0.75, 0.84] | 0.89 [0.85, 0.92] |
| PPO (final) | 0.81 [0.79, 0.83] | 0.76 [0.74, 0.78] | 0.79 [0.76, 0.82] | — | 0.00 [0.00, 0.02] | 0.84 [0.79, 0.88] | 0.88 [0.83, 0.91] |
| heuristic | 1.00 [0.99, 1.00] | 1.00 [0.99, 1.00] | 1.00 [0.99, 1.00] | 1.00 [0.98, 1.00] | — | 1.00 [0.96, 1.00] | 1.00 [0.96, 1.00] |
| seq_random | 0.55 [0.51, 0.60] | 0.51 [0.46, 0.55] | 0.20 [0.16, 0.25] | 0.16 [0.12, 0.21] | 0.00 [0.00, 0.04] | — | 0.56 [0.46, 0.66] |
| masked_random | 0.48 [0.44, 0.52] | 0.47 [0.43, 0.51] | 0.11 [0.08, 0.15] | 0.12 [0.09, 0.17] | 0.00 [0.00, 0.04] | 0.44 [0.34, 0.54] | — |

Learned vs learned agents: 13770 games, draw rate 0.63, mean length 77.1 turns **(above 50%: the epsilon 0.05 pass of §10.3 applies)**.

## T4 (large (28-30)): score of the row against the column (draw = 1/2) [95% Wilson CI]

| | DQN | Double DQN | PPO (eq. budget) | PPO (final) | heuristic | seq_random | masked_random |
|---|---|---|---|---|---|---|---|
| DQN | — | 0.49 [0.46, 0.52] | 0.35 [0.31, 0.39] | 0.20 [0.17, 0.24] | 0.00 [0.00, 0.02] | 0.55 [0.47, 0.62] | 0.55 [0.48, 0.62] |
| Double DQN | 0.51 [0.48, 0.54] | — | 0.41 [0.37, 0.45] | 0.19 [0.16, 0.22] | 0.00 [0.00, 0.02] | 0.54 [0.46, 0.61] | 0.53 [0.46, 0.60] |
| PPO (eq. budget) | 0.65 [0.61, 0.69] | 0.59 [0.55, 0.63] | — | 0.21 [0.17, 0.27] | 0.00 [0.00, 0.04] | 0.77 [0.67, 0.84] | 0.82 [0.73, 0.89] |
| PPO (final) | 0.80 [0.76, 0.83] | 0.81 [0.78, 0.84] | 0.79 [0.73, 0.83] | — | 0.00 [0.00, 0.04] | 0.86 [0.77, 0.91] | 0.86 [0.77, 0.91] |
| heuristic | 1.00 [0.98, 1.00] | 1.00 [0.98, 1.00] | 1.00 [0.96, 1.00] | 1.00 [0.96, 1.00] | — | 1.00 [0.89, 1.00] | 1.00 [0.89, 1.00] |
| seq_random | 0.45 [0.38, 0.53] | 0.46 [0.39, 0.54] | 0.23 [0.16, 0.33] | 0.14 [0.09, 0.23] | 0.00 [0.00, 0.11] | — | 0.50 [0.33, 0.67] |
| masked_random | 0.45 [0.38, 0.52] | 0.47 [0.40, 0.54] | 0.18 [0.11, 0.27] | 0.14 [0.09, 0.23] | 0.00 [0.00, 0.11] | 0.50 [0.33, 0.67] | — |

Learned vs learned agents: 4590 games, draw rate 0.65, mean length 80.9 turns **(above 50%: the epsilon 0.05 pass of §10.3 applies)**.

## T5: orders per agent (every turn but the last of each game)

| group | algorithm | agents | orders per turn | rejected orders | troops per move order |
|---|---|---|---|---|---|
| all | DQN | 6 | 4.56 | 0.024 | 17.5 |
| all | Double DQN | 6 | 4.44 | 0.013 | 22.3 |
| all | PPO (eq. budget) | 3 | 5.00 | 0.295 | 6.8 |
| all | PPO (final) | 3 | 5.00 | 0.333 | 11.4 |
| all | heuristic | 1 | 3.67 | 0.018 | 16.3 |
| all | seq_random | 1 | 4.73 | 0.023 | 12.0 |
| all | masked_random | 1 | 5.00 | 0.179 | 5.6 |
| small (6-12) | DQN | 6 | 4.41 | 0.034 | 26.9 |
| small (6-12) | Double DQN | 6 | 4.38 | 0.023 | 25.4 |
| small (6-12) | PPO (eq. budget) | 3 | 5.00 | 0.329 | 7.2 |
| small (6-12) | PPO (final) | 3 | 5.00 | 0.388 | 10.8 |
| small (6-12) | heuristic | 1 | 2.60 | 0.026 | 14.1 |
| small (6-12) | seq_random | 1 | 4.50 | 0.038 | 11.0 |
| small (6-12) | masked_random | 1 | 5.00 | 0.227 | 5.5 |
| medium (16-22) | DQN | 6 | 4.57 | 0.021 | 14.9 |
| medium (16-22) | Double DQN | 6 | 4.45 | 0.011 | 21.9 |
| medium (16-22) | PPO (eq. budget) | 3 | 5.00 | 0.288 | 6.8 |
| medium (16-22) | PPO (final) | 3 | 5.00 | 0.316 | 11.7 |
| medium (16-22) | heuristic | 1 | 3.85 | 0.016 | 16.7 |
| medium (16-22) | seq_random | 1 | 4.78 | 0.020 | 12.6 |
| medium (16-22) | masked_random | 1 | 5.00 | 0.169 | 5.7 |
| large (28-30) | DQN | 6 | 4.74 | 0.022 | 17.4 |
| large (28-30) | Double DQN | 6 | 4.46 | 0.012 | 21.2 |
| large (28-30) | PPO (eq. budget) | 3 | 5.00 | 0.279 | 6.2 |
| large (28-30) | PPO (final) | 3 | 5.00 | 0.337 | 10.9 |
| large (28-30) | heuristic | 1 | 4.58 | 0.018 | 16.6 |
| large (28-30) | seq_random | 1 | 4.84 | 0.017 | 11.1 |
| large (28-30) | masked_random | 1 | 5.00 | 0.159 | 5.4 |

# Tournament T2, epsilon 0.05 pass of §10.3 (learned agents, buckets with > 50% draws)

18360 games.

## T3: Bradley-Terry ratings (Elo units, mean rating = 0)

| group | algorithm | rating [95% CI] | per seed |
|---|---|---|---|
| all | DQN | -81 [-159, -3] (t, seeds) | s1 -173, s2 -101, s3 -88, s4 +31, s5 -23, s6 -133 |
| all | Double DQN | -45 [-120, +30] (t, seeds) | s1 +26, s2 -31, s3 -50, s4 -67, s5 -169, s6 +23 |
| all | PPO (eq. budget) | +43 [+3, +83] (t, seeds) | s1 +28, s2 +60, s3 +41 |
| all | PPO (final) | +209 [-35, +453] (t, seeds) | s1 +212, s2 +306, s3 +109 |
| medium (16-22) | DQN | -87 [-162, -11] (t, seeds) | s1 -172, s2 -106, s3 -99, s4 +21, s5 -25, s6 -139 |
| medium (16-22) | Double DQN | -42 [-124, +40] (t, seeds) | s1 +35, s2 -31, s3 -51, s4 -69, s5 -174, s6 +38 |
| medium (16-22) | PPO (eq. budget) | +49 [+17, +82] (t, seeds) | s1 +38, s2 +64, s3 +46 |
| medium (16-22) | PPO (final) | +208 [-44, +460] (t, seeds) | s1 +237, s2 +291, s3 +95 |
| large (28-30) | DQN | -63 [-147, +21] (t, seeds) | s1 -169, s2 -86, s3 -55, s4 +61, s5 -16, s6 -114 |
| large (28-30) | Double DQN | -52 [-107, +2] (t, seeds) | s1 -3, s2 -33, s3 -48, s4 -58, s5 -151, s6 -23 |
| large (28-30) | PPO (eq. budget) | +23 [-39, +86] (t, seeds) | s1 -3, s2 +48, s3 +25 |
| large (28-30) | PPO (final) | +208 [-72, +488] (t, seeds) | s1 +138, s2 +338, s3 +148 |

| group | H3: rating Double DQN - DQN, paired by seed [95% t CI] | per seed |
|---|---|---|
| all | +36 [-107, +180] | s1 +198, s2 +70, s3 +38, s4 -98, s5 -147, s6 +156 |
| medium (16-22) | +45 [-104, +193] | s1 +207, s2 +75, s3 +49, s4 -90, s5 -149, s6 +177 |
| large (28-30) | +11 [-114, +135] | s1 +166, s2 +53, s3 +8, s4 -119, s5 -135, s6 +91 |

## T4 (all): score of the row against the column (draw = 1/2) [95% Wilson CI]

| | DQN | Double DQN | PPO (eq. budget) | PPO (final) |
|---|---|---|---|---|
| DQN | — | 0.47 [0.45, 0.48] | 0.28 [0.26, 0.30] | 0.18 [0.17, 0.20] |
| Double DQN | 0.53 [0.52, 0.55] | — | 0.40 [0.38, 0.42] | 0.22 [0.20, 0.24] |
| PPO (eq. budget) | 0.72 [0.70, 0.74] | 0.60 [0.58, 0.62] | — | 0.23 [0.20, 0.25] |
| PPO (final) | 0.82 [0.80, 0.83] | 0.78 [0.76, 0.80] | 0.77 [0.75, 0.80] | — |

Learned vs learned agents: 18360 games, draw rate 0.61, mean length 77.2 turns.

## T4 (medium (16-22)): score of the row against the column (draw = 1/2) [95% Wilson CI]

| | DQN | Double DQN | PPO (eq. budget) | PPO (final) |
|---|---|---|---|---|
| DQN | — | 0.46 [0.45, 0.48] | 0.26 [0.23, 0.28] | 0.18 [0.16, 0.20] |
| Double DQN | 0.54 [0.52, 0.55] | — | 0.40 [0.38, 0.43] | 0.23 [0.21, 0.25] |
| PPO (eq. budget) | 0.74 [0.72, 0.77] | 0.60 [0.57, 0.62] | — | 0.22 [0.19, 0.25] |
| PPO (final) | 0.82 [0.80, 0.84] | 0.77 [0.75, 0.79] | 0.78 [0.75, 0.81] | — |

Learned vs learned agents: 13770 games, draw rate 0.60, mean length 75.9 turns.

## T4 (large (28-30)): score of the row against the column (draw = 1/2) [95% Wilson CI]

| | DQN | Double DQN | PPO (eq. budget) | PPO (final) |
|---|---|---|---|---|
| DQN | — | 0.49 [0.46, 0.51] | 0.36 [0.32, 0.40] | 0.20 [0.17, 0.23] |
| Double DQN | 0.51 [0.49, 0.54] | — | 0.40 [0.36, 0.44] | 0.18 [0.15, 0.22] |
| PPO (eq. budget) | 0.64 [0.60, 0.68] | 0.60 [0.56, 0.64] | — | 0.24 [0.20, 0.30] |
| PPO (final) | 0.80 [0.77, 0.83] | 0.82 [0.78, 0.85] | 0.76 [0.70, 0.80] | — |

Learned vs learned agents: 4590 games, draw rate 0.65, mean length 81.0 turns.

## T5: orders per agent (every turn but the last of each game)

| group | algorithm | agents | orders per turn | rejected orders | troops per move order |
|---|---|---|---|---|---|
| all | DQN | 6 | 4.61 | 0.023 | 13.7 |
| all | Double DQN | 6 | 4.45 | 0.012 | 20.2 |
| all | PPO (eq. budget) | 3 | 5.00 | 0.290 | 6.6 |
| all | PPO (final) | 3 | 5.00 | 0.321 | 11.5 |
| medium (16-22) | DQN | 6 | 4.58 | 0.023 | 13.7 |
| medium (16-22) | Double DQN | 6 | 4.45 | 0.012 | 20.8 |
| medium (16-22) | PPO (eq. budget) | 3 | 5.00 | 0.292 | 6.8 |
| medium (16-22) | PPO (final) | 3 | 5.00 | 0.317 | 11.7 |
| large (28-30) | DQN | 6 | 4.70 | 0.023 | 13.9 |
| large (28-30) | Double DQN | 6 | 4.46 | 0.013 | 18.3 |
| large (28-30) | PPO (eq. budget) | 3 | 5.00 | 0.284 | 6.1 |
| large (28-30) | PPO (final) | 3 | 5.00 | 0.333 | 11.0 |

