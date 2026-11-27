"""Shared constants of the assignment (see SPEC.md §3 and §6.5)."""
from parallel_risk.env.reward_shaping import RewardShapingConfig

# Training maps: the new 3-5-territory maps (assignment/maps.py) plus the existing 6-territory maps.
TRAIN_MAPS = ('a_tri_3', 'a_line_3', 'a_ring_4', 'a_line_4', 'a_bowtie_5', 'ring_6', 'simple_6', 'triangle_6')

# Tournament T2: every registered research map larger than the training maps (8-30 territories).
T2_MAPS = ('medium_8', 'star_8', 'double_hub_8', 'hex_grid_10', 'large_10', 'dense_12',
           'dense_mesh_16', 'hub_spoke_16', 'hex_grid_18', 'ring_cross_18', 'bipartite_20', 'corridor_20',
           'dual_hub_20', 'grid_20', 'corridor_22', 'corridor_28', 'grid_30', 'hub_ring_30')

K = 5                     # orders per turn (max micro-step decisions before the forced end of turn)
NB = 4                    # troop bins: c_k(X) = ceil(k X / 4), k = 1..4
MAX_TURNS = 100
GAMMA = 0.95              # Q arms, per turn (= 0.99^5 per decision); 1 between micro-steps; 0 at a terminal
GAMMA_PPO = 0.99          # the research PPO's per-turn discount (one PPO decision per turn)
ENV_ROWS = 10             # max_actions_per_turn of the env (rows of the action array)
R_TRAIN = 3               # region slots at training time (most regions on any training map)
R_PAD = 5                 # region slots at play time (grid_30 has 5), zero-padded at load
LOG100 = 4.61512051684126  # log1p(100), the troop scale of graph_wrapper


def reward_config():
    """The research shaping (+/-0.05 per territory, +/-1 terminal, 0 at the turn limit), same for all arms."""
    return RewardShapingConfig()
