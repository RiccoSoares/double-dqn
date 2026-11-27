"""The assignment's new training maps (3 to 5 territories), registered on import.

They are registered here, never in parallel_risk/env/map_config.py: registering
there would change unique_maps(), the default roster of every research tool, and
the seeds of the research round robins.

Every entry point imports this module at top level, so spawned workers (PPO
rollout workers, round-robin workers) re-import it and see the maps.

The env has no neutral territories, so a map with an odd number of territories
gives one player an extra territory. The home-region bonuses below were chosen by
measurement (masked random vs masked random, K=5, 400 games, max_turns 100) to
keep the seats close to even; seats alternate in training and evaluation anyway.

| map          | n | edges | agent_0 | agent_1 | regions (bonus)              | seat-0 / seat-1 / draw |
|--------------|---|-------|---------|---------|------------------------------|------------------------|
| a_tri_3      | 3 | 3     | {0}     | {1, 2}  | solo [0] (2), pair [1,2] (1) | 0.46 / 0.54 / 0.00     |
| a_line_3     | 3 | 2     | {1}     | {0, 2}  | solo [1] (3), pair [0,2] (1) | 0.46 / 0.54 / 0.00     |
| a_ring_4     | 4 | 4     | {0, 1}  | {2, 3}  | left [0,1] (2), right [2,3] (2) | symmetric           |
| a_line_4     | 4 | 3     | {0, 1}  | {2, 3}  | left [0,1] (2), right [2,3] (2) | symmetric           |
| a_bowtie_5   | 5 | 6     | {0, 1}  | {2,3,4} | west [0,1] (3), east [3,4] (3) | 0.38 / 0.58 / 0.04   |

a_bowtie_5 is two triangles sharing the hub 2, which agent_1 holds; no integer
bonus pair balanced it without adding draws (west 8 / east 7 gave 0.56/0.34/0.10).
"""
import numpy as np

from parallel_risk.env.map_config import MapConfig, MapRegistry, _mirror_half


def _build(n, edges, agent0_nodes, regions, bonuses):
    adjacency_list = {i: [] for i in range(n)}
    for a, b in edges:
        adjacency_list[a].append(b)
        adjacency_list[b].append(a)
    for k in adjacency_list:
        adjacency_list[k] = sorted(adjacency_list[k])
    adjacency_matrix = np.zeros((n, n), dtype=np.int8)
    for src, nbrs in adjacency_list.items():
        for dst in nbrs:
            adjacency_matrix[src, dst] = 1
    initial_ownership = np.ones(n, dtype=np.int8)
    initial_ownership[list(agent0_nodes)] = 0
    return MapConfig(n_territories=n, adjacency_list=adjacency_list, adjacency_matrix=adjacency_matrix,
                     initial_ownership=initial_ownership, regions=regions, region_bonuses=bonuses)


def create_a_tri_3_map():
    """Triangle K3. agent_0 holds 0 alone (bonus 2); agent_1 holds the pair 1-2 (bonus 1)."""
    return _build(3, [(0, 1), (1, 2), (0, 2)], [0],
                  {'solo': [0], 'pair': [1, 2]}, {'solo': 2, 'pair': 1})


def create_a_line_3_map():
    """Path 0-1-2. agent_0 holds the middle 1 (bonus 3); agent_1 holds both ends (bonus 1)."""
    return _build(3, [(0, 1), (1, 2)], [1],
                  {'solo': [1], 'pair': [0, 2]}, {'solo': 3, 'pair': 1})


def _mirrored_4(cross_edges):
    adjacency_list, adjacency_matrix, initial_ownership = _mirror_half(4, {0: [1], 1: [0]}, cross_edges)
    return MapConfig(n_territories=4, adjacency_list=adjacency_list, adjacency_matrix=adjacency_matrix,
                     initial_ownership=initial_ownership,
                     regions={'left': [0, 1], 'right': [2, 3]}, region_bonuses={'left': 2, 'right': 2})


def create_a_ring_4_map():
    """Cycle 0-1-2-3-0; agent_0 holds 0-1, agent_1 holds 2-3 (mirror-symmetric)."""
    return _mirrored_4([(1, 2), (0, 3)])


def create_a_line_4_map():
    """Path 0-1-2-3 with the bottleneck 1-2; agent_0 holds 0-1, agent_1 holds 2-3 (mirror-symmetric)."""
    return _mirrored_4([(1, 2)])


def create_a_bowtie_5_map():
    """Two triangles 0-1-2 and 2-3-4 sharing the hub 2. agent_0 holds 0-1; agent_1 holds 2, 3, 4."""
    return _build(5, [(0, 1), (0, 2), (1, 2), (2, 3), (2, 4), (3, 4)], [0, 1],
                  {'west': [0, 1], 'east': [3, 4]}, {'west': 3, 'east': 3})


NEW_MAPS = {
    'a_tri_3': create_a_tri_3_map,
    'a_line_3': create_a_line_3_map,
    'a_ring_4': create_a_ring_4_map,
    'a_line_4': create_a_line_4_map,
    'a_bowtie_5': create_a_bowtie_5_map,
}

for _name, _fn in NEW_MAPS.items():
    MapRegistry.register(_name, _fn)
