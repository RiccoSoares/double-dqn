# Tournaments T1 (training maps) and T2 (the 18 larger maps) (SPEC.md §10.3). Resumable.
#   powershell -File assignment/run_tournament.ps1 [-Workers 10] [-Games 10]
param([int]$Workers = 10, [int]$Games = 10)
$env:PYTHONPATH = '.'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$spec = 'assignment/results/tournament/spec.json'
$t1 = 'a_tri_3,a_line_3,a_ring_4,a_line_4,a_bowtie_5,ring_6,simple_6,triangle_6'
$t2 = 'medium_8,star_8,double_hub_8,hex_grid_10,large_10,dense_12,dense_mesh_16,hub_spoke_16,hex_grid_18,ring_cross_18,bipartite_20,corridor_20,dual_hub_20,grid_20,corridor_22,corridor_28,grid_30,hub_ring_30'
foreach ($run in @(@('t1', $t1), @('t2', $t2))) {
    $out = "assignment/runs/tournament/$($run[0])"
    New-Item -ItemType Directory -Force $out | Out-Null
    python -m assignment.tournament --spec $spec --maps $run[1] --games-per-map $Games --workers $Workers `
        --anchor masked_random --reference-agent masked_random --output-dir $out --resume *> "$out/stdout.txt"
}
"tournaments done"
