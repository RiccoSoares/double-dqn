# PPO arm (SPEC.md §8.1): the research trainer on the assignment's maps, K=5, 100 turns, 1000 iterations.
# Run from the worktree root:   powershell -File assignment/run_ppo.ps1 [-Seeds 1,2,3] [-Workers 12]
param([string[]]$Seeds = @('1', '2', '3'), [int]$Workers = 12, [int]$Iterations = 1000)
# -File passes "1,2,3" as one string; -Command and & pass an array: accept both
$Seeds = @($Seeds -split ',' | Where-Object { $_ -ne '' } | ForEach-Object { [int]$_ })
$env:PYTHONPATH = '.'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$maps = 'a_tri_3,a_line_3,a_ring_4,a_line_4,a_bowtie_5,ring_6,simple_6,triangle_6'
foreach ($s in $Seeds) {
    $o = "assignment/runs/ppo/s$s"
    if (Test-Path "$o/results.json") { continue }
    New-Item -ItemType Directory -Force $o | Out-Null
    python -m assignment.train_ppo --map-names $maps --k-values 5 --num-iterations $Iterations --num-workers $Workers `
        --seed $s --max-turns 100 --eval-interval 0 --save-intermediate --checkpoint-interval 10 --output-dir $o `
        *> "$o/stdout.txt"
}
"ppo runs done"
