# Exploratory self-play fine-tune (assignment/SELFPLAY.md): each final 2 M checkpoint keeps training against a pool
# of frozen snapshots of itself, then the final checkpoints are evaluated (also against their own pool).
# Run from the repository root:   powershell -File assignment/run_selfplay.ps1 [-Seeds 1,2,3] [-Wave 6|3]
param([string[]]$Seeds = @('1', '2', '3'), [int]$Wave = 6, [int]$Transitions = 500000, [int]$PoolEvery = 100000,
      [int]$EvalWorkers = 6, [int]$EvalGames = 100, [int]$EvalMC = 64)
$Seeds = @($Seeds -split ',' | Where-Object { $_ -ne '' } | ForEach-Object { [int]$_ })
$env:PYTHONPATH = '.'
$env:PYTHONUTF8 = '1'
$jobs = foreach ($s in $Seeds) { foreach ($a in 'dqn', 'ddqn') { @{ algo = $a; seed = $s } } }
for ($i = 0; $i -lt $jobs.Count; $i += $Wave) {
    $procs = foreach ($j in $jobs[$i..([Math]::Min($i + $Wave, $jobs.Count) - 1)]) {
        $o = "assignment/runs/selfplay/$($j.algo)_s$($j.seed)"
        if (Test-Path "$o/results.json") { continue }
        New-Item -ItemType Directory -Force $o | Out-Null
        $init = "assignment/results/models/q/$($j.algo)_s$($j.seed).pt"
        Start-Process python -ArgumentList ("-m assignment.train_q --algo $($j.algo) --seed $($j.seed) --out-dir $o " +
            "--transitions $Transitions --init-ckpt $init --eps-start 0.05 --eps-end 0.05 " +
            "--opponent pool --pool-every $PoolEvery --pool-eps 0.05") `
            -RedirectStandardOutput "$o/stdout.txt" -RedirectStandardError "$o/stderr.txt" -NoNewWindow -PassThru
    }
    if ($procs) { $procs | Wait-Process }
}
"self-play runs done; evaluating the final checkpoints"
$runs = foreach ($j in $jobs) { "assignment/runs/selfplay/$($j.algo)_s$($j.seed)" }
python -m assignment.eval_runs --runs $runs --only-final --vs-pool --workers $EvalWorkers --games $EvalGames --mc $EvalMC
"evaluation done: assignment/runs/selfplay/*/eval/final.json"
