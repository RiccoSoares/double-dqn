# Main DQN / DDQN runs (SPEC.md §11, step 3): 6 paired seeds per algorithm, 2 M transitions each,
# in waves of 6 processes. Run from the worktree root:   powershell -File assignment/run_main.ps1 [-Seeds 1,2,3]
param([string[]]$Seeds = @('1', '2', '3', '4', '5', '6'), [int]$Wave = 6, [int]$Transitions = 2000000)
# -File passes "1,2,3" as one string; -Command and & pass an array: accept both
$Seeds = @($Seeds -split ',' | Where-Object { $_ -ne '' } | ForEach-Object { [int]$_ })
$env:PYTHONPATH = '.'
$env:PYTHONUTF8 = '1'
$jobs = foreach ($s in $Seeds) { foreach ($a in 'dqn', 'ddqn') { @{ algo = $a; seed = $s } } }
for ($i = 0; $i -lt $jobs.Count; $i += $Wave) {
    $procs = foreach ($j in $jobs[$i..([Math]::Min($i + $Wave, $jobs.Count) - 1)]) {
        $o = "assignment/runs/main/$($j.algo)_s$($j.seed)"
        if (Test-Path "$o/results.json") { continue }
        New-Item -ItemType Directory -Force $o | Out-Null
        Start-Process python -ArgumentList "-m assignment.train_q --algo $($j.algo) --seed $($j.seed) --out-dir $o --transitions $Transitions --main" `
            -RedirectStandardOutput "$o/stdout.txt" -RedirectStandardError "$o/stderr.txt" -NoNewWindow -PassThru
    }
    if ($procs) { $procs | Wait-Process }
}
"main runs done"
