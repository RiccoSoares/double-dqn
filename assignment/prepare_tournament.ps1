# Copy the tournament models into assignment/results/models and write the pinned spec (SPEC.md §10.1).
# Run from the worktree root after the Q and PPO runs and eval_ppo (which picks ppo_eq):
#   powershell -File assignment/prepare_tournament.ps1
$env:PYTHONPATH = '.'
$env:PYTHONUTF8 = '1'
$q = 'assignment/results/models/q'
$ppo = 'assignment/results/models/ppo'
New-Item -ItemType Directory -Force $q, $ppo | Out-Null
Get-ChildItem assignment/runs/main -Directory | ForEach-Object {
    $final = Join-Path $_.FullName 'checkpoints/final.pt'
    if (Test-Path $final) { Copy-Item $final "$q/$($_.Name).pt" -Force }
}
$itEq = (Get-Content assignment/results/ppo_eval.json -Raw | ConvertFrom-Json).it_eq
Get-ChildItem assignment/runs/ppo -Directory | ForEach-Object {
    $s = $_.Name -replace '\D', ''
    $ck = Join-Path $_.FullName 'K05/checkpoints'
    python -m assignment.pad_checkpoint "$ck/final.pt" "$ppo/ppo_s$s.pt"
    if ($itEq) { python -m assignment.pad_checkpoint ("$ck/checkpoint_{0:D6}.pt" -f [int]$itEq) "$ppo/ppo_eq_s$s.pt" }
}
python -m assignment.make_specs --q-models $q --ppo-models $ppo --out assignment/results/tournament/spec.json
