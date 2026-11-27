# Copy the small outputs of assignment/runs/ (ignored by git) into assignment/results/ (versioned),
# so the tables and most figures can be redone from git alone (SPEC.md §16, decision 5):
# - runs_light/<run>/: config.json, results.json, log.jsonl and eval/*.json of every Q run
#   (the per-decision .dec.npy files, ~6 MB each, stay out: P5 and P6 need them);
# - ppo_runs/<seed>/: the PPO runs' results.json;
# - tournament/<t1|t2|t2_eps05>/: ratings.csv, pairwise.csv and the round robin's figures
#   (results.json and outcomes.jsonl, 11-36 MB each, stay in runs/).
#   powershell -File assignment/archive_results.ps1
$src = 'assignment/runs'
$dst = 'assignment/results'
Get-ChildItem "$src/main" -Directory | ForEach-Object {
    $d = "$dst/runs_light/$($_.Name)"
    New-Item -ItemType Directory -Force "$d/eval" | Out-Null
    foreach ($f in 'config.json', 'results.json', 'log.jsonl') { Copy-Item (Join-Path $_.FullName $f) $d -Force }
    Copy-Item (Join-Path $_.FullName 'eval/*.json') "$d/eval" -Force
}
Get-ChildItem "$src/ppo" -Directory | ForEach-Object {
    New-Item -ItemType Directory -Force "$dst/ppo_runs/$($_.Name)" | Out-Null
    Copy-Item (Join-Path $_.FullName 'results.json') "$dst/ppo_runs/$($_.Name)" -Force
}
foreach ($t in 't1', 't2', 't2_eps05') {
    if (-not (Test-Path "$src/tournament/$t/ratings.csv")) { continue }
    New-Item -ItemType Directory -Force "$dst/tournament/$t" | Out-Null
    Copy-Item "$src/tournament/$t/*.csv", "$src/tournament/$t/*.png" "$dst/tournament/$t" -Force
}
"archived to $dst"
