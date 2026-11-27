# The draw pass of SPEC.md §10.3: when, in a T2 bucket, learned-vs-learned games draw more than 50%
# of the time (analysis/tournament.py flags it), the learned agents (dqn, ddqn, ppo, ppo_eq) replay
# that bucket's maps with epsilon 0.05 on the qnet agents. Resumable.
#   powershell -File assignment/run_tournament_eps05.ps1 -Maps <comma-separated maps> [-Workers 8] [-Games 10]
param([Parameter(Mandatory = $true)][string]$Maps, [int]$Workers = 8, [int]$Games = 10)
$env:PYTHONPATH = '.'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$spec = 'assignment/results/tournament/spec_eps05.json'
python -m assignment.make_specs --q-models assignment/results/models/q --ppo-models assignment/results/models/ppo `
    --no-references --q-epsilon 0.05 --out $spec
$out = 'assignment/runs/tournament/t2_eps05'
New-Item -ItemType Directory -Force $out | Out-Null
# no anchor among these agents: ratings have mean 0
python -m assignment.tournament --spec $spec --maps $Maps --games-per-map $Games --workers $Workers `
    --anchor none --reference-agent none --output-dir $out --resume *> "$out/stdout.txt"
"eps05 pass done"
