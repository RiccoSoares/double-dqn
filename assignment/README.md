# DQN e Double DQN no parallel-risk-gym

Trabalho da disciplina sobre Double DQN. **Os resultados estão em [RESULTS.md](RESULTS.md).** A especificação completa, com as decisões e o registro da validação, está em [SPEC.md](SPEC.md).

Tudo roda a partir da raiz do repositório, no PowerShell (os comentários dos scripts e a SPEC chamam essa pasta de "raiz do worktree", o lugar onde o trabalho foi feito):

```powershell
$env:PYTHONPATH = '.'; $env:PYTHONUTF8 = '1'
```

O interpretador compartilhado não tem pytest e não se instalam pacotes nele; os testes usam um executor próprio.

## Passos

| Passo | Comando | Saída |
|---|---|---|
| Testes | `python -m assignment.tests.run` | 58 testes |
| Conjunto fixo de estados S_ref (uma vez; já versionado) | `python -m assignment.heldout generate` | `assignment/data/heldout_states.npz` |
| Runs Q principais (6 seeds × DQN/DDQN, 2 M transições, ondas de 6) | `powershell -File assignment/run_main.ps1` | `assignment/runs/main/<algo>_s<seed>/` |
| PPO (3 seeds, 1 000 iterações) | `powershell -File assignment/run_ppo.ps1` | `assignment/runs/ppo/s<seed>/` |
| Avaliação de todos os checkpoints Q | `python -m assignment.eval_runs --runs (Get-ChildItem assignment/runs/main -Directory).FullName` | `<run>/eval/*.json` |
| Avaliação do PPO (escolhe também o `ppo_eq`) | `python -m assignment.eval_ppo --runs assignment/runs/ppo/s1 assignment/runs/ppo/s2 assignment/runs/ppo/s3 --q-runs (Get-ChildItem assignment/runs/main -Directory).FullName --out assignment/results/ppo_eval.json` | JSON |
| Modelos e spec do torneio (copia os `final.pt` Q, faz o padding do PPO final e do `ppo_eq`, fixa os SHA-256) | `powershell -File assignment/prepare_tournament.ps1` | `assignment/results/models/`, `assignment/results/tournament/spec.json` |
| Torneios T1 (mapas de treino) e T2 (os 18 mapas maiores) | `powershell -File assignment/run_tournament.ps1 -Workers 8` | `assignment/runs/tournament/t1`, `t2` |
| Passe com ε = 0,05 da regra de empates (§10.3), nos mapas dos buckets em que ela disparar | `powershell -File assignment/run_tournament_eps05.ps1 -Maps <mapas>` | `assignment/runs/tournament/t2_eps05` |
| Cópia das saídas pequenas de `runs/` para `results/` (versionada) | `powershell -File assignment/archive_results.ps1` | `assignment/results/runs_light`, `ppo_runs`, `tournament/<execução>` |
| Figuras e tabelas | `python -m assignment.analysis.plots --runs ... --ppo-eval assignment/results/ppo_eval.json --out assignment/results/figures`; `python -m assignment.analysis.tables --runs ... --ppo-eval assignment/results/ppo_eval.json --out assignment/results/tables` | P1 a P7, T1 e T2 (PNG, PDF, Markdown) |
| Tabelas e figura do torneio | `python -m assignment.analysis.tournament --t1 assignment/runs/tournament/t1 --t2 assignment/runs/tournament/t2 --out assignment/results` (mais `--t2-eps05 assignment/runs/tournament/t2_eps05` se a regra de empates da §10.3 disparar) | P8, T3 a T5 e a regra de empates |
| Figuras do relatório no tamanho impresso (mesmos dados; texto de 7 a 8 pt, só PDF, sem tabelas; não toca em `results/`) | `python -m assignment.analysis.plots --runs ... --ppo-eval assignment/results/ppo_eval.json --out assignment/report/media --paper`; `python -m assignment.analysis.tournament --t1 assignment/runs/tournament/t1 --t2 assignment/runs/tournament/t2 --t2-eps05 assignment/runs/tournament/t2_eps05 --out assignment/report/media --paper` | P1 a P8 em `assignment/report/media/` (PDF) |
| Figuras das posições iniciais dos mapas (não dependem de nenhuma execução; desenhadas com `parallel_risk/env/map_viz.py`) | `python -m assignment.analysis.map_figures --out assignment/results/figures`; para o relatório, `python -m assignment.analysis.map_figures --out assignment/report/media --paper` | M1 (os 8 mapas de treino) e M2a e M2b (os 18 mapas do T2) |

Um checkpoint avulso pode ser avaliado com `python -m assignment.evaluate --ckpt <arquivo.pt> --games 50`. Para um checkpoint PPO, acrescente `--kind ppo`.

## Organização

| Arquivo | Conteúdo |
|---|---|
| `maps.py` | os 5 mapas novos (3 a 5 territórios), registrados na importação |
| `config.py` | mapas, K, faixas, γ, larguras de região |
| `seqmdp.py` | MDP de micro-passos: tabela de ações, faixas de tropas, máscaras, micro-estado, features |
| `qnet.py` | rede Q (tronco GCN do PPO, cabeças de ordem sensíveis à contagem, dueling opcional) e montagem de lotes |
| `replay.py` | replay com zeragem de linha |
| `lockstep.py` | slots de jogo com fluxos aleatórios isolados; oponentes (`seq_random`, `heuristic`, misto, `masked_random`) |
| `agents.py` | `SeqRandomAgent`, `HeuristicAgent`, `QAgent` |
| `train_q.py` | treino DQN/DDQN (os dois alvos em todo batch). n passos, dueling e exploração guiada são opções; a configuração principal (V1, §17.7 da especificação) usa n = 1, cabeça simples e exploração uniforme |
| `evaluate.py`, `eval_runs.py`, `eval_ppo.py` | avaliação gulosa e verdade de referência |
| `heldout.py` | S_ref e Monte Carlo |
| `train_ppo.py`, `pad_checkpoint.py` | braço PPO |
| `tournament.py`, `make_specs.py` | torneio sem editar `experiments/round_robin.py`; contadores de ordens por assento (T5), que não mudam nenhum jogo |
| `analysis/` | figuras, tabelas, testes pareados (`plots.py`, `tables.py`, `tournament.py`); figuras dos mapas (`map_figures.py`) |
| `tests/` | testes |

Nenhum arquivo de pesquisa foi alterado. As saídas grandes ficam em `assignment/runs/`, ignorada pelo git; os resultados versionados ficam em `assignment/results/` (inclusive `results/validation/`, as saídas pequenas do estudo de configuração, copiadas de `runs/revalid/`).

## Relatório (rascunho)

`report/` tem o rascunho do artigo de resultados, em inglês, no template arXiv do PRIME AI:
- `main.tex` e `references.bib`, com o estilo `PRIMEarxiv.sty` do template;
- `media/`, com as figuras P1 a P8 em PDF no tamanho impresso. São os mesmos dados de `results/figures/`, gerados com `--paper` (comando na tabela de passos acima); refazer se as figuras mudarem;
- `main.pdf`, a versão compilada.

Não há LaTeX instalado na máquina. Um tectonic portátil compila o artigo de dentro de `report/`: `tectonic -X compile main.tex`. Ele baixa os pacotes na primeira execução.
