# Self-play exploratório (fine-tune contra um pool de snapshots)

Experimento curto, feito para responder ao ponto do professor sobre self-play. Ele **não** substitui as runs principais. Cada checkpoint final de 2 M (`assignment/results/models/q/<algo>_s<seed>.pt`) continua treinando por 0,5 M transições contra um pool de cópias congeladas de si mesmo. É o estilo do fictitious self-play:

- o pool começa com a própria rede de 2 M;
- a cada 100 mil transições entra uma cópia congelada da rede online (no fim, 5 snapshots);
- em cada episódio, cada slot sorteia um snapshot do pool (uniforme) e joga contra ele, com ε = 0,05;
- ao final, o pool fica fixo. Ele é uma política estocástica fixa, então o MDP volta a ser estacionário na hora de medir.

O aprendiz segue o mesmo código das runs principais (mesmo alvo, replay, hiperparâmetros e seeds dos slots). As diferenças são:

- os pesos iniciais, carregados com `--init-ckpt` (a rede alvo começa como cópia da online);
- o ε fixo em 0,05 (`--eps-start 0.05 --eps-end 0.05`);
- o oponente (`--opponent pool --pool-every 100000 --pool-eps 0.05`).

O replay começa vazio, e os 20 mil primeiros passos são de aquecimento, sem update.

## Instalação

Na raiz do repositório, com Python 3.12:

```bash
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

Confira a GPU com `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"`. Se der `False` (driver antigo), reinstale o torch com `--index-url https://download.pytorch.org/whl/cu126` ou atualize o driver. Sem GPU, o treino roda na CPU, mas fica bem mais lento.

O `ray[rllib]` é necessário mesmo sem PPO, porque o `qnet` importa `parallel_risk.training`, que importa o `ray`.

Antes de treinar, rode os testes. O comando deve terminar com `63 passed, 0 failed` (leva 1 a 2 min):

```powershell
$env:PYTHONPATH='.'; $env:PYTHONUTF8='1'; python -m assignment.tests.run
```

No Linux: `PYTHONPATH=. python -m assignment.tests.run`.

## Rodar

No Linux (máquina da 3060: Ubuntu, i9, 16 GB de RAM), o argumento é quantos processos rodam ao mesmo tempo. Com 16 GB, use **4**:

```bash
bash assignment/run_selfplay.sh 4 2>&1 | tee assignment/runs/selfplay_launcher.log
```

O script tem duas fases. A fase 1 fica completa (treinada, avaliada e resumida) antes de a fase 2 começar.

1. **Self-play.** Seeds 1 a 3 × DQN/DDQN (6 runs) em `assignment/runs/selfplay/`. Depois vem a avaliação dos 6 checkpoints finais, também contra o próprio pool, e o resumo em `assignment/runs/selfplay/summary.txt`.
2. **Controle.** O mesmo fine-tune, com o mesmo ε, seeds e orçamento, mas contra o `seq_random`, o oponente das runs principais. Vai para `assignment/runs/selfplay_ctrl/`, com o resumo em `summary.txt`. Ele separa o efeito do self-play do efeito de treinar mais 0,5 M. Se faltar tempo, interrompa com Ctrl+C depois de `phase 1 done` e declare no artigo a falta do controle. Para pular o controle: `CONTROL=0 bash assignment/run_selfplay.sh 4`.

Uma run com `results.json` é pulada. Assim, se algo cair, basta rodar o mesmo comando de novo. Uma run interrompida no meio recomeça do zero. Confira a memória com `free -h` e `nvidia-smi` nos primeiros minutos. Só suba para 6 se sobrarem mais de 5 GB de RAM.

No Windows, `powershell -File assignment/run_selfplay.ps1 -Wave 3` roda só a fase 1. Esse script não foi testado: não havia PowerShell na máquina de desenvolvimento.

Acompanhe pelo `assignment/runs/selfplay/<algo>_s<seed>/stdout.txt`. Cada linha mostra as transições, a vitória contra o pool, o Q médio e as transições/s. Erros vão para o `stderr.txt`. Com as transições/s de uma linha depois do aquecimento, o tempo de uma run é cerca de 500 000 / (tr/s).

Para avaliar ou resumir à mão (os checkpoints já avaliados são pulados):

```bash
R="assignment/runs/selfplay/dqn_s1 assignment/runs/selfplay/ddqn_s1 assignment/runs/selfplay/dqn_s2 assignment/runs/selfplay/ddqn_s2 assignment/runs/selfplay/dqn_s3 assignment/runs/selfplay/ddqn_s3"
PYTHONPATH=. python -m assignment.eval_runs --runs $R --only-final --vs-pool --workers 6
PYTHONPATH=. python -m assignment.analysis.selfplay_summary --runs $R --out assignment/runs/selfplay/summary.json
```

No controle é igual, trocando `selfplay` por `selfplay_ctrl` e tirando o `--vs-pool`.

`eval/final.json` traz, para o checkpoint final:

- jogos gulosos contra `seq_random` (100 por mapa), `masked_random` (25) e `heuristic` (50), cada um com vitória, empate, derrota, `V_hat`, `V` e `Delta`;
- jogos contra o **próprio pool** (`opponents.pool`, 100 por mapa);
- o `max Q` em S_ref (`sref_max_q`) e o V_MC de 64 rollouts contra `seq_random` (`sref_v_mc`) e contra o pool (`sref_v_mc_pool`).

**Qual Δ usar.** O Q de uma run de self-play estima valores contra o pool, não contra o `seq_random`. A sobrestimação dessas runs é então:

- `opponents.pool.Delta` nos estados visitados;
- `mean(sref_max_q) - mean(sref_v_mc_pool)` em S_ref.

O Δ contra o `seq_random` fica só como referência: ali, Q e retorno se referem a oponentes diferentes.

## Tempo estimado (não medido em GPU)

- **Treino:** as runs principais fizeram cerca de 390 transições/s por processo, com 6 processos, num Ryzen 7 9800X3D. Contra o pool, a coleta de jogos custa mais, porque o oponente também consulta uma rede. Numa CPU de notebook (i5-7200U), a coleta caiu de cerca de 2 000 para 1 000 transições/s com 40 slots, já com os forwards do oponente em lote. Na máquina da 3060, espere de 250 a 400 transições/s por processo. Com 4 em paralelo, as 6 runs de uma fase levam de 40 a 65 min (uma onda de 4, depois 2).
- **Avaliação:** de 15 a 25 min por fase, com 6 workers. O maior custo são os rollouts de Monte Carlo em S_ref. Os checkpoints do DQN demoram mais, porque as partidas são mais longas.
- **Total:** a fase 1 leva de 1 h a 1h30; a fase 2 também, um pouco menos porque o `seq_random` é barato. Começando às 18h30, a fase 1 fica pronta entre 19h30 e 20h e a fase 2 entre 20h30 e 21h30.

## O que mandar de volta

Por run (`assignment/runs/selfplay/<algo>_s<seed>/` e `assignment/runs/selfplay_ctrl/<algo>_s<seed>/`), tudo pequeno:

- `eval/final.json`;
- `results.json`, `config.json`, `log.jsonl`, `stdout.txt`;
- `pool/pool.json`;
- `checkpoints/final.pt` (1,4 MB), para o torneio, se der tempo.

Mande também o `summary.json` e o `summary.txt` de cada fase. Para comparar com o antes, o script já lê os `assignment/results/runs_light/<algo>_s<seed>/eval/final.json` das runs de 2 M, que estão versionados.
