# DQN e Double DQN no Parallel Risk

Trabalho da disciplina sobre Double DQN: DQN, Double DQN e PPO no ambiente Parallel Risk, um jogo de estratégia
em grafo com turnos simultâneos.

- **Artigo:** [assignment/report/main.pdf](assignment/report/main.pdf), com o fonte LaTeX em [assignment/report/](assignment/report/).
- **Resultados:** [assignment/RESULTS.md](assignment/RESULTS.md).
- **Especificação e decisões:** [assignment/SPEC.md](assignment/SPEC.md).
- **Como rodar cada etapa:** [assignment/README.md](assignment/README.md).

## Conteúdo

| Pasta | O que tem |
|---|---|
| `assignment/` | todo o código do trabalho, os testes, os resultados versionados (`results/`, inclusive os modelos treinados em `results/models/`) e o artigo (`report/`) |
| `parallel_risk/` | o ambiente (`env/`, inclusive o código que desenha os mapas, `map_viz.py`), a rede GCN (`models/`) e os agentes e utilitários que o trabalho importa |
| `experiments/` | os quatro scripts da pesquisa que o trabalho usa: o torneio (`round_robin.py`, `aggregate_seeds.py`) e o treino de PPO (`k_sweep_ppo.py`, `multi_map_training.py`) |

## Primeiros passos

Precisa de Git e de Python 3.12. Uma GPU NVIDIA acelera o treino, mas não é obrigatória: tudo roda na CPU, só que
mais devagar.

### 1. Clonar

```bash
git clone https://github.com/RiccoSoares/double-dqn.git
cd double-dqn
```

### 2. Criar um ambiente virtual

No Windows (PowerShell):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Se o PowerShell recusar o `Activate.ps1` por causa da política de execução, rode uma vez
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` e tente de novo.

No Linux ou macOS:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 3. Instalar as dependências

```bash
pip install -r requirements.txt
```

As versões estão fixadas nas usadas em todo o trabalho. Sobre o torch:

- **Windows com GPU NVIDIA:** o `pip install` acima instala o torch só para CPU. Para usar a GPU, instale antes a
  versão com CUDA e depois rode o `pip install -r requirements.txt`:
  `pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128`
- **Linux:** o torch do PyPI já vem com CUDA.
- **macOS:** só CPU.

### 4. Configurar o terminal

Os comandos rodam a partir da raiz do repositório e precisam destas variáveis. Elas valem só para o terminal
aberto, então repita a cada sessão:

```powershell
$env:PYTHONPATH = '.'; $env:PYTHONUTF8 = '1'      # Windows (PowerShell)
```

```bash
export PYTHONPATH=. PYTHONUTF8=1                 # Linux ou macOS
```

### 5. Conferir a instalação

```bash
python -m assignment.tests.run
```

Leva cerca de 30 s e deve terminar em `58 passed, 0 failed`.

### 6. Experimentar com os modelos treinados

Os modelos finais estão em `assignment/results/models/`, então dá para jogar com eles sem treinar nada. Os
comandos abaixo levam segundos. As saídas vão para `assignment/runs/`, que o git ignora.

```bash
# avalia o Double DQN da seed 1 contra o oponente aleatório nos 8 mapas de treino
python -m assignment.evaluate --ckpt assignment/results/models/q/ddqn_s1.pt --games 4

# um torneio pequeno: Double DQN, PPO e a heurística, em dois mapas
python -m assignment.tournament --spec assignment/results/tournament/spec.json --only ddqn_s1,ppo_s1,heuristic --maps a_tri_3,ring_6 --games-per-map 2 --workers 2 --no-plots --output-dir assignment/runs/teste_torneio

# um treino curto de Double DQN (4 000 transições)
python -m assignment.train_q --algo ddqn --seed 1 --transitions 4000 --warmup 1000 --replay 5000 --ckpt-every 2000 --log-every 1000 --out-dir assignment/runs/teste_ddqn
```

Os nomes de agente aceitos no torneio são os de `assignment/results/tournament/spec.json`: `ddqn_s1` a `ddqn_s6`,
`dqn_s1` a `dqn_s6`, `ppo_s1` a `ppo_s3`, `ppo_eq_s1` a `ppo_eq_s3`, `seq_random`, `heuristic` e `masked_random`.

### 7. Reproduzir o trabalho inteiro

A sequência completa (treinos, avaliações, torneios, figuras e tabelas) está em
[assignment/README.md](assignment/README.md), um comando por etapa. Leva horas e foi rodada numa máquina com GPU
NVIDIA. Os processos de treino rodam em paralelo, por exemplo 6 ao mesmo tempo no `run_main.ps1`, e cada um usa
cerca de 2,5 GB de RAM.

Os scripts `.ps1` foram escritos para o PowerShell do Windows. Em Linux ou macOS, rode os comandos
`python -m assignment.<módulo>` que eles chamam.

## Artigo

O PDF compilado é [assignment/report/main.pdf](assignment/report/main.pdf). Para compilar o fonte, há três opções:

- **Overleaf:** envie a pasta `assignment/report/` inteira (`main.tex`, `references.bib`, `PRIMEarxiv.sty` e
  `media/`) e compile `main.tex`.
- **[Tectonic](https://tectonic-typesetting.github.io):** um executável só, que baixa os pacotes na primeira
  execução. Dentro de `assignment/report/`, rode `tectonic -X compile main.tex`.
- **TeX Live ou MiKTeX:** dentro de `assignment/report/`, rode `pdflatex main`, `bibtex main` e depois
  `pdflatex main` mais duas vezes.

As figuras em `media/` são geradas pelos scripts de análise. Com os arquivos deste repositório dá para refazer as
figuras P1 a P4 e P7 e as tabelas T1 e T2, a partir das saídas resumidas em `assignment/results/runs_light/`:

```powershell
$runs = (Get-ChildItem assignment/results/runs_light -Directory).FullName      # Linux ou macOS: assignment/results/runs_light/*
python -m assignment.analysis.plots --runs $runs --ppo-eval assignment/results/ppo_eval.json --out assignment/runs/figuras --paper
python -m assignment.analysis.tables --runs $runs --ppo-eval assignment/results/ppo_eval.json --out assignment/runs/tabelas
```

Três figuras dependem de arquivos que ficaram fora do repositório por tamanho. Sem eles, P5 e P6 saem vazias, e P8
não sai:

- **P5 e P6:** precisam dos registros por decisão (`.dec.npy`, cerca de 6 MB por execução).
- **P8:** precisa do `results.json` completo de cada torneio (11 a 36 MB cada).

Por isso o comando acima grava em `assignment/runs/`, e não em `assignment/report/media/`, que tem as versões
completas.

As figuras dos mapas (M1, M2a e M2b) não dependem de nenhuma execução e saem inteiras deste repositório:
`python -m assignment.analysis.map_figures --out assignment/report/media --paper`.

## Origem

Este repositório é uma cópia de parte do repositório de pesquisa `parallel-risk-gym`, feita do commit `c686bc7` da
branch `assignment/ddqn`, onde todo o trabalho foi feito e rodado. Ficaram só os arquivos de que o trabalho precisa.
O resto da pesquisa não está aqui. Por isso:

- **Proveniência.** Os arquivos de resultado registram commits e caminhos absolutos daquele repositório e da máquina
  onde rodaram, não deste.
- **Saídas grandes.** As saídas completas das execuções (`assignment/runs/`, cerca de 3,9 GB, com todos os
  checkpoints) não estão no git. Os resultados pequenos e os modelos finais estão em `assignment/results/`.

### Diferença em relação ao original

Os arquivos foram copiados sem mudança, com estas exceções:

- **Arquivos novos:** este README, `requirements.txt`, `.gitignore` e `.gitattributes`.
- **Trazido depois, do mesmo commit:** `parallel_risk/env/map_viz.py`, sem mudança, para as figuras dos mapas do
  artigo.
- **`assignment/README.md`:** a frase que dizia de onde rodar os comandos.
- **Hash do código nas specs do torneio.** O torneio confere um SHA-256 de cinco arquivos do código
  (`assignment/tournament.py`, `code_sha256`) contra o valor gravado em `assignment/results/tournament/spec.json` e
  `spec_eps05.json`. Esse hash depende das quebras de linha. O valor gravado, `c7328e5b…`, foi calculado numa cópia
  no Windows em que `seqmdp.py` estava com CRLF e os outros quatro com LF, combinação que um clone novo não
  reproduz. Aqui o `.gitattributes` mantém os `.py` em LF em qualquer sistema. As duas specs passaram a ter o hash
  dos mesmos arquivos em LF, `5a224012…`. O conteúdo do código é o mesmo.
