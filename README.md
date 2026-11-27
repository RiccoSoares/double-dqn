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
| `parallel_risk/` | o ambiente (`env/`), a rede GCN (`models/`) e os agentes e utilitários que o trabalho importa |
| `experiments/` | os quatro scripts da pesquisa que o trabalho usa: o torneio (`round_robin.py`, `aggregate_seeds.py`) e o treino de PPO (`k_sweep_ppo.py`, `multi_map_training.py`) |

## Instalação

Python 3.12. As versões usadas estão fixadas em `requirements.txt` (veja no arquivo a nota sobre o torch com CUDA):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Os comandos rodam a partir da raiz do repositório, com `PYTHONPATH` apontando para ela:

```powershell
$env:PYTHONPATH = '.'; $env:PYTHONUTF8 = '1'
python -m assignment.tests.run        # 58 testes
```

Os scripts `.ps1` foram escritos para o PowerShell do Windows. Em Linux ou macOS, rode os mesmos comandos
`python -m assignment.<módulo>` que eles chamam (`export PYTHONPATH=.`).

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
- **`assignment/README.md`:** a frase que dizia de onde rodar os comandos.
- **Hash do código nas specs do torneio.** O torneio confere um SHA-256 de cinco arquivos do código
  (`assignment/tournament.py`, `code_sha256`) contra o valor gravado em `assignment/results/tournament/spec.json` e
  `spec_eps05.json`. Esse hash depende das quebras de linha. O valor gravado, `c7328e5b…`, foi calculado numa cópia
  no Windows em que `seqmdp.py` estava com CRLF e os outros quatro com LF, combinação que um clone novo não
  reproduz. Aqui o `.gitattributes` mantém os `.py` em LF em qualquer sistema. As duas specs passaram a ter o hash
  dos mesmos arquivos em LF, `5a224012…`. O conteúdo do código é o mesmo.
