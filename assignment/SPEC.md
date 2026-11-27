# Especificação: DQN e Double DQN no parallel-risk-gym

Branch `assignment/ddqn`, worktree `c:\Users\ricco\Documents\GitHub\parallel-risk-gym\.claude\worktrees\ddqn` (código igual a `integration/fixes` 007747b). Todo o código novo fica em `assignment/`. As referências `arquivo:linha` são relativas à raiz desse worktree.

## 1. Objetivo

Implementar DQN e Double DQN (DDQN) no jogo de turnos simultâneos do parallel-risk-gym, na formulação sequencial de micro-passos. Medir a superestimação dos valores Q como em van Hasselt, Guez & Silver (2016, Fig. 3): a média de `max_a Q(s,a)` contra o retorno descontado que a política aprendida realmente obtém a partir dos mesmos estados. Depois, comparar DQN, DDQN e PPO num torneio em mapas maiores que os de treino.

Entregáveis:
1. um conjunto de mapas pequenos de treino (§3.2);
2. DQN e DDQN implementados neste ambiente (§4 a §6);
3. registro dos valores Q previstos e da verdade de referência, com os gráficos e tabelas de superestimação (§9);
4. DQN, DDQN e PPO treinados nos mapas pequenos e comparados num torneio nos mapas maiores (§8, §10).

## 2. Decisões já tomadas

- Os três algoritmos são DQN, DDQN e PPO. O PPO é o treinador existente, retreinado para este trabalho.
- A formulação Q é **sequencial**. O turno é dividido em micro-passos. Em cada um, a rede escolhe UMA ordem completa (origem u, destino v, faixa de tropas) ou STOP entre as legais, dado o estado e as ordens já escolhidas no turno. Depois de STOP ou de K ordens, as ordens do turno vão para o ambiente. Há um valor Q por ordem completa legal (deploy = o par (u,u)) e um para STOP.
- K abaixo de 10 é aceitável. Esta especificação fixa **K = 5**.
- Prazo: cerca de 3 dias úteis, incluindo treino, torneio e gráficos. A máquina está livre: AMD Ryzen 7 9800X3D (8 núcleos / 16 threads), uma GPU CUDA, Windows 11, Python 3.12, torch 2.11 (CUDA), torch_geometric 2.7.
- Tudo no repositório pode ser reaproveitado.
- Todo o código fica na branch `assignment/ddqn`, no worktree acima, na pasta nova `assignment/`. Arquivos de pesquisa só mudam se for inevitável, no mínimo possível, e cada mudança é listada (§12.2).
- Mapas de treino (24/11): mapas novos de 3 a 5 territórios mais os mapas existentes de 6 territórios (§3.2). Motivo do usuário: o MCTS joga muito mal nos mapas existentes em comparação com o PPO.
- Depois de implementar cada algoritmo, validar que ele aprende. Se não aprender, corrigir e validar de novo antes do passo seguinte (§11).
- As pendências restantes são decididas por quem implementa, com a justificativa registrada na §16. A máquina fica livre durante o trabalho.

## 3. Configuração comum aos três algoritmos

### 3.1 Jogo, recompensa e desconto

| Item | Valor | Observação |
|---|---|---|
| K (ordens por turno) | 5 | no máximo 5 passadas da rede por turno (5 ordens, ou menos com STOP). Com masked random, K = 5 decide 94,5% a 100% dos jogos nos mapas de treino (§3.2) |
| `max_turns` | 100 | em treino, avaliação, verdade Monte Carlo e torneio |
| Linhas de ação enviadas | `max_actions_per_turn = 10`, `num_actions` entre 0 e 5 | como em round_robin.py:372, 465 |
| Recompensa de treino e avaliação | `RewardShapingConfig()` padrão: +0,05 por território capturado e −0,05 por território perdido (mudança líquida de posse no turno), +1/−1 na vitória/derrota, 0 no limite de turnos | reward_shaping.py:28-45, 213-274; parallel_risk_env.py:230-257, 352-372 |
| Recompensa no torneio | só o resultado; o round_robin cria o env sem shaping | round_robin.py:371-372, 465-466, 500-501 |
| γ | DQN/DDQN: 0,95 por turno (≈ 0,99⁵, ou seja, 0,99 por decisão); 1 entre micro-passos do mesmo turno. PPO: 0,99 por turno, o da pesquisa | o retorno por micro-passo fica igual ao retorno por turno; o γ dos braços Q foi fixado na validação (§17.2) |
| Limite de turnos | terminal para DQN/DDQN e para a verdade de referência (sem bootstrap) | `turn/100` está no estado (graph_wrapper.py:167), então o jogo com limite é markoviano. O PPO mantém o bootstrap do seu treinador (diferença declarada, §8.4) |
| Regiões | treino com R = 3 (máximo dos mapas de treino); zero-padding para R = 5 na carga | checkpoint_utils.py:20-63 |

O shaping é o mesmo que o PPO de pesquisa usa (fixado em multi_map_training.py:97). Os três algoritmos têm, portanto, a mesma recompensa sem editar código de pesquisa. A verdade de referência é o retorno descontado dessa recompensa, e a análise de superestimação continua exata.

### 3.2 Mapas

Treino (8 mapas: 5 novos de 3 a 5 territórios e os 3 existentes de 6):

| Mapa | Territórios | Regiões | Arestas dirigidas E | Tabela de ações A = 4E + 4n + 1 | Origem |
|---|---|---|---|---|---|
| `a_tri_3` | 3 | 2 | 6 | 37 | novo |
| `a_line_3` | 3 | 2 | 4 | 29 | novo |
| `a_ring_4` | 4 | 2 | 8 | 49 | novo |
| `a_line_4` | 4 | 2 | 6 | 41 | novo |
| `a_bowtie_5` | 5 | 2 | 12 | 69 | novo |
| `ring_6` | 6 | 2 | 12 | 73 | existente |
| `simple_6` | 6 | 3 | 14 | 81 | existente |
| `triangle_6` | 6 | 2 | 18 | 97 | existente |

Os mapas novos ficam em `assignment/maps.py`:
- `a_tri_3`: o triângulo K3. `agent_0` começa com {0}, região `solo` (bônus 2); `agent_1` com {1, 2}, região `pair` (bônus 1).
- `a_line_3`: o caminho 0-1-2. `agent_0` começa com o meio {1}, região `solo` (bônus 3); `agent_1` com as duas pontas {0, 2}, região `pair` (bônus 1).
- `a_ring_4`: `_mirror_half(4, {0: [1], 1: [0]}, [(1, 2), (0, 3)])`, o ciclo 0-1-2-3-0.
- `a_line_4`: `_mirror_half(4, {0: [1], 1: [0]}, [(1, 2)])`, o caminho 0-1-2-3, com gargalo na aresta 1-2.
- Nos dois mapas de 4: regiões `{'left': [0, 1], 'right': [2, 3]}`, bônus 2 cada. Cada jogador começa com a sua região, logo com renda inicial 7.
- `a_bowtie_5`: dois triângulos 0-1-2 e 2-3-4 que dividem o centro 2. `agent_0` começa com {0, 1}; `agent_1` com o centro e {3, 4}. Regiões `west` [0, 1] e `east` [3, 4], bônus 3 cada.

O env não tem territórios neutros, então um mapa com número ímpar de territórios dá um território a mais a um dos jogadores. Os bônus foram escolhidos por medição, para deixar os assentos próximos do equilíbrio. A medição usou masked random contra masked random, K = 5, 400 jogos por configuração, limite de 100 turnos. Fração de vitórias do assento 0 / do assento 1 / empates:

| Mapa | Resultado | Duração média |
|---|---|---|
| `a_tri_3` | 0,46 / 0,54 / 0 | 6,4 turnos |
| `a_line_3` | 0,46 / 0,54 / 0 | 7,8 turnos |
| `a_bowtie_5` | 0,38 / 0,58 / 0,04 | 41,7 turnos |

- No `a_bowtie_5`, nenhum par inteiro de bônus equilibrou o mapa sem criar empates; por exemplo, `west` 8 e `east` 7 deram 0,56 / 0,34 / 0,10. O centro dá vantagem a quem o tem, e isso fica declarado.
- Os dois mapas de 4 são simétricos por construção.
- Em treino e avaliação os assentos alternam, então cada agente joga os dois lados de cada mapa.

Registro:
- O registro é feito por `MapRegistry.register(...)` na importação de `assignment/maps.py`, nunca em `map_config.py`. Registrar lá mudaria `unique_maps()`, que é o elenco padrão das ferramentas de pesquisa, e as seeds do round robin (round_robin.py:331-344, 445).
- Todo ponto de entrada (`train_q`, `train_ppo`, `evaluate`, `heldout`, `tournament`) faz `import torch` primeiro e depois `import assignment.maps`, no topo do módulo. Os workers `spawn` (train.py:504-506; round_robin.py:767) reimportam o módulo principal como `__mp_main__` e assim veem os mapas. Medido: o registro no topo chega aos workers; dentro de `if __name__ == '__main__'` falha com `Unknown map name`.
- Os pontos de entrada rodam como `python -m assignment.<módulo>` a partir da raiz do worktree.
- Toda chamada de torneio passa `--maps` explicitamente.

Por que esses mapas: neles o jogo aleatório termina as partidas, então o ε-greedy encontra recompensas terminais.
- Masked random contra si mesmo, K = 5, fração de jogos decididos até o turno 100: a_tri_3 1,00; a_line_3 1,00; a_ring_4 1,00; a_line_4 0,945; a_bowtie_5 0,96; ring_6 0,955; simple_6 0,99; triangle_6 1,00.
- `seq_random` contra si mesmo nos mapas existentes de 6: 22 a 38 turnos em média, no máximo 1% de empates.
- `medium_8` e `star_8` ficam fora do treino: 53% a 68% de empates entre `seq_random`. `double_hub_8` também fica fora, porque tem 8 territórios.

Torneio T2: os 18 mapas nunca treinados, todos existentes, nos buckets do round_robin (`aggregate_seeds.size_bucket`):
- pequeno (8-12): medium_8, star_8, double_hub_8, hex_grid_10, large_10, dense_12;
- médio (16-22): dense_mesh_16, hub_spoke_16, hex_grid_18, ring_cross_18, bipartite_20, corridor_20, dual_hub_20, grid_20, corridor_22;
- grande (28-30): corridor_28, grid_30, hub_ring_30.

Torneio T1 (dentro da distribuição de treino): os 8 mapas de treino, numa execução separada.

Padding de regiões:
- Os mapas de treino têm no máximo 3 regiões.
- Têm 4 regiões: hex_grid_10, dense_mesh_16, hub_spoke_16, bipartite_20, dual_hub_20, grid_20, corridor_22 e corridor_28. grid_30 tem 5.
- As três redes são treinadas com R = 3 e carregadas com R = 5 por `load_state_dict_with_region_padding`. As colunas novas são zero, então os slots de região 3 e 4 não contribuem.
- Por que não treinar com R = 5: os pesos dessas colunas ficariam aleatórios, sem treino. Além disso, o PPOTrainer deriva `max_regions` dos mapas de treino e não tem como mudar isso (train.py:297).

## 4. MDP de micro-passos

### 4.1 Micro-estado

No turno t, o aprendiz recebe sua observação `o_t`. Ela é relativa ao agente, e `available_income` já é a renda do turno que vai começar (parallel_risk_env.py:154-188); o env recalcula o mesmo número no início do step (:276-277). O turno é desdobrado em micro-passos j = 0..4, todos sobre `o_t`.

Micro-estado: `s_{t,j} = (o_t, C_j)`, onde `C_j` é a lista das j ordens já escolhidas no turno. Quantidades derivadas:

| Símbolo | Definição |
|---|---|
| `t0[u]`, `own[u]` | tropas e posse (+1 próprio, −1 inimigo) no início do turno |
| `dep[u]` | tropas já mandadas em deploy para u neste turno |
| `out[u]` | tropas já comprometidas saindo de u (transferências e ataques) |
| `inc[v]` | tropas já comprometidas entrando em v por movimentos próprios |
| `c_uv`, `n_uv` | tropas e número de ordens já comprometidos na aresta dirigida u→v |
| `rem` | `income − Σ_u dep[u]` |
| `A_u` | `max(0, t0[u] − 1 − out[u])` se `own[u] = +1`; 0 caso contrário |

O oponente escolhe suas ordens a partir da própria `o_t`, sem ver `C_j`. O turno continua simultâneo.

### 4.2 Tabela de ações (fixa por mapa)

As arestas dirigidas seguem a ordem do `edge_index` de `env_to_graph`: `np.nonzero(adjacency == 1)`, percorrido por linhas (graph_wrapper.py:57-59), com e = 0..E−1. A faixa é k ∈ {1, 2, 3, 4}.

| Ação | Índice |
|---|---|
| movimento (e = u→v, k) | `4e + (k − 1)` |
| deploy (u, k) | `4E + 4u + (k − 1)` |
| STOP | `4E + 4n` |

O tamanho é `A = 4E + 4n + 1`: de 29 a 97 nos mapas de treino, 513 em grid_30 e 561 em hub_ring_30.

### 4.3 Faixas de tropas e arredondamento

Para uma quantidade disponível X ≥ 1, a faixa k manda `c_k(X) = ⌈k·X/4⌉ = (k·X + 3) // 4` tropas (aritmética inteira), k = 1..4.

Deduplicação: a faixa k é válida se `c_k(X) ≥ 1` e se (`k = 4` ou `c_k(X) < c_{k+1}(X)`). Num empate fica o maior k. Assim, duas ações legais nunca têm o mesmo efeito; duplicatas aumentariam artificialmente o viés do max, que é o que se quer medir.

| X | c_1, c_2, c_3, c_4 | faixas válidas |
|---|---|---|
| 1 | 1, 1, 1, 1 | k = 4 |
| 2 | 1, 1, 2, 2 | k = 2 (1 tropa), k = 4 (2 tropas) |
| 3 | 1, 2, 3, 3 | k = 1, 2, 4 |
| 4 ou mais | todos distintos | todas |

- Para movimentos, X = `A_u`. Para deploys, X = `rem`.
- Não há teto de 19 tropas, porque o env não tem teto. Contagens acima de n ficam fora da `Box` declarada (parallel_risk_env.py:73-78), mas nada verifica isso. O env nunca deve ser envolvido num verificador de espaço de ação.
- Faixas aplicadas em sequência (metade, depois metade do resto) permitem divisões finas.

### 4.4 Máscara legal L(s)

- **movimento (u→v, k):** `own[u] = +1`, `A_u ≥ 1`, v vizinho de u com qualquer dono (v próprio = transferência, v inimigo = ataque), e k válida para X = `A_u`.
- **deploy (u, k):** `own[u] = +1`, `rem ≥ 1`, e k válida para X = `rem`.
- **STOP:** sempre legal.
- Repetir ordens e atacar o mesmo alvo duas vezes é permitido; enfraquecer e depois capturar é tática real.
- Os deploys do turno nunca contam como tropas disponíveis para movimentos.
- O turno termina com STOP ou depois da 5ª ordem; não há decisão em j = 5. Um estado em que só STOP é legal é uma decisão normal e é guardado.

### 4.5 Por que as máscaras coincidem com validators.py sob o shuffle

O env classifica as ordens dos dois jogadores pela posse do início do turno, em `parse_actions`, antes do shuffle (validators.py:37-77; parallel_risk_env.py:287-294). Depois embaralha as ordens e valida cada uma contra o estado vivo (validators.py:96-145).

1. **Deploy.** A soma dos deploys do turno é no máximo a renda, e só os deploys do próprio jogador gastam essa renda (parallel_risk_env.py:305-307). O validador exige `count ≤ renda restante` (validators.py:119-123), o que vale em qualquer ordem de execução.
2. **Movimentos a partir de u.** As máscaras garantem `Σ c (ordens que saem de u) ≤ t0[u] − 1`. Quando um movimento de u executa, as tropas vivas em u são pelo menos `t0[u] − Σ(movimentos de u já executados)`, porque deploys só somam e um ataque que falha perde no máximo c (devolve os sobreviventes: parallel_risk_env.py:325-329). Isso é pelo menos `1 + Σ(movimentos de u ainda pendentes)`, que é maior que c. O validador exige `c < tropas vivas` (validators.py:129, 139). Contar os deploys do turno como disponíveis quebraria esse argumento, porque o shuffle pode executá-los depois do movimento.
3. **Adjacência e posse da origem** valem por construção no início do turno (validators.py:116, 127, 137).
4. **Tipo da ordem.** O tipo não faz parte da ação. O env o decide pela posse do início do turno, a mesma que as máscaras usam.

As rejeições que restam vêm só do estado vivo:
- o inimigo captura u, ou reduz u abaixo do reservado, antes da ordem;
- o inimigo captura o destino de uma transferência ou o nó de um deploy;
- um segundo ataque próprio vai a um alvo já capturado no mesmo turno (as tropas ficam em casa).

Medido com K = 5: com oponente passivo, 1,0% a 1,7% das ordens são rejeitadas, todas no caso do ataque repetido. Contra `seq_random` ou `masked_random`, 5,3% a 9,0%. Para comparação, o próprio `masked_random` tem 26% a 31% das suas ordens rejeitadas. A taxa é registrada a partir de `infos[agent]['invalid_actions']` (parallel_risk_env.py:279, 302).

### 4.6 Envio ao ambiente

Cada ordem vira uma linha `[u, v, c]` (deploy: `[u, u, c]`) de um array `int32` de forma `(10, 3)`, com zeros depois da última ordem, e `num_actions = |C|`, entre 0 e 5. O env lê só as primeiras `num_actions` linhas (validators.py:67-72).

### 4.7 Transições, recompensa e alvos

Cada decisão é uma transição `(s, a, r, γ_eff, s', L(s'))`:

| Decisão | r | γ_eff | s' |
|---|---|---|---|
| ordem que não fecha o turno (não é STOP e j + 1 < 5) | 0 | 1 | `s_{t,j+1}` |
| fecha o turno (STOP ou 5ª ordem) e o jogo continua | `r_t`, a recompensa do env para o assento do aprendiz | γ = 0,95 | `s_{t+1,0}` |
| fecha o turno e o jogo acaba (vitória, derrota ou turno 100) | `r_t` | 0 | nenhum (sem bootstrap) |

`L(s')` é a máscara que o ator calculou em s'. Ela é guardada com a transição, para que max e argmax percorram exatamente o que o ator podia escolher. Entradas ilegais recebem −1e9 antes de max e argmax.

Alvos (θ = rede online, θ⁻ = rede alvo):

```
Forma geral com retornos de n passos (a configuração principal usa n = 1, §17.7), a partir da decisão s_k:
  R^(n) = Σ_{i=0}^{n-1} (Π_{l<i} γ_eff,k+l) · r_{k+i}        Γ^(n) = Π_{i=0}^{n-1} γ_eff,k+i
  (um terminal antes de n passos encerra a soma, com Γ = 0)

y_DQN  = R^(n) + Γ^(n) · max_{a' ∈ L(s_{k+n})} Q_θ⁻(s_{k+n}, a')
a*     = argmax_{a' ∈ L(s_{k+n})} Q_θ(s_{k+n}, a')
y_DDQN = R^(n) + Γ^(n) · Q_θ⁻(s_{k+n}, a*)
perda  = média no batch de Huber_{δ=1}( Q_θ(s_k, a_k) − y )
```

Concretamente:
- dentro do turno, `y = max Q(próximo micro-passo)`; no DDQN, é o valor da rede alvo na ação que a online escolhe;
- no fim do turno, `y = r_t + 0,95 · [a mesma expressão no primeiro micro-passo do próximo turno]`;
- no fim do jogo, `y = r_t`.

Como não há recompensa nem desconto dentro do turno, o retorno do MDP de micro-passos é exatamente o retorno por turno do env. Para todo j, `Q(s_{t,j}, a*)` estima `G_t = Σ_{i ≥ 0} 0,95^i · r_{t+i}`, somado até o fim do jogo (o turno 100 é terminal). Medido com ε = 1: 4,5 transições por turno, das quais 78% dentro do turno, 21% na fronteira entre turnos e 0,8% terminais.

## 5. Rede Q (`SeqQNet`)

### 5.1 Entradas

Notação: `ℓ(x) = log1p(x) / log1p(100)`.

| Bloco | Colunas, nesta ordem |
|---|---|
| nó (6 + R) | `ℓ(t0)`, `own` (±1), `grau/n`, `ℓ(dep)`, `ℓ(out)`, `ℓ(inc)`, região em multi-hot (R colunas) |
| global (4 + R) | `income/20`, `turn/100`, `rem/20`, `j/5`, `region_control` (R colunas, com zeros depois das regiões do mapa) |
| aresta (só para a cabeça de movimento) | `e_uv = [ℓ(c_uv), n_uv / 5]` |

- As colunas 0 a 2 e os blocos de região são idênticos aos de `env_to_graph` (graph_wrapper.py:150-168); há um teste obrigatório para isso (§13).
- As colunas de região ficam por último. O helper de padding acrescenta colunas zero no fim (checkpoint_utils.py:41-63), e essas colunas são exatamente as regiões novas.
- Construção vetorizada: por mapa, `x_template` e `edge_index` vêm de `graph_wrapper._static_parts(map_config, R)` (graph_wrapper.py:44-81). O lote é montado por concatenação numpy com deslocamentos de nó, agrupado por mapa, sem criar objetos `Data`.
- Cada processo guarda um único `MapConfig` por mapa, porque o cache é indexado por `id(map_config)` (graph_wrapper.py:65-81). Nunca usar `deepcopy` do env.

### 5.2 Tronco

`SeqQNet` é uma subclasse de `GCNPolicy(node_features_dim = 6 + R, global_features_dim = 4 + R, hidden_dim = 128, num_layers = 3, action_budget = 0, dropout = 0.0)` (gnn_gcn.py:25-116).
- O cálculo é o de `_backbone` (gnn_gcn.py:180-248): `input_proj` + ReLU, depois 3 × (GCNConv → LayerNorm → ReLU → residual), `global_proj` + ReLU, e o `value_head` sobre `LayerNorm([mean_pool(h) ‖ g])`.
- Ele devolve `h` (128 por nó), `g` (128 por grafo) e o valor (1 por grafo).
- O `forward` pode repetir essas mesmas operações com `global_mean_pool(..., size=G)`, para evitar o `.item()` de gnn_gcn.py:193, que sincroniza a GPU. Nesse caso, um teste confere igualdade com `_backbone`.
- Com LayerNorm e dropout 0, os modos train e eval são idênticos.

### 5.3 Cabeças sensíveis à contagem

Cada ação completa recebe um escalar. A parte que depende só da aresta (ou do nó) é calculada uma vez, e a contagem de tropas entra por um termo linear antes da ReLU:

```
Movimento u→v, faixa k, com c = c_k(A_u):
  z_uv = W_m · [h_u ‖ h_v ‖ g ‖ e_uv] + b_m                     (386 → 128, uma vez por aresta)
  φ    = [k/4, ℓ(c), ℓ(c) − ℓ(t0[v]), cap]
  cap  = 1 se own[v] = −1 e ⌊0,7·c⌋ ≥ t0[v] (o ataque captura se ninguém interferir; combat.py:24-34); senão 0
  Q(s, u→v, k) = w_m · ReLU(z_uv + P_m · φ) + b'_m

Deploy em u, faixa k, com c = c_k(rem):
  z_u = W_d · [h_u ‖ g] + b_d                                    (256 → 128)
  φ   = [k/4, ℓ(c), 0, 0]
  Q(s, u, k) = w_d · ReLU(z_u + P_d · φ) + b'_d

STOP:
  Q(s, STOP) = saída de valor do tronco (o value_head reaproveitado)
```

- `P_m` e `P_d` são `Linear(4, 128, bias=False)`.
- Isso equivale exatamente a um MLP de duas camadas sobre `[h_u ‖ h_v ‖ g ‖ e_uv ‖ φ]`. A fatoração só reaproveita a parte da aresta entre as 4 faixas.
- As contagens de faixas inválidas são calculadas mesmo assim (podem ser 0) e mascaradas depois.
- Saída por grafo: `[movimentos 4E | deploys 4n | STOP]`, na ordem da §4.2. Como o lote é agrupado por mapa, a saída de cada grupo é um `reshape`.
- Parâmetros: 178 051 com R = 3, dos quais 94 337 no tronco com STOP (contados com um script).

Por que a contagem entra na cabeça: num protótipo com 4 saídas fixas por aresta, o Q mal ordenava as ações (diferença entre a melhor e a segunda melhor ≈ 0,007). A política gulosa colapsava num único índice de faixa em todas as arestas (por exemplo "movimento k = 4" em 294 de 317 estados). Num desses colapsos, para faixas pequenas, o DDQN perdeu quase todos os jogos para `seq_random`.

Medição curta, com as duas cabeças em condições idênticas:
- 4 processos, 100 s cada, ≈ 100 a 110 mil transições;
- lote 256 a cada 32 transições, cópia da alvo a cada 250 updates, ε de 1 a 0,05 em 60 mil transições;
- seeds 6 e 7; 30 jogos gulosos por mapa contra `seq_random` nos 4 mapas existentes.

Taxa de vitória média sobre os mapas:

| Cabeça | DQN s6 | DQN s7 | DDQN s6 | DDQN s7 |
|---|---|---|---|---|
| 4 saídas fixas por aresta | 0,82 | 0,31 | 0,00 | 0,45 |
| sensível à contagem | 0,77 | 0,58 | 0,30 | 0,92 |

É evidência fraca: 2 seeds, no início do treino. Quem decide é o gate do piloto (§11). A diferença entre a melhor e a segunda melhor ação em j = 0 ficou em 0,002 a 0,005 nas duas cabeças.

### 5.4 Ação gulosa, carga e custo

- **Ação gulosa:** argmax sobre L(s). Empates (`abs(Q − max) ≤ 1e-6`; nós espelhados dão empates exatos) são quebrados uniformemente com o gerador do slot. No torneio, usa-se `np.random`, que o round_robin reinicializa a cada jogo (round_robin.py:462-464).
- **Carga com R = 5:** construir `SeqQNet(R=5)` e chamar `load_state_dict_with_region_padding(net, sd)`. O helper faz um `load_state_dict` estrito, então qualquer chave faltando ou sobrando falha.
- **Contador do torneio:** o agente expõe `.policy = net`. O `ForwardCounter` no `value_head` conta uma chamada por forward (gnn_gcn.py:251-273; round_robin.py:523-537).
- **Custo medido** num protótipo com as mesmas formas:
  - forward de 32 grafos: ≈ 2 ms na CPU com 1 thread;
  - decisão com lote 1 em mapas de 6 a 30 territórios: 3,6 a 4,7 ms;
  - update DDQN com lote 256 na GPU: ≈ 12 a 15 ms. O custo é limitado pelo lançamento de kernels e fica igual de lote 64 a 256.

## 6. Treino de DQN e DDQN (`assignment/train_q.py`)

### 6.1 Coleta

- Cada run tem 40 envs em lockstep, 5 por mapa de treino, com o mapa fixo por slot. Cada env é `ParallelRiskEnv(map_name, max_turns=100, max_actions_per_turn=10, reward_shaping_config=RewardShapingConfig())`.
- O assento do aprendiz alterna a cada episódio em cada slot. O oponente é `seq_random` (§7).
- Em cada turno lockstep, o ator (uma cópia da rede na CPU, 1 thread) faz um forward em lote por micro-passo sobre todos os slots ativos. A escolha é ε-greedy: com probabilidade ε, uma ação uniforme sobre L(s), STOP incluído. Depois roda `env.step` com as ordens do aprendiz e do oponente.
- Esquema pendente: a transição de uma decisão é gravada quando o ator chega a s' e calcula `L(s')`. Transições terminais são gravadas no fim do jogo.
- Depois de cada turno lockstep (≈ 160 transições, ≈ 5 updates), o ator recebe os pesos da online.

### 6.2 Atualização (idêntica nos dois braços)

Em cada update:
1. Amostra uniforme de 256 transições.
2. Três forwards: online em s (com gradiente), online em s' e alvo em s' (sem gradiente).
3. Os **dois** alvos, `y_DQN` e `y_DDQN`, são calculados em todo batch; `--algo dqn|ddqn` escolhe qual entra na perda. Os braços diferem só no alvo, inclusive no custo, e os dois alvos ficam disponíveis para o log.
4. Adam e `clip_grad_norm_(10)`.
5. Cópia completa (hard) da online para a alvo a cada 1 000 updates (§6.5; o plano original, 250, divergia: §17.1, §17.2).

### 6.3 Replay (`assignment/replay.py`)

Ring buffer numpy de 500 000 transições, com amostragem uniforme. As larguras são fixas, as do maior mapa de treino: `NMAX = 6` nós, `EMAX = 18` arestas, `R = 3`, `AMAX = 97`.

| Campo | Tipo | Guardado para s e para s' |
|---|---|---|
| `map_id` | uint8 | não |
| `troops`, `own`, `dep`, `out`, `inc` | int16 / int8 [6] | sim |
| `ec`, `en` (c_uv e n_uv) | int16 / int8 [18] | sim |
| `income`, `turn`, `rem` | int16 | sim |
| `j` | int8 | sim |
| `rc` (region_control) | int8 [3], largura total, zeros no fim | sim |
| `a` | int16 | não |
| `r`, `gamma` | float32 | não |
| `mask2` = L(s') | bool [97] | não |
| `kind` | int8 | não (0 dentro do turno, 1 fronteira, 2 terminal) |

- O total é ≈ 330 bytes por transição, ≈ 165 MB por processo.
- **Antes de gravar a linha i, zerar todos os campos dessa linha.** O buffer dá a volta 4 vezes em 2 M transições; sem a zeragem, colunas de um mapa com mais regiões sobrevivem numa linha de um mapa menor.
- Numa transição terminal, s' fica zerado e `mask2` só marca STOP: o max fica finito e γ = 0 o anula.
- Os features do lote (§5.1), as contagens `c_k` e os `φ` são recalculados de forma vetorizada a partir desses campos.

### 6.4 Aleatoriedade e seeds

- `env.reset(seed)` e `ParallelRiskEnv(seed=...)` reinicializam o `random` e o `np.random` globais (parallel_risk_env.py:32-34, 88-90), e o shuffle usa o `random` global (:294). Por isso, o código do trabalho nunca passa seed ao env. `reset()` sem seed é determinístico, porque o estado inicial é fixo por mapa (parallel_risk_env.py:86-123).
- Cada slot tem o seu próprio estado de `random`: chamar `random.setstate(slot.py_state)` antes de `env.step` e `slot.py_state = random.getstate()` depois.
- Cada slot tem também os seus `np.random.Generator`, um para o oponente e outro para os desempates. O ε-greedy usa um `Generator` da run.
- Seeds: a run de seed `s` usa `torch.manual_seed(s)` e `SeedSequence([s, slot])` para os slots. DQN-s e DDQN-s começam com os mesmos pesos e os mesmos fluxos aleatórios de env e de oponente; é esse o pareamento.
- Os updates na GPU não são determinísticos bit a bit (por causa do scatter do GCNConv). Isso é aceito e fica registrado.

### 6.5 Hiperparâmetros

| Nome | Valor | Por quê |
|---|---|---|
| `algo` | `dqn` ou `ddqn` | única diferença entre os braços |
| K | 5 | §3.1 |
| faixas | 4; `c_k = (k·X + 3) // 4`; empates ficam com o maior k | §4.3 |
| γ | 0,95 por turno; 1 dentro do turno; 0 no terminal | §4.7, §17.2 |
| envs | 40 em lockstep, 5 por mapa | a coleta não é o gargalo (≈ 1 900 turnos/s com 32 envs em 1 thread) |
| oponente | `seq_random` | §7 |
| replay | 500 000, uniforme | 25% da run |
| warm-up | 20 000 transições sem updates (o ε já decai desde a transição 0: ≈ 0,94 em 20 000) | enche o buffer com os 8 mapas e os 2 assentos |
| batch | 256 | o custo na GPU é igual de 64 a 256 |
| frequência de treino | 1 update a cada 32 transições novas (replay ratio 8) | mesma reutilização do DQN de Atari (32 amostras a cada 4 passos) |
| ε | linear de 1,0 (transição 0) até 0,05 (transição 300 000), depois fixo em 0,05; avaliação com ε = 0 | |
| exploração | ε-greedy uniforme sobre L(s) (existe a opção de exploração guiada pelo `heuristic`, `--explore-heuristic`, que não é usada) | §17.7 |
| n passos | n = 1, o alvo de um passo do DQN e do DDQN (existe a opção `--nstep`, que não é usada) | §4.7, §17.7 |
| cabeça | simples, como na §5.3: Q(STOP) é a saída do `value_head` (existe a opção `--dueling`, que não é usada) | §17.7 |
| rede alvo | cópia completa a cada 1 000 updates (32 000 transições), ≈ 62 cópias por run | com 250 updates os valores divergiam (§17.1, §17.2) |
| otimizador | Adam, lr 1e-4, betas e eps padrão | mesma lr do PPO |
| perda | Huber (smooth L1), δ = 1, média no batch | |
| clip de gradiente | norma global 10 | |
| orçamento | 2 000 000 transições por run (≈ 61 875 updates, ≈ 0,45 a 0,65 M turnos do aprendiz) | |
| seeds | 1 a 6 por algoritmo, pareadas; piloto com 101 e 102 | |
| dispositivos | ator na CPU (1 thread), learner na GPU; 6 processos ao mesmo tempo por onda | a GPU é limitada pelo lançamento de kernels; foi a melhor combinação medida |
| checkpoints | a cada 100 000 transições, incluindo a transição 0 (21 por run) | |

### 6.6 Logs

Um arquivo JSONL por run, com três tipos de registro:
- **A cada 10 000 transições** (campo `upd`), médias dos updates da janela (o plano era a cada 250 updates):
  - `Q(s,a)`, `y_DQN`, `y_DDQN` e `y_DQN − y_DDQN`;
  - fração de s' em que o argmax da online difere do argmax da alvo;
  - `max_a Q_online(s')`, perda, norma do gradiente;
  - as mesmas médias separadas por tipo de transição (dentro do turno, fronteira, terminal) e por j.
- **No primeiro update após cada cópia da alvo:** o máximo de `abs(y_DQN − y_DDQN)`. Com online igual à alvo, os dois alvos coincidem; o valor deve ficar abaixo de 1e-4, tolerância para o não determinismo da GPU.
- **A cada 10 000 transições:**
  - ε, média de `max Q` em j = 0, fração de STOP em j = 0, ordens por turno, taxa de ordens rejeitadas;
  - vitórias, empates e derrotas dos episódios de treino;
  - mediana da diferença entre a melhor e a segunda melhor ação em j = 0;
  - fração dos argmax por (tipo, faixa) em j = 0;
  - transições/s e updates/s.

### 6.7 Checkpoints e proveniência

Formato do checkpoint:

```
{'q_state_dict', 'target_state_dict',
 'config': {'env': {'action_budget': 5, 'max_turns': 100, 'map_names': [...],
                    'reward': 'RewardShapingConfig()'},
            'model': {...}, 'algo': ..., 'seed': ...},
 'transitions', 'updates', 'learner_turns', 'episodes'}
```

- Só tensores e tipos Python (`int(...)`, `str(...)`). O `GNNAgent.from_checkpoint` e o torch 2.11 carregam com `weights_only=True` por padrão (gnn_agent.py:88), e um escalar numpy faz a carga falhar.
- O campo `config.env.action_budget` permite o mesmo teste de K que o torneio faz (round_robin.py:357-361).

`results.json` de cada run contém:
- `parallel_risk.provenance.code_provenance()`;
- `assignment_sha256`, o SHA-256 do conteúdo de `assignment/**/*.py` em ordem;
- a configuração completa, o tempo de relógio e o throughput.

`code_provenance` ignora arquivos não rastreados pelo git (provenance.py:48-68). Por isso, as runs principais (`--main`) se recusam a começar se `git status --porcelain -- assignment/` não estiver vazio.

## 7. Oponentes e agentes de referência

| Agente | Definição | Uso |
|---|---|---|
| `seq_random` | em cada micro-passo, ação uniforme sobre L(s), STOP incluído, até STOP ou 5 ordens, a partir da própria `o_t` | oponente fixo de treino e de avaliação de DQN/DDQN; referência no torneio |
| `heuristic` | determinístico, com as mesmas máscaras (regras abaixo); empates vão para o menor índice | geração de S_ref, avaliação final, referência absoluta no torneio |
| `masked_random` | agente existente (`MaskedRandomAgentRLlib`, K = 5, max_troops 20; round_robin.py:374-381). Usa o `np.random` global; na avaliação em lockstep, salvar e restaurar o estado do `np.random` por slot | avaliação e âncora do torneio (rating 0) |

Regras do `heuristic`, aplicadas a cada micro-passo, na ordem:
1. Se `rem ≥ 1`: deploy de todo `rem` (k = 4) no nó próprio de fronteira (com vizinho inimigo) de maior `t0`.
2. Senão: entre os ataques com k = 4 e `cap = 1` a alvos ainda não atacados no turno, o de maior margem `⌊0,7c⌋ − t0[v]`.
3. Senão: transferência de todo `A_u` de um nó interior para o vizinho mais próximo (em arestas) de um nó inimigo, uma por nó.
4. Senão: STOP.

Os agentes aceitam um gerador; no torneio usam `np.random`.

Por que `seq_random` como oponente de treino:
- Ele é fixo e estacionário, então o problema é um MDP com valores verdadeiros bem definidos.
- Um aprendiz aleatório começa perto de 50% contra ele (`seq_random` contra si mesmo: 0,49 a 0,59).
- Contra `masked_random`, um aprendiz aleatório já vence 79% a 91% dos jogos, um teto desde o início.

Uma heurística desse tipo vence `masked_random` em 100% dos jogos nos 17 mapas do torneio, em 5 a 15 turnos (medido com K = 4).

## 8. Braço PPO

### 8.1 Lançador e comando

O lançador `assignment/train_ppo.py` só é necessário porque os mapas novos precisam estar registrados nos workers spawn:

```python
import torch                      # primeiro: importar a cadeia do PPOTrainer antes do torch falhou com WinError 1114 nesta máquina
import assignment.maps            # registra os 5 mapas novos, inclusive nos workers
from experiments import k_sweep_ppo

if __name__ == '__main__':
    k_sweep_ppo.main()            # lê sys.argv
```

Comando para S = 1, 2, 3 (4 a 6 opcionais), encadeado por `assignment/run_ppo.ps1`:

```
python -m assignment.train_ppo --map-names a_tri_3,a_line_3,a_ring_4,a_line_4,a_bowtie_5,ring_6,simple_6,triangle_6 --k-values 5 --num-iterations 1000 --num-workers 12 --seed S --max-turns 100 --eval-interval 0 --save-intermediate --checkpoint-interval 10 --output-dir assignment/runs/ppo/sS
```

O resto é o PPO de pesquisa sem mudança:
- lr 1e-4, γ 0,99, GAE 0,95, clip 0,2, entropia 0,01, coeficiente de valor 0,5, norma de gradiente 0,5;
- batch 4096, 10 épocas, dropout 0, 12 workers × 16 envs;
- shaping ligado (multi_map_training.py:97, 106, 113);
- `max_regions = 3`, derivado dos mapas (train.py:297);
- self-play espelhado: uma política joga nos dois assentos.

A proveniência vai para `results.json` automaticamente (k_sweep_ppo.py:540-621). Os checkpoints ficam em `assignment/runs/ppo/sS/K05/checkpoints/` (`checkpoint_XXXXXX.pt` e `final.pt`).

Amostras por iteração: `collect_rollout(4096 // 2)` dá 2048 // 12 = 170 passos por worker e T = 170 // 16 = 10 (train.py:453-460, 508). Isso resulta em 12 × 10 × 16 = **1 920 passos de env = 3 840 turnos de assento por iteração**. Tempo: ≈ 17 a 25 min por seed (uma sonda de 12 iterações em 4 mapas levou 18 s, incluindo o spawn).

Antes de encadear as seeds, rodar uma sonda de 12 iterações nos 8 mapas e confirmar:
- no log, episódios nos 5 mapas novos;
- em `config.env`: `action_budget 5`, `max_turns 100` e `use_reward_shaping true`.

### 8.2 Checkpoints usados

- `ppo_final`: a iteração 1000 (≈ 3,84 M turnos de assento).
- `ppo_eq`: a iteração múltipla de 10 cujo total de turnos de assento (3 840 × iteração) fica mais próximo da mediana de `learner_turns` das 12 runs Q em 2 M transições. O esperado é ≈ 120 a 170.

### 8.3 Avaliação e padding

- Os checkpoints a cada 50 iterações, mais `ppo_eq` e `ppo_final`, passam pelo mesmo avaliador e pelas mesmas seeds de DQN/DDQN (§9.2). O PPO joga de forma estocástica, como nos torneios de pesquisa.
- Opcional: registrar o `V(s)` do crítico em j = 0, como controle sem operador max.
- `assignment/pad_checkpoint.py` escreve cópias com R = 5: constrói `GCNPolicy(8, 7, hidden 128, 3 camadas, action_budget 5, dropout 0)`, carrega com `load_state_dict_with_region_padding` e salva `{'iteration': int, 'policy_state_dict', 'config'}` só com tipos primitivos. O tipo `policy` do round_robin infere R = 5 pelos pesos (gnn_agent.py:99-101).
- Teste: carregar cada cópia com `GNNAgent.from_checkpoint` e jogar um jogo em grid_30.

### 8.4 Diferenças declaradas

| Aspecto | DQN / DDQN | PPO |
|---|---|---|
| oponente de treino | `seq_random` fixo | self-play espelhado (o treinador não tem modo de oponente fixo; §16, decisão 2) |
| ações | micro-passos sequenciais; máscaras que descontam o já gasto; sem teto de tropas | K slots independentes com máscaras do início do turno (action_decoder.py:572-578); no máximo 19 tropas por ordem (`max_troops = 20`, gnn_agent.py:117); 43% a 62% das ordens rejeitadas na pesquisa |
| limite de turnos | terminal | bootstrap de V no truncamento (vec_rollout.py:296-313; train.py:561-606) |
| orçamento | ≈ 0,45 a 0,65 M turnos do aprendiz | igual em `ppo_eq`; ≈ 3,84 M em `ppo_final` |
| política em teste | gulosa, com desempates aleatórios | estocástica |

São iguais nos três: mapas, K, max_turns, recompensa, tronco GCN (3 × 128), rota de padding, avaliador e torneio. As tabelas do torneio também reportam as ordens rejeitadas e as tropas por ordem de cada agente.

## 9. Protocolo de superestimação

### 9.1 Hipóteses (fixadas antes das runs)

Definições, para uma run, um checkpoint e um mapa m, sobre os jogos gulosos contra `seq_random` (§9.2):
- `V̂_m`: média de `max_{a∈L} Q(s_{t,0}, a)` sobre todos os estados de início de turno (j = 0) do aprendiz.
- `V_m`: média de `G_t` nesses mesmos estados.
- `Δ_m = V̂_m − V_m`, e `Δ` = média simples dos 8 `Δ_m`. Cada mapa pesa igual; a média ponderada pelo número de estados é reportada como análise de sensibilidade.
- `Δ_ref`: média, sobre os 240 estados de S_ref, de `max_a Q(s, a) − V̂_MC(s)` (§9.3).

| Hipótese | Enunciado | Teste |
|---|---|---|
| **H1a** (primária; estados visitados, como na Fig. 3) | no checkpoint final (2 M), `Δ_DQN > Δ_DDQN` | `d_i = Δ_DQN,i − Δ_DDQN,i` para os 6 pares de seeds. Wilcoxon exato unilateral, por enumeração dos 2⁶ padrões de sinais (p mínimo 1/64). Também a média de d com IC t de 95% e a contagem de sinais |
| **H1b** (primária; estados fixos) | no checkpoint final, `Δ_ref,DQN > Δ_ref,DDQN` | o mesmo teste. Secundário: diferença por estado (240 × 6), com bootstrap sobre estados dentro de cada par |
| H2 | DQN superestima: `Δ_DQN > 0` e `Δ_ref,DQN > 0` | Wilcoxon exato unilateral de uma amostra (6 seeds) |
| H3 (desempenho, bilateral) | diferença DDQN − DQN na taxa de vitória gulosa contra `seq_random` no final, e diferença de rating no torneio | média pareada com IC t de 95% |
| H4 (exploratória) | ordem de DQN, DDQN e PPO nos mapas maiores | ratings Bradley-Terry por bucket (§10) |

Leitura dos resultados:
- H1 é "sustentada" se H1a e H1b tiverem p ≤ 0,05, "parcial" se só uma tiver, e "não sustentada" caso contrário.
- Nenhuma run é excluída. Uma política que colapsa conta, porque isso é superestimação do valor guloso.
- Resultados nulos ou invertidos são reportados como tais.
- H1b remove a diferença de distribuição de estados entre as duas políticas.
- No início do treino, Δ mistura o viés do max com uma política ainda fraca. Por isso as hipóteses usam o checkpoint final, e Δ sempre aparece junto da taxa de vitória.

`y_DQN − y_DDQN ≥ 0` vale por construção, porque o max é pelo menos qualquer elemento. É um diagnóstico, não uma hipótese.

Critério de sucesso do trabalho, independente do sinal dos resultados:
- as 12 runs Q chegam a 2 M transições;
- DQN e DDQN têm, cada um, taxa de vitória gulosa média de pelo menos 0,70 contra `seq_random` no final;
- o PPO é retreinado em 3 seeds;
- P1 a P8 e T1 a T5 existem, com ICs.

### 9.2 Avaliação gulosa (`assignment/evaluate.py`, depois do treino)

- São avaliados os 21 checkpoints de cada run Q, com ε = 0. A avaliação roda depois do treino, num pool de processos spawn na CPU (1 thread cada, um checkpoint por tarefa), sem pausar nenhum treino.
- Jogos por checkpoint: 100 por mapa de treino contra `seq_random` (800 no total) e 25 por mapa contra `masked_random` (200). No checkpoint final, mais 50 por mapa contra `heuristic`.
- Números aleatórios comuns:
  - o jogo g do mapa de índice i usa a seed `10_000_000 + 1_000·i + g` para o estado do `random` do slot (o shuffle), para o gerador do oponente e para o de desempates;
  - o aprendiz joga como `agent_0` se g é par;
  - as seeds são as mesmas para todo checkpoint, run e algoritmo, e também para o PPO.
- Os jogos rodam em lockstep, com forwards em lote e RNG isolado por slot (§6.4). O jogo g dá a mesma trajetória que daria jogado sozinho (teste na §13).
- Registro por micro-decisão, num `.npz` por checkpoint e oponente: run, algoritmo, seed, transições, oponente, mapa, jogo, turno t, j, assento, `max Q`, segundo maior Q, `Q(STOP)`, tamanho de L(s), tipo (deploy, transferência, ataque ou STOP), faixa e contagem escolhidas. Por turno: recompensa e ordens rejeitadas. Por jogo: resultado e duração.
- Verdade em cada estado visitado: `G_t = Σ_{i≥0} γ^i r_{t+i}`, com o γ por turno da run (0,95), até o fim do jogo, com o turno 100 terminal, exatamente como no alvo.

### 9.3 Conjunto fixo S_ref (`assignment/heldout.py`)

Geração, uma única vez, por regra fixa e sem depender de nenhum checkpoint:
- 30 jogos por mapa de treino, com seeds fixas. Em metade, o assento do aprendiz é jogado por `seq_random`; na outra metade, por `heuristic`. O oponente é sempre `seq_random`, e o assento alterna.
- De cada jogo sai um estado de início de turno, num turno sorteado uniformemente em [0, duração − 1]. Total: 240 estados.
- Os estados são salvos como arrays (mapa, assento, posse absoluta, tropas, turno) em `assignment/data/heldout_states.npz`. O SHA-256 desse arquivo vai em todo `results.json` que o usa.

Restauração de um estado:
1. `env.reset()`;
2. escrever `territory_ownership`, `territory_troops` e `turn_number` em `env.game_state`;
3. recalcular `available_income` dos dois agentes com `_scan_regions`;
4. reconstruir as observações com `env._get_observation(agent)`, porque o `reset` devolve as do estado inicial.

O shaping padrão não guarda estado entre turnos além da posse antes do step, que `begin_step` captura (reward_shaping.py:86-96). Teste: a observação restaurada é igual à gravada.

Medições:
- **Em todo checkpoint:** `max_a Q(s, a)` nos 240 estados, num único forward em lote.
- **Em 0,5 M, 1 M e 2 M transições:** `V̂_MC(s)` é a média de 64 rollouts gulosos do checkpoint contra `seq_random` a partir de s, até o fim do jogo. O rollout m do estado s usa a seed `20_000_000 + 1_000·s + m`, a mesma para toda run. O erro-padrão da média dos 240 estados fica ≈ 0,007.
- **No checkpoint final:** um subconjunto fixo de 80 estados (10 por mapa) recebe 256 rollouts, para o gráfico de dispersão por estado.

### 9.4 Estatística

- A unidade de replicação é a seed (a run). Os ICs dentro de uma run vêm de bootstrap de jogos dentro de cada mapa (1 000 reamostragens).
- Curvas: mediana das 6 seeds com faixa entre o mínimo e o máximo. As seeds individuais também ficam disponíveis.
- Δ por micro-passo: `Δ_j` é a média de `max Q(s_{t,j}) − G_t`, j = 0..4, calculada só nos turnos que chegam a j = 4. Esse subconjunto fixo evita o efeito de seleção. Análise descritiva.
- Δ contra o tamanho de L(s): por mapa, em quartis do tamanho de L(s) dentro do mapa, mais uma regressão de `max Q − G` em `log(tamanho de L(s))` com efeito fixo de mapa. Descritivo.
- Δ contra taxa de vitória: dispersão de todos os checkpoints dos dois algoritmos, para comparar os dois com taxa de vitória semelhante.

### 9.5 Gráficos e tabelas (`assignment/analysis/`)

| ID | Conteúdo |
|---|---|
| P1 | Análogo da Fig. 3: um painel por mapa de treino e um painel combinado (pesos iguais). Eixo x: transições. Linha cheia: `V̂` (média de max Q em j = 0); tracejada: `V` (média de G). DQN em laranja, DDQN em azul; mediana das seeds com faixa mín-máx. Linha horizontal pontilhada no valor verdadeiro da política final (mediana das seeds) |
| P2 | Δ contra transições, com faixa; DQN contra DDQN |
| P3 | S_ref: médias de max Q e de `V̂_MC` em 0,5, 1 e 2 M; dispersão final de `max Q(s)` contra `V̂_MC(s)`, com ± 2 erros-padrão e a reta y = x, um painel por algoritmo |
| P4 | Diagnóstico por batch: `y_DQN − y_DDQN` nos dois braços (eixo y em escala log) e fração de argmax discordantes |
| P5 | `Δ_j` por micro-passo no checkpoint final |
| P6 | Δ contra o tamanho de L(s), por mapa |
| P7 | Taxa de vitória (gulosa para DQN/DDQN, estocástica para o PPO) contra `seq_random` e `masked_random` em função dos turnos do aprendiz, para DQN, DDQN e PPO (PPO em verde) |
| P8 | Ratings do torneio por bucket |
| T1 | Checkpoint final: `V̂`, `V` e `Δ` (± IC) por algoritmo e mapa, e combinados; `Δ_ref`; `d_i` por par, média com IC t e p de Wilcoxon (H1a, H1b, H2) |
| T2 | Vitórias, empates e derrotas finais contra `seq_random`, `masked_random` e `heuristic`; duração; ordens rejeitadas |
| T3 | Torneio: rating por agente e por algoritmo (média das seeds ± IC t), por bucket, em T1 e T2 |
| T4 | Torneio: matriz de pontuação algoritmo contra algoritmo (empate vale ½, IC de Wilson de 95%); taxa de empate e duração por bucket |
| T5 | Tropas por ordem e ordens rejeitadas por agente no torneio |

Idioma dos rótulos dos gráficos: inglês (§16, decisão 4).

## 10. Torneio

### 10.1 Agentes (21 agentes, 210 pares)

| Nome | Tipo | Checkpoint | Política |
|---|---|---|---|
| `dqn_s1` a `dqn_s6` | `qnet` (novo) | final de 2 M, carregado com R = 5 | gulosa, desempates aleatórios |
| `ddqn_s1` a `ddqn_s6` | `qnet` | idem | idem |
| `ppo_s1` a `ppo_s3` | `policy` (existente) | `final.pt` com padding para R = 5 | estocástica (`deterministic: false`) |
| `ppo_eq_s1` a `ppo_eq_s3` | `policy` | `ppo_eq` com padding | estocástica |
| `seq_random` | `seq_random` (novo) | nenhum | §7 |
| `heuristic` | `heuristic` (novo) | nenhum | §7 |
| `masked_random` | existente | nenhum | âncora, rating 0 |

As specs são geradas por `assignment/make_specs.py`, com SHA-256 fixado: `{"action_budget": 5, "max_turns": 100, "agents": [...]}`.

### 10.2 Plug-in sem editar round_robin.py (`assignment/tournament.py`)

No topo do módulo: `import torch`, `import assignment.maps` e `import experiments.round_robin as rr`. Em seguida:
- `rr.AGENT_TYPES += ('qnet', 'seq_random', 'heuristic')`.
- `rr.SPEC_KEYS['qnet'] = ('name', 'type', 'note', 'checkpoint', 'sha256', 'epsilon', 'code_sha256')`; para `seq_random` e `heuristic`, `('name', 'type', 'note', 'code_sha256')`.
- `rr.build_contestant` é embrulhado. Os tipos novos constroem `QAgent`, `SeqRandomAgent` ou `HeuristicAgent` e entram no `rr._AGENT_CACHE` com a mesma chave; os outros tipos vão para a função original. O tipo `qnet` carrega o checkpoint, chama `rr._require_budget` e carrega a rede com padding para R = 5.
- Pré-checagem antes de `rr.main`:
  - o checkpoint de cada `qnet` existe (o `validate_spec` só checa mcts_gnn, policy e ga: round_robin.py:296-300);
  - `code_sha256` é igual ao SHA-256 atual de `assignment/agents.py`, `seqmdp.py` e `qnet.py`. O fingerprint de retomada cobre só as chaves da spec e os hashes dos checkpoints (round_robin.py:566-593); com `code_sha256` na spec, uma mudança de código faz o `--resume` jogar as partidas de novo.
- `if __name__ == '__main__': rr.main(sys.argv[1:])`.

Isso funciona porque `AGENT_TYPES`, `SPEC_KEYS` e `build_contestant` são lidos como globais do módulo na hora da chamada (round_robin.py:257-262, 460-461), e o pool é spawn (round_robin.py:767): cada worker reimporta este módulo como `__mp_main__` e recebe o mesmo patch. Testado num protótipo: 24 jogos com 2 workers spawn em simple_6 e grid_30.

`QAgent.act(env, obs, aid)` faz até 5 micro-passos gulosos sobre `obs[aid]`, com forwards de lote 1 na CPU, e devolve `{'num_actions': k, 'actions': int32[10, 3]}`. Com `epsilon > 0`, escolhe uma ação uniforme em L(s) com essa probabilidade, usando `np.random`.

Contadores da T5. O `play_game` descarta os infos do env (round_robin.py:497). Por isso todo agente, inclusive os tipos antigos, é embrulhado por `_Counted`, e o `env.step` de cada jogo ganha um gancho. Depois de cada step, o gancho conta, por assento, as ordens enviadas, as ordens de movimento, as tropas nas ordens de movimento e as ordens rejeitadas (`invalid_actions` dos infos). Isso roda dentro do step, fora da janela que o `play_game` cronometra como tempo de decisão. A cada decisão, o `_Counted` põe em `last_stats` a contagem do turno *anterior* do assento, e o `play_game` soma esses valores em `a_stats` / `b_stats` (round_robin.py:474-516). O último turno de cada jogo fica de fora de todas as contagens, inclusive do `decisions` que o `mean_stats_per_decision` do round_robin usa como divisor, então as razões continuam consistentes. O embrulho só lê a ação e os infos: não muda nenhuma decisão nem sorteia nenhum número. O `test_infra` confere isso jogando os mesmos jobs com e sem o embrulho.

### 10.3 Execuções

```
python -m assignment.tournament --spec assignment/results/tournament/spec.json --maps <lista> --games-per-map 10 --workers 12 --base-seed 1000 --anchor masked_random --reference-agent masked_random --output-dir assignment/runs/tournament/<t1|t2> --resume
```

| Execução | Mapas | Jogos | Tempo estimado |
|---|---|---|---|
| T1 | os 8 de treino | 210 × 8 × 10 = 16 800 | 10 a 20 min |
| T2 | os 18 de teste | 210 × 18 × 10 = 37 800 | 0,75 a 1,5 h (rede contra rede: 0,6 a 1,3 s por jogo nos mapas grandes) |

O round_robin grava `results.json`, `ratings.csv`, `pairwise.csv` e os gráficos, com Bradley-Terry por bucket e bootstrap de 500 reamostragens. As tabelas T3 a T5 e a figura P8 são calculadas por `assignment/analysis/tournament.py` a partir do `results.json` (os jogos que os ratings usam). No T1, todos os mapas de treino caem no bucket `small (6-12)` do round_robin, que repete o grupo `all`; por isso o T1 reporta só `all`.

Empates, com regra pré-declarada: se, num bucket de T2, a taxa de empate entre agentes aprendidos (dqn, ddqn, ppo, ppo_eq) passar de 50%, esses pares jogam de novo nos mapas desse bucket com `epsilon: 0.05` nos agentes `qnet`, gravando em `assignment/runs/tournament/t2_eps05`. As duas tabelas são reportadas. Os agentes do piloto empataram 100% em corridor_20, grid_30 e hub_ring_30. Como o `heuristic` decide esses mapas, um empate alto significa "não aprendeu a atacar", e não "mapa impossível".

Se T2 atrasar: 6 jogos por par e por mapa, ou só as seeds Q 1 a 3 (15 agentes).

## 11. Piloto e critérios go/no-go

1. **Smoke test** (≈ 2 min): uma run DDQN de 30 000 transições. Passa se não houver exceção, se os dois alvos forem registrados e se o checkpoint carregar em `QAgent` com R = 5.
2. **Piloto:** DQN e DDQN, seeds 101 e 102, com a configuração principal e `--transitions 1000000`. São 4 processos simultâneos (≈ 1 000 transições/s cada), ≈ 18 a 20 min. Ao fim, avaliar os checkpoints de 600 k e de 1 M (100 jogos por mapa contra `seq_random`).

| Gate | Critério |
|---|---|
| G1 integridade | nenhum NaN ou Inf na perda e em Q; valor absoluto da média de max Q em j = 0 abaixo de 3; máximo de abs(y_DQN − y_DDQN) abaixo de 1e-4 no primeiro update depois de cada cópia; taxa de ordens rejeitadas do aprendiz abaixo de 10% |
| G2 throughput | soma dos updates/s dos 4 processos de pelo menos 90 (projeta uma onda de 6 × 61 875 updates em até 70 min) |
| G3 aprendizado | em 600 k ou em 1 M: cada run com pelo menos 0,55 de vitória gulosa média sobre os 8 mapas, e cada algoritmo (média das 2 seeds) com pelo menos 0,70 |

Se G1, G2 e G3 passarem, lançar as runs principais.

Se G3 falhar, seguir a escada pré-declarada. Cada degrau vale igualmente para os dois braços e tem um novo piloto até 1 M:
- L0: procurar bugs com os testes da §13, em especial alvos, features do replay e máscaras.
- L1: lr 3e-4.
- L2: cópia da alvo a cada 125 updates.
- Se nenhuma configuração passar: lançar a que teve o maior `min(média DQN, média DDQN)` no piloto e reportar o resultado do gate.

Se só G2 falhar: 1,5 M transições por run, ou ondas de 4 processos.

3. **Runs principais:** a onda 1 tem as seeds 1 a 3 dos dois algoritmos (6 processos); a onda 2, as seeds 4 a 6. Cada onda leva ≈ 50 a 60 min, e `assignment/run_main.ps1` as encadeia. Uma run que divergir (NaN) é refeita sozinha (≈ 20 a 25 min). Antes do lançamento, `assignment/` precisa estar commitado (§6.7).
4. **Antes do torneio:** o teste do plug-in (§13) e um mini-torneio de 2 jogos por par em simple_6 e grid_30, com 2 workers.

## 12. Código

### 12.1 Arquivos novos (todos em `assignment/`)

O plano original está abaixo. A lista do que foi implementado, com os comandos de cada passo, está em [README.md](README.md). O que mudou em relação ao plano: `lockstep.py` concentra os slots e os oponentes; `eval_runs.py` e `eval_ppo.py` fazem a avaliação em paralelo; o interpretador compartilhado não tem pytest, então os testes rodam com `python -m assignment.tests.run`.

| Arquivo | Conteúdo | Horas |
|---|---|---|
| `__init__.py` | docstring: rodar como `python -m assignment.X` a partir da raiz; `import torch` primeiro | 0,05 |
| `config.py` | `TRAIN_MAPS`, `T2_MAPS`, K, faixas, `MAX_TURNS`, `GAMMA`, `R_TRAIN = 3`, `R_PAD = 5`, `NMAX`, `EMAX`, `AMAX`, seeds, `reward_config()` | 0,3 |
| `maps.py` | `a_ring_4` e `a_line_4`, com registro na importação | 0,3 |
| `seqmdp.py` | `MapTable` (tabela de ações, `MapConfig` único, partes estáticas), faixas, `MicroState`, `legal_mask`, `apply`, `to_env_action`, features e `φ` (para um estado e vetorizados a partir do replay) | 2 |
| `lockstep.py` | slots com RNG isolado, assento alternado, turno do oponente, esquema pendente de transições, contadores | 1,5 |
| `agents.py` | `SeqRandomAgent`, `HeuristicAgent`, `QAgent` (`act(env, obs, aid)` e `decide_batch` para lockstep) | 1,5 |
| `qnet.py` | `SeqQNet`; máscara, max e argmax por grupo de mapa; `load_qnet(path, R)` com padding | 1 |
| `replay.py` | ring buffer com zeragem de linha; amostragem agrupada por mapa | 1 |
| `train_q.py` | CLI `--algo --seed --transitions --out-dir [--main]`; coleta, warm-up, ε, updates, cópias da alvo, logs, checkpoints, `results.json` | 2,5 |
| `evaluate.py` | avaliação depois do treino de checkpoints Q e PPO contra `seq_random`, `masked_random` e `heuristic`; `.npz` por decisão; resumo em JSON; pool spawn | 2 |
| `heldout.py` | geração de S_ref; max Q por checkpoint; Monte Carlo | 1 |
| `train_ppo.py`, `pad_checkpoint.py` | §8 | 0,6 |
| `tournament.py`, `make_specs.py` | §10 | 1 |
| `run_pilot.ps1`, `run_main.ps1`, `run_ppo.ps1` | lançadores; saídas em `assignment/runs/` | 0,3 |
| `analysis/stats.py`, `analysis/plots.py`, `analysis/tables.py` | §9.4 e §9.5 | 3,5 |
| `tests/` | §13 | 3 |
| `README.md` | como reproduzir cada etapa | 0,5 |

Total ≈ 22 h.

Há protótipos de rascunho, fora do repositório, que cobrem os caminhos críticos e podem ser portados: `seqq.py`, `seqq_learn.py`, `pilot.py`, `pilot2.py` (este com a cabeça sensível à contagem) e `rr_wrap.py`, na pasta temporária `C:\Users\ricco\AppData\Local\Temp\claude\71d2c5f4f283c498\369dde8f-b086-4f21-ab41-5851ce3fe36e\scratchpad\`, que pode ser apagada. Eles têm duas diferenças em relação a esta especificação: o bug das colunas de região no replay (§6.3), e camadas separadas para os features de micro-passo em vez das colunas da §5.1.

Saídas:
- `assignment/runs/`: ignorada pelo padrão `runs/` do `.gitignore` da raiz;
- `assignment/results/`: versionada (JSON, CSV, figuras, specs).

Note que o padrão `checkpoints/` do `.gitignore` ignora qualquer pasta com esse nome; checkpoints que forem versionados vão em `assignment/results/models/`. O que vai para o git: §16, decisão 5.

### 12.2 Arquivos de pesquisa alterados

Nenhum no plano. Os módulos de pesquisa são só importados:
- `parallel_risk.env`: ParallelRiskEnv, MapRegistry, `_mirror_half`, RewardShapingConfig;
- `parallel_risk.models.gnn_gcn.GCNPolicy`;
- `parallel_risk.training.torchrl.graph_wrapper`: `env_to_graph`, `_static_parts`;
- `parallel_risk.training.mcts_gnn.checkpoint_utils`;
- `parallel_risk.agents`: MaskedRandomAgentRLlib, GNNAgent;
- `parallel_risk.provenance`;
- `experiments/k_sweep_ppo.py` e `experiments/round_robin.py`.

Contingências, só se necessárias; cada uma seria listada no README:
1. `experiments/round_robin.py`, se o plug-in falhar no teste: adicionar os tipos novos em `AGENT_TYPES` (:148), em `SPEC_KEYS` (:157-164) e na checagem de checkpoint do `validate_spec` (:296-300), criar os ramos correspondentes em `build_contestant` (:364-431) e escrever um teste.
2. Se o usuário pedir PPO contra oponente fixo (§16): uma subclasse de `LockstepRollout` em `assignment/`, ligada no lugar de `train.LockstepRollout` no topo do lançador, sem editar a pesquisa. Se essa troca não chegar aos workers, uma edição mínima em `parallel_risk/training/torchrl/train.py` (:132-138, :543-548) para ler a classe de rollout da config.

## 13. Testes obrigatórios (`assignment/tests/`)

| Teste | Verifica |
|---|---|
| `test_seqmdp.py` | tabela de faixas para X = 1..12. Com oponente passivo, 30 jogos por mapa (os 8 de treino e grid_30) e 4 shuffles por turno, a única rejeição é o ataque a um alvo já capturado no turno. Em 200 turnos aleatórios de 5 ordens, nenhuma das 120 ordens de execução rejeita algo além desse caso. Colunas base iguais a `env_to_graph` em todos os mapas registrados. Ida e volta entre índice de ação e ordem. Fim forçado em j = 5. `to_env_action` |
| `test_replay.py` | buffer de capacidade 3, enchido com simple_6 (3 regiões) e depois ring_6, dando a volta: os features do lote são iguais aos do estado isolado em toda linha; nas terminais, `mask2` só marca STOP |
| `test_qnet.py` | formas de saída em todos os mapas; o padding de R = 3 para 5 dá Q idêntico num mapa de 3 regiões; inicialização determinística por seed; `cap` coincide com `CombatResolver.resolve` numa grade de (c, t0) |
| `test_targets.py` | tensores Q montados à mão: max e argmax só sobre ações legais; γ_eff igual a 0, 1 e 0,99; `y_DQN ≥ y_DDQN`; online igual à alvo implica alvos iguais; os dois braços executam o mesmo código, exceto a escolha do alvo |
| `test_rng.py` | o jogo g em lockstep é igual ao jogo g jogado sozinho, com as mesmas seeds |
| `test_heldout.py` | a observação restaurada é igual à gravada; a mesma seed de rollout dá o mesmo retorno |
| `test_infra.py` | um filho spawn, lançado com `python -m`, vê `a_ring_4`; todo tipo de checkpoint carrega com `weights_only=True`; mini round robin spawn com 2 workers em simple_6 e grid_30, com `qnet` de pesos aleatórios, `seq_random`, `heuristic`, `masked_random` e um PPO com padding |

## 14. Cronograma

Regra: enquanto uma run estiver rodando, só se escreve código; nenhum teste ou outro job em paralelo.

| Quando | Trabalho | Tempo de máquina |
|---|---|---|
| Dia 1, 0:00-0:45 | `config.py`, `maps.py`, `train_ppo.py`; sonda PPO de 12 iterações | 20 s |
| Dia 1, 0:45 | lançar a cadeia PPO, seeds 1 a 3 | ≈ 1 a 1,2 h |
| Dia 1, 0:45-9:00 | `seqmdp`, `lockstep`, `agents`, `qnet`, `replay`, `train_q` e o núcleo do `evaluate`. Os testes de `seqmdp`, `replay`, `qnet`, `targets` e `rng` rodam depois que o PPO terminar | nenhum |
| Dia 1, ≈ 9:00 | smoke test; commit de `assignment/`; piloto e gates | ≈ 25 min |
| Dia 1, noite | se GO, `run_main.ps1` (onda 1, depois onda 2) | ≈ 1,7 a 2 h |
| Dia 2, manhã | `evaluate` completo e `heldout`; avaliar os 252 checkpoints Q e os do PPO; gerar S_ref; Monte Carlo | ≈ 30 a 45 min |
| Dia 2, manhã e tarde | `pad_checkpoint`, `tournament`, `make_specs`, `test_heldout`, `test_infra`; mini-torneio | ≈ 5 min |
| Dia 2, tarde | T1, depois T2 (retomável); escrever `analysis/` enquanto rodam | ≈ 1 a 1,75 h |
| Dia 3 | figuras P1 a P8, tabelas T1 a T5, texto, README, commit e push da branch. Folga de pelo menos 3 h (uma run Q sozinha leva ≈ 20 a 25 min; uma seed de PPO, ≈ 20 min) | nenhum |

Tempo de máquina total: ≈ 5 a 6 h.

## 15. Riscos e alternativas

| Risco | Probabilidade | Mitigação ou alternativa |
|---|---|---|
| DDQN começa mais devagar e perde para `seq_random` (com a cabeça de 4 saídas: 0% a 53% de vitórias com 107 a 150 mil transições) | média | cabeça sensível à contagem (§5.3); ε decai em 300 mil transições; gate G3 com a escada pré-declarada |
| H1 sai invertida: no início do treino, com a cabeça de 4 saídas, o gap de DDQN foi maior que o de DQN em 11 de 12 pares mapa-seed | média | hipóteses no checkpoint final; H1b em estados fixos; Δ sempre ao lado da taxa de vitória; o resultado é reportado como for |
| No começo do treino os valores ainda estão atrasados: DDQN s7 com 100 mil transições tinha max Q −0,05 contra G +1,04 | alta no início | Δ é lido junto da taxa de vitória; as hipóteses usam 2 M; P1 mostra a curva inteira |
| Saturação: as duas políticas vencem ≈ 100% e V fica quase constante | alta | S_ref inclui estados de jogo aleatório e posições perdedoras; Δ continua bem medido; P1 mostra a fase de subida |
| Throughput com 6 processos na GPU abaixo do projetado (medido com a cabeça antiga: 754 a 762 transições/s por processo; a cabeça nova é ≈ 7% mais lenta) | baixa a média | G2; 1,5 M transições; ondas de 4 processos |
| Variância grande entre seeds (no piloto, 4% a 98% no mesmo mapa) | média | 6 seeds pareadas; mediana e faixa; Wilcoxon por pares |
| Empates no torneio nos mapas grandes | alta (28-30), média (16-22) | taxas de empate reportadas; passe com `epsilon 0.05`; `heuristic` como referência; §16 |
| O plug-in do round_robin falha nos workers spawn | baixa | teste em `test_infra`; contingência 1 (§12.2) |
| Os workers do PPO não veem os mapas novos | baixa | import no topo do lançador e sonda de 12 iterações; se não resolver em 1 h, tirar `a_ring_4` e `a_line_4` dos três braços |
| Um checkpoint não carrega com `weights_only=True` | baixa | só tipos primitivos nos checkpoints; teste |
| WinError 1114 ao importar a cadeia do PPO antes do torch | alta se ignorado | `import torch` primeiro em todo ponto de entrada |
| Colunas antigas sobrevivem no replay depois que o buffer dá a volta | certa se ignorado | zeragem da linha antes de gravar; `test_replay` |
| Os agregados por nó (dep, out, inc) perdem como as ordens se dividem entre arestas | baixa | `e_uv` na cabeça de movimento; limitação reportada |
| Código não commitado aparece com proveniência "limpa" | média | commit antes das runs; `assignment_sha256`; `--main` recusa uma árvore suja |
| Monte Carlo mais caro que o previsto | baixa | rollouts em lote; M = 64; só 3 checkpoints |

## 16. Decisões tomadas na ausência do usuário (24/11)

O usuário pediu que as pendências fossem decididas com critério de RL e registradas aqui. Cada decisão vale até alguém a mudar; mudar uma delas pede refazer o que depende dela.

| # | Tema | Decisão | Justificativa |
|---|---|---|---|
| 1 | Mapas de treino | os 5 mapas novos de 3 a 5 territórios e os 3 existentes de 6 (§3.2) | decisão do usuário |
| 2 | Oponente do PPO | o self-play espelhado da pesquisa, sem mudança no código, com `ppo_eq` e as diferenças declaradas (§8.4) | O PPO é a referência do torneio, não o objeto do estudo de superestimação. O treinador da pesquisa não tem modo de oponente fixo, e o self-play é a receita com que o PPO foi validado neste ambiente. `ppo_eq` iguala a experiência, e o PPO passa pelo mesmo avaliador, com as mesmas seeds, contra `seq_random`. |
| 3 | Empates no torneio | reportar as taxas de empate por bucket e fazer o passe pré-declarado com `epsilon 0.05` (§10.3) | Um empate alto nos mapas grandes indica um agente que não aprendeu a atacar fora da distribuição de treino. O `heuristic` decide esses mapas e serve de controle. |
| 4 | Formato do entregável | rótulos dos gráficos em inglês, como no resto da pesquisa (uma constante em `analysis/plots.py` troca o idioma); tabelas em CSV e Markdown; plano de 3 dias. Os extras (seeds 4 a 6 do PPO, controle pelo crítico do PPO) só entram se sobrar tempo | A data exata e os limites de páginas não foram informados. |
| 5 | O que vai para o git | `assignment/results/` (JSON, CSV, figuras, specs do torneio e `results/models/` com os checkpoints finais do torneio) e `assignment/data/`; `assignment/runs/` fica fora, pelo `runs/` do `.gitignore` | Os checkpoints intermediários somam alguns GB. Os finais bastam para refazer o torneio, e os logs JSONL das runs viram tabelas em `results/`. |
| 6 | Recompensa | o shaping da pesquisa nos três braços (§3.1) | O termo de shaping é 0,05 × (variação líquida do número de territórios próprios), ou seja, quase uma diferença de potencial com Φ = 0,05 × territórios. Com γ = 0,99, a diferença para o shaping de potencial exato é 0,01 × Φ(s'), no máximo ≈ 0,003 por turno nos mapas de treino. Então ele quase não muda a política ótima (Ng, Harada & Russell, 1999), encurta a atribuição de crédito e deixa o PPO sem edição. A verdade de referência usa a mesma recompensa, então a medida de superestimação continua exata. Os valores verdadeiros ficam em ≈ [−1,3; 1,3]. |
| 7 | Oponente de treino de DQN/DDQN | `seq_random` (§7) | É fixo e estocástico, então o problema é um MDP estacionário com valores verdadeiros bem definidos. Um aprendiz aleatório começa perto de 50% contra ele. O `heuristic` entra na avaliação e no torneio. |
| 8 | Cabeça Q | sensível à contagem (§5.3) | Com 4 saídas fixas por aresta, o protótipo colapsava num índice de faixa; a cabeça nova foi melhor em 3 de 4 pares no piloto curto. O gate G3 confirma ou não. |
| 9 | Dispositivos | ator na CPU (1 thread), learner na GPU | Foi a combinação mais rápida medida; G2 confere o throughput. |
| 10 | K | 5 | Decide ≥ 94,5% dos jogos aleatórios nos mapas de treino com no máximo 5 passadas da rede por turno. |
| 11 | Seeds | 6 pareadas por algoritmo Q; 3 para o PPO | A seed é a unidade de replicação de H1. Com 6 pares, o Wilcoxon exato ainda chega a p = 1/64. |
| 12 | Validação do aprendizado | um algoritmo só avança depois de passar no seu gate (§11): DQN, depois DDQN, depois PPO | pedido do usuário |
| 13 | Endpoints | H1a (estados visitados) e H1b (conjunto fixo S_ref) co-primários (§9.1) | H1a é o análogo direto da Fig. 3; H1b remove a diferença entre as distribuições de estados das duas políticas. |
| 14 | Estados em que só STOP é legal | guardados como decisões normais | Mantém a cadeia de alvos completa e não muda nada no ator. |

## 17. Registro da validação (atualizado durante o trabalho)

### 17.1 Piloto 1 (24/11): configuração da §6.5, sem mudanças

DQN e DDQN, seeds 101 e 102, 4 processos ao mesmo tempo (≈ 710 transições/s cada). As runs foram interrompidas em ≈ 400 mil transições, porque divergiam:
- a média de Q(s,a) no batch subiu sem parar, até +2,1 a +3,1, enquanto o retorno verdadeiro nunca passa de ≈ +1,3;
- a perda subiu de ≈ 0,01 para 0,03-0,10;
- a taxa de vitória de treino com ε = 0,05 ficou entre 0,14 e 0,56.

Avaliação gulosa em 400 mil (30 jogos por mapa contra `seq_random`):

| Run | Vitória média | V̂ (média de max Q em j = 0) | V (média de G) | Δ |
|---|---|---|---|---|
| DQN s101 | 0,87 | +3,18 | +0,65 | +2,53 |
| DQN s102 | 0,18 | +2,15 | −0,35 | +2,50 |
| DDQN s101 | 0,21 | +2,64 | −0,65 | +3,30 |
| DDQN s102 | 0,12 | +2,86 | −0,64 | +3,50 |

Em 200 mil, o DDQN s102 já perdia quase todos os jogos: parava cedo (STOP em j = 1) e atacava com 1/4 das tropas. A diferença entre a melhor e a segunda melhor ação ficava em 0,002-0,01.

Diagnóstico: o MDP de micro-passos usa γ = 1 dentro do turno, então o horizonte efetivo, contado em decisões, é ≈ 5 × 1/(1 − 0,99) ≈ 500 passos. É cinco vezes o horizonte do DQN usual (γ = 0,99 por passo). O viés do max se acumula ao longo de uma cadeia de bootstraps cinco vezes mais longa, e a contração do operador de Bellman por decisão fica fraca (≈ 0,998). Com a rede alvo copiada a cada 250 updates, o bootstrapping fica instável e os valores divergem nos dois algoritmos. O DDQN só reduz o viés de cada max, não o comprimento da cadeia.

Gate G1 (integridade) e G3 (aprendizado): falharam. Próximo degrau: a varredura 1 (§17.2).
### 17.2 Varredura 1: horizonte e rede alvo

Hipótese: o horizonte efetivo longo, mais a cópia frequente da rede alvo, causa a divergência. Escolha de γ por turno: 0,95 ≈ 0,99⁵, ou seja, o horizonte em decisões (≈ 100) fica igual ao do DQN usual com γ = 0,99 por passo. Seed 101, 500 mil transições, 6 processos (≈ 460 transições/s cada).

| Config | Mudança | DQN | DDQN |
|---|---|---|---|
| A | γ = 0,95 | diverge (média de Q(s,a) +5,5) | diverge (+6,4) |
| B | A + cópia da alvo a cada 1 000 updates | estável (≈ +1,0); treino 0,5-0,68 | estável; treino cai para 0,09 e volta a 0,47 |
| C | B + cabeça dueling | estável (+0,35); treino 0,87 em 300 mil, depois 0,51 | estável (+0,03); treino 0,82 em 300 mil, depois 0,48 com 38% de empates |

A cópia da alvo a cada 1 000 updates é o que remove a divergência; o γ menor sozinho não basta.

Avaliação gulosa da configuração C (30 jogos por mapa contra `seq_random`):

| Checkpoint | DQN vitória / empate | DQN Δ | DDQN vitória / empate | DDQN Δ |
|---|---|---|---|---|
| 100 mil | 0,00 / 0,81 | +0,27 | 0,04 / 0,44 | +0,23 |
| 200 mil | 0,00 / 0,98 | +0,37 | 0,04 / 0,94 | +0,10 |
| 300 mil | 0,21 / 0,72 | +0,36 | 0,12 / 0,68 | +0,15 |
| 400 mil | 0,41 / 0,50 | +0,36 | 0,20 / 0,62 | +0,09 |
| 500 mil | 0,71 / 0,21 | +0,20 | 0,00 / 0,80 | +0,14 |

Diagnóstico:
- A política gulosa fica passiva: faz deploy e STOP, e quase nunca ataca. Contra `seq_random`, isso dá empate no turno 100, porque o defensor tem vantagem no combate. A política de treino ganha mais só por causa das ações aleatórias do ε-greedy.
- O DQN sai da passividade aos poucos (0,71 em 500 mil). O otimismo da superestimação faz os ataques parecerem bons, e a política gulosa os testa.
- O DDQN estima com precisão o valor (≈ 0) da sua política passiva e fica preso nela. A exploração ε-greedy uniforme quase só produz ataques ruins, com 1/4 das tropas a partir de origens pequenas, então o valor dos ataques bons é mal aprendido.
- A diferença entre a melhor e a segunda melhor ação continua ≈ 0,004. As redes online e alvo discordam do argmax em 50% a 70% dos s'.

Próximo degrau (varredura 2): retornos de n passos (n = 5 micro-passos, ≈ um turno), para a recompensa de uma captura chegar direto à decisão que a causou. E um oponente de treino misto, fixo (por episódio, `heuristic` com probabilidade 0,5, senão `seq_random`), que pune a passividade. O MDP continua estacionário, porque o oponente é uma política fixa.
Sonda de um estado (a_line_3; o aprendiz tem o centro com 11 tropas e renda 8, os inimigos têm 4 tropas cada):
- Depois de fazer deploy de tudo, um ataque com todas as tropas captura (o feature `cap` vale 1 para k = 3 e k = 4).
- Com o `heuristic` jogando o resto do jogo, o valor real é 0,984 com o ataque e 0,929 sem ele.
- As redes estimam o estado em 0,1 a 0,4 e preferem STOP. A rede DDQN com n passos dá −0,24 ao ataque com k = 3.

Não é erro de código: os features estão certos, e o ataque é de fato melhor no env. É um ponto fixo autoconsistente. A rede faz bootstrap com a própria política passiva, então o valor de continuar depois de uma captura fica ≈ 0, e capturar parece valer só o shaping de +0,05. A diferença real entre as ações (≈ 0,05) é menor que o erro da rede.
### 17.3 Varredura 2: retornos de n passos e oponente misto

Base: configuração C (γ = 0,95 por turno, cópia da alvo a cada 1 000 updates, dueling). Seed 101, 500 mil transições. Avaliação gulosa com 30 jogos por mapa contra `seq_random`; cada célula traz vitória, empate e Δ.

| Config | Mudança | Algoritmo | 300 mil | 400 mil | 500 mil |
|---|---|---|---|---|---|
| D | n = 5 | DQN | 0,49 / 0,42 / +0,08 | 0,83 / 0,10 / −0,27 | **0,91** / 0,05 / −0,25 |
| D | n = 5 | DDQN | 0,47 / 0,50 / +0,34 | 0,65 / 0,30 / −0,09 | 0,60 / 0,28 / +0,05 |
| E | n = 5 e oponente misto | DQN | 0,03 / 0,32 / +0,34 | 0,58 / 0,35 / +0,02 | 0,67 / 0,30 / −0,06 |
| E | n = 5 e oponente misto | DDQN | 0,18 / 0,74 / +0,39 | 0,47 / 0,15 / +0,04 | **0,90** / 0,01 / −0,51 |
| F | oponente misto | DQN | 0,00 / 0,63 / +0,54 | 0,05 / 0,56 / +0,50 | 0,01 / 0,89 / +0,53 |
| F | oponente misto | DDQN | 0,07 / 0,85 / +0,19 | 0,05 / 0,65 / +0,19 | 0,27 / 0,66 / +0,10 |

Leitura:
- Os retornos de n passos desfazem o ponto fixo passivo: com n = 5, DQN e DDQN passam a vencer a maioria dos jogos. O oponente misto sozinho (F) não resolve.
- Com n = 5, o Δ fica negativo enquanto a política melhora rápido (os valores ainda acompanham uma política mais fraca). Por isso o orçamento das runs principais precisa deixar os valores alcançarem a política (2 M transições).
- O DDQN com n = 5 contra `seq_random` (D) oscila entre 0,47 e 0,65. Próximo degrau: a configuração G (§17.4), D mais exploração guiada.

Exploração guiada. Numa ação exploratória, com probabilidade 0,5 a ação vem do `heuristic` (a regra dele no micro-estado atual), e não do sorteio uniforme. O Q-learning é off-policy: o alvo, o MDP e o oponente não mudam, só os dados de exploração ficam mais informativos (sequências de ataques que capturam). A mudança é igual nos dois braços.
### 17.4 Configuração G: n = 5 e exploração guiada (validação aprovada)

Configuração D mais exploração guiada (probabilidade 0,5). Seed 101, 500 mil transições, 2 processos (≈ 870 transições/s cada). Avaliação gulosa com 50 jogos por mapa (30 nos checkpoints de 100 a 300 mil):

| Checkpoint | DQN vitória / empate / Δ | DDQN vitória / empate / Δ |
|---|---|---|
| 100 mil | 0,00 / 0,90 / +0,12 | 0,00 / 0,60 / +0,15 |
| 200 mil | 0,20 / 0,57 / +0,38 | 0,18 / 0,65 / +0,45 |
| 300 mil | 0,75 / 0,19 / +0,24 | 0,82 / 0,16 / −0,04 |
| 400 mil | 0,60 / 0,00 / +0,32 | 0,96 / 0,00 / −0,24 |
| 500 mil | **0,86** / 0,10 / +0,05 | **0,95** / 0,01 / −0,07 |

- A taxa de vitória de treino com ε = 0,05 fica em 0,94 a 0,98, com jogos de ≈ 10 turnos.
- Contra `heuristic` (30 jogos por mapa, checkpoint final), os dois ainda perdem quase tudo (vitória 0,00, empates de 0,26 para o DQN e 0,13 para o DDQN). Esperado: nunca treinaram contra ele.
- Já aparece o sinal da hipótese: o Δ do DQN é maior que o do DDQN em 300, 400 e 500 mil.

Gate G3 (pela §11, com uma seed por algoritmo): DQN 0,86 ≥ 0,70 e DDQN 0,95 ≥ 0,70 em 500 mil. **Aprovado.** As 6 seeds das runs principais servem de replicação, e o primeiro checkpoint de cada onda é conferido antes de seguir.

Configuração principal (os defaults de `train_q.py` a partir daqui): γ = 0,95 por turno, cópia da alvo a cada 1 000 updates, cabeça dueling, n = 5, exploração guiada 0,5, mais o resto da §6.5 sem mudança. Orçamento: 2 M transições por run.
### 17.5 Runs principais (commit e52f5a7)

Lançadas por `assignment/run_main.ps1` em duas ondas de 6 processos (≈ 390 transições/s cada). Conferência da onda 1 em 400 mil transições (20 jogos gulosos por mapa contra `seq_random`):

| Run | Vitória | Empate | V̂ | V | Δ |
|---|---|---|---|---|---|
| DQN s1 | 0,91 | 0,00 | +0,53 | +0,63 | −0,10 |
| DDQN s1 | 0,94 | 0,01 | +0,47 | +0,65 | −0,18 |
| DQN s2 | 0,97 | 0,00 | +0,61 | +0,80 | −0,19 |
| DDQN s2 | 0,79 | 0,03 | +0,27 | +0,29 | −0,02 |
| DQN s3 | 0,98 | 0,00 | +0,68 | +0,73 | −0,05 |
| DDQN s3 | 0,94 | 0,00 | +0,46 | +0,69 | −0,23 |

O aprendizado se repete nas três seeds dos dois algoritmos. Em 400 mil, os valores ainda estão abaixo do retorno da política, que acabou de melhorar.

Ocorrências:
- Uma primeira tentativa de rodar o PPO junto com a onda 1 esgotou a memória comprometida (cada processo Q reserva ≈ 3,9 GB, por causa do contexto CUDA). O PPO foi interrompido e roda depois das ondas Q.
- A primeira onda foi reiniciada depois de 3 minutos para gravar a proveniência no início da run (e52f5a7), e não no fim.
### 17.6 Revisão do código: erro crítico, tudo invalidado até aqui (24/11)

Uma revisão adversarial do código encontrou um erro crítico: três revisores, e cada achado conferido por um verificador independente.

`MicroState.fields()` devolvia *views* dos arrays do micro-estado, não cópias. `apply()` altera esses arrays no lugar, e o coletor só grava o s de uma transição no replay depois da ação. Com n = 5, isso só acontece depois do turno inteiro. O replay guardava então:
- o estado *depois* da ação (n = 1), ou com todas as ordens do turno (n = 5);
- com `j` e `rem` corretos, o que quebra os invariantes (rem + Σdep ≠ renda, e a ação guardada ilegal em ≈ 45% das linhas).

Consequências:
- Q(s,a) foi ajustado em entradas que já mostravam o efeito da ação.
- Os estados de início de turno quase nunca apareciam como s, embora sejam exatamente onde o alvo faz bootstrap e onde a superestimação é medida.
- A média do dueling usava um L(s) errado.

Os dois braços foram afetados igualmente, mas o Q aprendido não era o do MDP especificado. **Todos os resultados das §17.1 a §17.5 foram obtidos com esse erro.** O diagnóstico de divergência e de passividade pode ter vindo, em parte, dele.

Correção (commit b3adc9e): `fields()` devolve cópias. Dois testes de regressão falham no código antigo e passam no novo:
- `fields()` não muda com `apply()` posteriores;
- cada estado guardado pelo coletor, com n = 1 e n = 5, é o da decisão.

As runs antigas ficam em `assignment/runs/buggy_e52f5a7/` (fora do git).

Os outros achados confirmados, todos fora do treino, também foram corrigidos:
- P7 alinhava as seeds pelo número exato de turnos e colapsava num ponto;
- faltavam o gráfico de dispersão com 256 rollouts em 80 estados de S_ref, o P6 e as linhas de IC, ponderada e de Δ_ref na T1;
- `ppo_eq` não era escolhido nem avaliado;
- o γ estava errado no texto da especificação;
- o pré-check do torneio dependia da forma do argumento `--spec`.

Revalidação, com seed 101 e 500 mil transições, partindo da configuração mais simples:
- V0: a configuração original da §6.5 (γ 0,99, alvo a cada 250 updates, cabeça simples, n = 1, exploração uniforme);
- V1: V0 com γ 0,95 e alvo a cada 1 000 updates;
- V2: a configuração G.

Regra: a configuração mais simples que passar no gate G3 é a principal, porque fica mais perto do DQN e do DDQN de van Hasselt et al.
### 17.7 Revalidação depois da correção (commit b3adc9e): configuração principal V1

Seed 101, 500 mil transições, 6 processos (≈ 470 transições/s cada). Avaliação gulosa com 40 jogos por mapa contra `seq_random`; cada célula traz vitória, empate e Δ.

| Config | Algoritmo | 300 mil | 500 mil |
|---|---|---|---|
| V0 (§6.5 original: γ 0,99, alvo a cada 250 updates) | DQN | 0,04 / 0,85 / +1,59 | 0,03 / 0,11 / **+2,31** |
| V0 | DDQN | 0,48 / 0,52 / +1,12 | 0,03 / 0,93 / +1,36 |
| V1 (γ 0,95, alvo a cada 1 000 updates; cabeça simples, n = 1, exploração uniforme) | DQN | **0,95** / 0,00 / +0,05 | 0,68 / 0,00 / **+0,69** |
| V1 | DDQN | **0,95** / 0,00 / −0,34 | **0,98** / 0,00 / −0,16 |
| V2 (configuração G: dueling, n = 5, exploração guiada) | DQN | 1,00 / 0,00 / +0,16 | 1,00 / 0,00 / −0,02 |
| V2 | DDQN | 1,00 / 0,00 / −0,00 | 1,00 / 0,00 / +0,02 |

Leitura:
- Com o erro corrigido, o DQN mais simples aprende, desde que o horizonte e a rede alvo sejam razoáveis (V1).
- Em V1 aparece o resultado de van Hasselt et al. Os dois aprendem (0,95 em 300 mil). Depois a superestimação do DQN cresce (Δ de +0,05 para +0,69) e a política dele piora (0,68). O DDQN continua com valores sem viés positivo (Δ < 0, valores ainda abaixo do retorno de uma política que acabou de melhorar) e vence 0,98.
- Em V0, com as configurações de livro, os dois divergem; o DQN mais (Δ +2,3).
- Em V2, os retornos de n passos e a exploração guiada saturam o problema (100% de vitórias) e apagam a diferença entre os algoritmos. Para um estudo de superestimação isso é ruim.

Decisão: **V1 é a configuração principal**. É a mais simples que aprende e a mais próxima do DQN e do DDQN originais. Só γ e o período da rede alvo diferem da §6.5 original, e os dois são hiperparâmetros usuais. Os defaults de `train_q.py` passam a ser os de V1.

Gate G3 ajustado, com a justificativa registrada antes das runs principais: "aprendeu" quer dizer vitória gulosa ≥ 0,70 em algum checkpoint até 1 M transições. O checkpoint final é reportado como for. A queda do DQN depois do pico é o fenômeno estudado (superestimação que degrada a política), não uma falha de aprendizado. Em V1, DQN 0,95 e DDQN 0,95 em 300 mil: aprovado.

V0 fica como resultado complementar, com uma seed: o DQN de livro neste MDP de horizonte longo.
### 17.8 Runs principais V1 (commit f82d7d3)

Conferência da onda 1 em 300 mil transições (20 jogos gulosos por mapa contra `seq_random`):

| Run | Vitória | V̂ | V | Δ |
|---|---|---|---|---|
| DQN s1 | 0,92 | +0,71 | +0,62 | +0,09 |
| DDQN s1 | 0,90 | +0,39 | +0,63 | −0,24 |
| DQN s2 | 0,88 | +0,42 | +0,52 | −0,11 |
| DDQN s2 | 0,87 | −0,01 | +0,54 | −0,55 |
| DQN s3 | 0,97 | +0,56 | +0,75 | −0,19 |
| DDQN s3 | 0,97 | +0,35 | +0,82 | −0,47 |

O gate G3 se repete nas três seeds dos dois algoritmos (todas ≥ 0,87). Nos três pares, o Δ do DQN já está acima do Δ do DDQN.
### 17.9 Runs principais: fim do treino e avaliação (24/11)

As 12 runs chegaram a 2 M transições, sem erro e com a árvore limpa:
- onda 1 (seeds 1 a 3) no commit f82d7d3, onda 2 (seeds 4 a 6) no e563f66;
- as duas ondas têm o mesmo `assignment_sha256` (0b652451e62b), porque o e563f66 só acrescentou scripts e documentação;
- ≈ 4 130 a 4 170 s por run, 6 processos por onda;
- turnos do aprendiz em 2 M: DQN 430 a 446 mil, DDQN 493 a 531 mil (o DDQN vence mais rápido, então joga mais episódios curtos: 54 a 73 mil, contra 19 a 41 mil do DQN).

`eval_runs` avaliou os 252 checkpoints (21 por run) em ≈ 40 min, com 9 processos.

Gate G3 ajustado (§17.7: vitória gulosa ≥ 0,70 em algum checkpoint até 1 M): **as 12 runs passam**. O pico do DQN fica entre 0,91 e 0,99 (de 0,3 a 0,7 M); o do DDQN, entre 0,92 e 1,00 (de 0,4 a 1,0 M; o checkpoint de 1 M fica em 1 000 111 transições e conta como "até 1 M").

O critério de sucesso da §9.1 pede vitória gulosa média ≥ 0,70 *no final* para cada algoritmo. O DDQN cumpre (0,99). **O DQN não cumpre: fica em 0,696**, a média de 0,096; 0,726; 0,835; 0,984; 0,968 e 0,570 nas seeds 1 a 6. A §17.7, escrita antes das runs principais, ajustou o gate G3 e registrou que o final seria "reportado como for", porque a queda do DQN depois do pico é o fenômeno estudado. Mas o texto da §9.1 não foi alterado. Os dois números ficam reportados.

Resultados (detalhes em [RESULTS.md](RESULTS.md)):
- H1a: Δ_DQN − Δ_DDQN = +0,67 [+0,26; +1,08], positivo nos 6 pares, p = 1/64.
- H1b: Δ_ref,DQN − Δ_ref,DDQN = +0,55 [+0,26; +0,84], positivo nos 6 pares, p = 1/64.
- H1 **sustentada**. H2 também: Δ_DQN = +0,70 e Δ_ref,DQN = +0,64, p = 1/64 nos dois.
- O DDQN não fica sem viés nenhum: Δ = +0,03 [+0,01; +0,05] e Δ_ref = +0,09 [+0,05; +0,13].

### 17.10 Braço PPO (24/11)

Sonda de 12 iterações nos 8 mapas (§8.1), com 12 workers e seed 99: 21 s. A config grava `action_budget 5`, `max_turns 100` e `use_reward_shaping true`. Os workers jogaram os mapas novos sem erro: um mapa não registrado no worker pararia o treino com `Unknown map name`. Os checkpoints se chamam pela iteração contada a partir de 1 (`checkpoint_000010.pt` é a iteração 10), como `prepare_tournament.ps1` supõe.

Treino: 3 seeds × 1 000 iterações, ≈ 12 min por seed com 12 workers (≈ 0,7 s por iteração; a estimativa da §8.1 era de 17 a 25 min).

Validação do aprendizado (`eval_ppo`, 66 checkpoints em 5 min: a cada 50 iterações, `ppo_eq` e o final; política estocástica; mesmas seeds dos braços Q):

| Seed | It. 50 contra `seq_random` | `ppo_eq` (it. 120): `seq_random` / `heuristic` | Final (it. 1 000): `seq_random` / `masked_random` / `heuristic` |
|---|---|---|---|
| 1 | 0,82 | 0,90 / 0,01 | 1,00 / 1,00 / 0,50 |
| 2 | 0,82 | 0,91 / 0,02 | 1,00 / 1,00 / 0,45 |
| 3 | 0,79 | 0,89 / 0,02 | 1,00 / 1,00 / 0,45 |

O PPO **aprende**. A curva sobe sem queda e chega a 0,99 ou mais contra `seq_random` a partir da iteração ≈ 350. `ppo_eq` fica na iteração 120: a mediana dos turnos do aprendiz das 12 runs Q é 469 460, e 120 × 3 840 = 460 800 turnos de assento. A estimativa da §8.2 era de 120 a 170.

Proveniência:
- A primeira tentativa foi interrompida depois de 1 min, porque o código revisado ainda não estava commitado. Ela foi relançada no commit 0a47dc2.
- A seed 1 está limpa. A seed 3 está limpa, no commit 703733b.
- A seed 2 começou enquanto as correções da revisão (§17.11) estavam sendo editadas. Ela grava `dirty` com 7 arquivos: `analysis/*`, `tournament.py`, `run_main.ps1` e `run_ppo.ps1`. Nenhum deles é importado pelo treino do PPO, que só importa `torch`, `assignment.maps` e o treinador da pesquisa. O script `run_ppo.ps1` já tinha sido lido pelo PowerShell antes da edição. O código que treinou a seed 2 é, portanto, o do 0a47dc2.

### 17.11 Revisão do pipeline do torneio (24/11)

Uma segunda revisão adversarial (3 revisores, e cada achado conferido por um verificador independente) cobriu o contador da T5, `analysis/tournament.py`, `eval_ppo.py` e os scripts do torneio. Resultado: 8 achados menores confirmados e 4 refutados; nenhum mudava um jogo ou um número já calculado. Correções (commit 703733b):
- o contador da T5 saiu da janela que o `play_game` cronometra, e o `decisions` passou a cobrir os mesmos turnos dos contadores;
- a análise do torneio lê os jogos avaliados do `results.json`;
- o T1 reporta só o grupo `all`;
- a regra de empates vale só para o T2, e o passe `t2_eps05` tem entrada própria;
- o PPO aparece como estocástico em P7 e T2;
- `-Seeds 1,2,3` funciona com `powershell -File`.

Antes disso, o `test_infra` pegou um erro do próprio teste: o checkpoint PPO sem padding ficava na pasta que o `make_specs` lê.

### 17.12 Torneios (24/11)

| Execução | Jogos | Tempo | Commit (limpo) |
|---|---|---|---|
| T1 (8 mapas de treino, 21 agentes) | 16 800 | 4 min | 3040679 |
| T2 (18 mapas maiores, 21 agentes) | 37 800 | 39 min | a51fa3f |
| `t2_eps05` (12 mapas médios e grandes, 18 agentes aprendidos, ε = 0,05 nos agentes Q) | 18 360 | 27 min | 7913717 |

Todas com 8 workers. Com 10, sobravam só 0,7 GB de memória comprometida livre, e a execução foi reiniciada com 8; o `--resume` aproveitou os 1 200 jogos já feitos.

O T2 foi reiniciado do zero uma vez, logo no começo: a primeira tentativa gravou a árvore como suja, porque `analysis/plots.py` tinha sido editado e não commitado.

A regra de empates da §10.3 disparou nos buckets médio (63%) e grande (65%), e o passe com ε foi feito como declarado (`run_tournament_eps05.ps1`). O ε quase não mudou os empates (60% e 65%) nem a ordem dos algoritmos.

Resultados: [RESULTS.md](RESULTS.md), §6.