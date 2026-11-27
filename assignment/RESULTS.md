# Resultados: DQN, Double DQN e PPO no parallel-risk-gym

Este documento reúne os resultados finais do trabalho. O desenho completo, as decisões e o registro da validação estão em [SPEC.md](SPEC.md); os comandos para refazer cada passo estão em [README.md](README.md). Os números vêm de `results/tables/` e as figuras de `results/figures/`, gerados pelos scripts de `analysis/` a partir das runs.

Nomes usados no texto:
- "Tabela T1" e "Tabela T2" são as tabelas de superestimação e de desempenho contra oponentes fixos.
- "Torneio T1" e "torneio T2" são os round robins nos mapas de treino e nos mapas maiores; T3 a T5 são as tabelas de cada torneio.
- Todo IC é de 95%. Entre seeds, é o IC t, com 5 graus de liberdade para 6 seeds. Nos ratings das referências do torneio, é bootstrap; nas pontuações do torneio, é Wilson.

## Resumo

- **Superestimação (H1 e H2 sustentadas).** No fim do treino (2 M transições), o DQN superestima o valor da própria política gulosa em Δ = +0,70 em média (IC t entre as 6 seeds: [+0,29; +1,12]). No Double DQN, Δ = +0,03 ([+0,01; +0,05]). A diferença aparece nas 6 seeds pareadas, tanto nos estados visitados (H1a) quanto nos 240 estados fixos com verdade Monte Carlo (H1b). Nos dois casos, o Wilcoxon exato unilateral dá p = 1/64 ≈ 0,016, o menor p possível com 6 pares.
- **A superestimação acompanha a piora da política**, como na Fig. 3 de van Hasselt et al. (2016).
  - Os dois algoritmos chegam a ≈ 95% de vitórias contra `seq_random` cedo no treino.
  - Depois, a estimativa do DQN sobe até ≈ 1,25, o retorno real da política cai para perto de 0 e a taxa de vitória mediana despenca para ≈ 0,2.
  - O DDQN tem um episódio parecido, porém mais curto, em ≈ 0,7-0,8 M transições: estimativa ≈ 1,1 contra retorno real ≈ 0,4. A partir de ≈ 0,9 M, estimativa e retorno real ficam próximos, e ele termina com 0,99 de vitórias.
- **Desempenho final contra os oponentes fixos.** DDQN: 0,99 de vitórias contra `seq_random`, 1,00 contra `masked_random` e 0,30 contra o `heuristic`, que nunca viu no treino. DQN: 0,70; 0,76; 0,05. O DQN varia muito entre seeds: de 0,10 a 0,98 contra `seq_random`.
- **PPO.** Treinado por self-play, aprende devagar e sem quedas. Com a mesma experiência dos agentes Q (`ppo_eq`), vence 0,90 contra `seq_random` e 0,01 contra o `heuristic`. Com ≈ 8 vezes mais (`ppo_final`), vence 1,00 e 0,46.
- **Torneio T1 (mapas de treino).** Com a mesma experiência, a ordem é DDQN (+874 Elo) > PPO eq (+559) > DQN (+419). O DDQN fica acima do DQN em todas as 6 seeds (diferença pareada +455 [+73; +837]). O PPO final (+1 046) e o `heuristic` (+1 071) ficam no topo.
- **Torneio T2 (mapas maiores, nunca vistos no treino).**
  - No T2 inteiro, a diferença de rating DDQN − DQN é +96 [−50; +242], positiva em 4 de 6 seeds: não significativa.
  - Por tamanho de mapa (análise exploratória, H4), a vantagem do DDQN só fica clara nos mapas de 8 a 12 territórios: +266 [+48; +484], 6/6 seeds.
  - Nos mapas de 16 a 30, os agentes Q ficam perto dos aleatórios, e a maioria dos jogos entre agentes aprendidos empata. O PPO se transfere melhor.
  - O `heuristic` vence 2 159 dos 2 160 jogos contra os agentes aprendidos nesses mapas.
  - O passe pré-declarado com ε = 0,05 não muda esse quadro.

## 1. O que foi feito

| Item | Escolha |
|---|---|
| Ambiente | parallel-risk-gym, turnos simultâneos, K = 5 ordens por turno, limite de 100 turnos |
| Formulação Q | MDP de micro-passos: em cada micro-passo a rede escolhe uma ordem completa (origem, destino, faixa de tropas) ou STOP, dado o que já escolheu no turno (SPEC §4). **Uma transição é uma decisão de micro-passo**: 2 M transições dão 0,43 a 0,53 M turnos jogados pelo aprendiz |
| Rede | tronco GCN do PPO da pesquisa (3 camadas × 128) com cabeças por ordem sensíveis à contagem de tropas (SPEC §5) |
| Mapas de treino | 5 mapas novos de 3 a 5 territórios e os 3 existentes de 6 (SPEC §3.2) |
| Oponente de treino de DQN/DDQN | `seq_random`, aleatório uniforme sobre as ações sequenciais legais (STOP incluído). Com ele, o problema é um MDP estacionário, com valores verdadeiros bem definidos |
| Oponentes de avaliação | `seq_random`. `masked_random`: o agente aleatório da pesquisa, com K = 5 ordens independentes, máscaras do início do turno e no máximo 20 tropas; é a âncora do torneio, com rating 0. `heuristic`: regra determinística da SPEC §7 (deploy de toda a renda no nó de fronteira mais forte, ataques com todas as tropas que capturam, transferências do interior para a frente) |
| Configuração principal (V1) | γ = 0,95 por turno (1 dentro do turno), rede alvo copiada a cada 1 000 updates, n = 1, exploração ε-greedy uniforme (1 → 0,05 em 300 mil transições), Adam 1e-4, Huber, batch 256, replay 500 mil, 2 M transições por run (SPEC §6.5, §17.7) |
| Única diferença entre DQN e DDQN | o alvo: `y = r + γ max_a Q_alvo(s', a)` contra `y = r + γ Q_alvo(s', argmax_a Q_online(s', a))`. Os dois alvos são calculados em todo batch nos dois braços; só a escolha de qual entra na perda muda |
| Seeds | 6 pareadas por algoritmo Q; 3 para o PPO |
| PPO | o treinador da pesquisa sem mudanças (self-play, γ = 0,99 por turno), 1 000 iterações nos mesmos 8 mapas (SPEC §8). O PPO conta experiência em **turnos de assento**: um turno jogado por um dos dois assentos. No self-play, cada passo do ambiente dá dois, então uma iteração = 1 920 passos × 2 = 3 840 turnos de assento. Duas versões entram na comparação: `ppo_final` (iteração 1 000, ≈ 3,84 M turnos de assento) e `ppo_eq` (iteração 120, 0,46 M, perto da mediana de 0,47 M turnos do aprendiz dos agentes Q em 2 M transições). O PPO joga de forma estocástica, como nos torneios da pesquisa |

Medida de superestimação (SPEC §9.1):
- Em cada checkpoint, a política gulosa joga 100 partidas por mapa contra `seq_random`.
- Em cada mapa m, nos estados de início de turno do aprendiz, `V̂_m` é a média de `max_a Q(s, a)` e `V_m` é a média do retorno descontado realmente obtido a partir dali (`G_t`).
- `V̂`, `V` e `Δ = V̂ − V` são médias simples dos 8 mapas, em que cada mapa pesa igual. A média ponderada pelo número de estados é a coluna de sensibilidade da Tabela T1.
- Como controle sem diferença de distribuição de estados, `Δ_ref` usa um conjunto fixo de 240 estados (`S_ref`), gerado uma vez, sem depender de nenhuma rede. A verdade ali é estimada por 64 rollouts Monte Carlo da política gulosa a partir de cada estado.

## 2. Validação do aprendizado

A validação está registrada na SPEC §17. Dois pontos importam para ler os resultados:

1. **Um erro de código invalidou as primeiras validações e a primeira tentativa de runs principais** (SPEC §17.5, §17.6). `MicroState.fields()` devolvia views em vez de cópias, e o replay guardava o estado *depois* da ação. A primeira onda de runs principais foi interrompida e descartada (`runs/buggy_e52f5a7/`): configuração G, com dueling, n = 5 e exploração guiada, commit e52f5a7, DQN e DDQN nas seeds 1 a 3. O erro foi corrigido no commit b3adc9e, e tudo foi validado de novo a partir da configuração mais simples. As runs principais relatadas aqui (V1, commit f82d7d3) começaram do zero.
2. **Configuração escolhida (V1, SPEC §17.7): a mais simples que aprende.** A configuração de livro (γ = 0,99, alvo a cada 250 updates) diverge nos dois algoritmos neste MDP, cujo horizonte efetivo em decisões é ≈ 5 vezes o usual. Com γ = 0,95 por turno (≈ 0,99 por decisão) e alvo a cada 1 000 updates, os dois aprendem.

Critério "aprendeu" (gate G3 da SPEC §11, ajustado na §17.7 antes das runs principais): vitória gulosa ≥ 0,70 contra `seq_random` em algum checkpoint até 1 M transições. As 12 runs passam:

| Run | Pico até 1 M | Final (2 M) | Δ final | Δ_ref final |
|---|---|---|---|---|
| DQN s1 | 0,99 (0,7 M) | 0,10 | +1,39 | +1,10 |
| DQN s2 | 0,91 (0,4 M) | 0,73 | +0,74 | +0,66 |
| DQN s3 | 0,96 (0,3 M) | 0,84 | +0,73 | +0,78 |
| DQN s4 | 0,99 (0,4 M) | 0,98 | +0,29 | +0,32 |
| DQN s5 | 0,98 (0,4 M) | 0,97 | +0,34 | +0,43 |
| DQN s6 | 0,98 (0,4 M) | 0,57 | +0,73 | +0,54 |
| DDQN s1 | 0,99 (0,6 M) | 0,99 | +0,02 | +0,08 |
| DDQN s2 | 0,92 (0,4 M) | 0,98 | +0,01 | +0,07 |
| DDQN s3 | 0,99 (0,6 M) | 0,99 | +0,05 | +0,08 |
| DDQN s4 | 0,99 (1,0 M) | 0,99 | +0,02 | +0,05 |
| DDQN s5 | 1,00 (0,7 M) | 0,99 | +0,02 | +0,09 |
| DDQN s6 | 0,99 (0,6 M) | 0,98 | +0,07 | +0,16 |

(Vitória gulosa média sobre os 8 mapas, 100 jogos por mapa contra `seq_random`.)

O critério de sucesso da SPEC §9.1 pede vitória média ≥ 0,70 no checkpoint *final*. O DDQN cumpre (0,99). **O DQN não cumpre: fica em 0,696.** A §17.7, escrita antes das runs principais, ajustou o gate G3 para o critério de cima e registrou que o checkpoint final seria "reportado como for", porque a queda do DQN depois do pico é justamente o fenômeno estudado. O texto da §9.1, porém, não foi alterado. Pela redação dele, o DQN fica abaixo do critério.

PPO (SPEC §17.10): as 3 seeds aprendem. Contra `seq_random`, a vitória sobe de ≈ 0,80 na iteração 50 para 0,89-0,91 na iteração 120 (`ppo_eq`) e para 1,00 na iteração 1 000, sem queda no caminho.

## 3. Superestimação

![P1](results/figures/P1_value_estimates.png)

**P1** é o análogo da Fig. 3 de van Hasselt et al. As linhas cheias são as estimativas `V̂`; as tracejadas, o retorno real `V` da política gulosa. Cada curva é a mediana das 6 seeds, com faixa mínimo-máximo. Leitura:
- **No início (0 e 0,1 M transições),** com a rede quase sem treino, as estimativas ficam bem acima do retorno real, que ainda é negativo (Δ mediano de +0,89 em 0 M).
- **De ≈ 0,2 a 0,4 M,** os retornos reais dos dois algoritmos sobem juntos, e as estimativas ficam abaixo ou perto deles: os valores ainda acompanham uma política que acabou de melhorar. No DDQN, isso vai até ≈ 0,6 M. Em 0,5 M, a estimativa do DQN já fica ≈ 0,36 acima do retorno real.
- **Entre 0,5 e 0,8 M,** a estimativa do DQN passa de 1 e fica em ≈ 1,2-1,3 até ≈ 1,2 M. No mesmo período, o retorno real da política do DQN (mediana das seeds) cai para perto de 0 em 7 dos 8 mapas; em `a_line_4`, para ≈ 0,1-0,5. Depois a estimativa só desce devagar, e o retorno real se recupera em parte no fim.
- **O DDQN tem um episódio parecido, mais curto,** em ≈ 0,7-0,8 M: o retorno real cai, e a estimativa sobe até ≈ 1,1. A partir de ≈ 0,9 M, estimativa e retorno real ficam juntos em ≈ 0,9 até o fim.

![P2](results/figures/P2_overestimation.png)

**P2** mostra Δ ao longo do treino. O Δ mediano do DQN fica entre +0,7 e +1,2 de 0,6 M a 1,8 M, cai para +0,44 em 1,9 M e volta a +0,73 no checkpoint final. A faixa entre seeds é larga: em 12 dos 15 checkpoints desse período, a seed mais baixa fica entre +0,2 e +0,4. O Δ do DDQN fica perto de 0 a partir de 0,9 M, com o pico transitório em 0,8 M.

**Tabela T1: checkpoint final** (média de 6 seeds, IC t de 95% entre seeds):

| | `V̂` (média de max Q) | `V` (retorno real) | Δ (estados visitados) | Δ ponderado por estados | Δ_ref (240 estados fixos) | Vitória contra `seq_random` |
|---|---|---|---|---|---|---|
| DQN | +0,97 [+0,83; +1,11] | +0,27 [−0,25; +0,78] | **+0,70** [+0,29; +1,12] | +0,78 [+0,38; +1,18] | **+0,64** [+0,35; +0,93] | 0,70 |
| DDQN | +0,93 [+0,91; +0,95] | +0,90 [+0,88; +0,92] | **+0,03** [+0,01; +0,05] | +0,03 [+0,01; +0,05] | **+0,09** [+0,05; +0,13] | 0,99 |

O DQN superestima em todos os 8 mapas, com Δ por mapa de +0,46 a +0,96; o DDQN fica entre +0,01 e +0,07. A tabela por mapa está em `results/tables/tables.md`.

**Testes das hipóteses** (pareados por seed; Wilcoxon exato unilateral sobre os 2⁶ padrões de sinais):

| Hipótese | Estatística | Média [IC t de 95% entre seeds] | Pares positivos | p |
|---|---|---|---|---|
| H1a | Δ_DQN − Δ_DDQN, estados visitados | +0,67 [+0,26; +1,08] | 6/6 | 0,016 |
| H1b | Δ_ref,DQN − Δ_ref,DDQN, estados fixos | +0,55 [+0,26; +0,84] | 6/6 | 0,016 |
| H2 | Δ_DQN > 0 (visitados / fixos) | +0,70 / +0,64 | 6/6 / 6/6 | 0,016 / 0,016 |

Pela regra fixada antes das runs (SPEC §9.1), H1 é **sustentada**: H1a e H1b têm p ≤ 0,05.

O DDQN não é perfeitamente sem viés: o seu Δ final é pequeno, mas o IC fica acima de zero (+0,03 nos estados visitados, +0,09 nos fixos). Van Hasselt et al. também mostram o DDQN reduzindo, e não eliminando, a superestimação.

![P3](results/figures/P3_heldout.png)

**P3** usa os estados fixos.
- **À esquerda:** a média de max Q e a do valor Monte Carlo em 0,5, 1 e 2 M transições. A estimativa do DQN fica bem acima da sua verdade em 1 M e em 2 M; a do DDQN, pouco acima.
- **À direita:** cada ponto é um estado (80 estados com 256 rollouts cada, × 6 seeds). No DQN, quase todos ficam acima da diagonal, e os estados que a política real perde (valor Monte Carlo negativo) aparecem com max Q entre ≈ 0 e ≈ 1,1. No DDQN, os pontos seguem a diagonal, e o desvio maior está nos estados perdedores.

## 4. Diagnósticos

![P4](results/figures/P4_target_diagnostics.png)

**P4: o viés por passo é pequeno; o que pesa é o acúmulo.**
- Nos batches de treino, a diferença média `y_DQN − y_DDQN` fica em ≈ 0,003 a 0,02 depois do início, com a mesma ordem de grandeza nos dois braços. Vai de ≈ 0,01-0,016 entre 0,2 e 0,5 M a ≈ 0,004-0,007 entre 1,5 e 2 M.
- No DQN, porém, esse alvo entra de novo no próximo alvo, e o viés se acumula ao longo da cadeia de bootstraps. Com γ = 0,95 por turno e até 5 decisões por turno, o horizonte efetivo é ≈ 100 decisões. Então 100 × ≈ 0,005-0,007 ≈ 0,5-0,7, a mesma ordem de grandeza do Δ final do DQN. É uma conta de ordem de grandeza, não um modelo do processo.
- As redes online e alvo discordam do argmax em s' em ≈ 50% a 85% das linhas do batch no DQN e em ≈ 30% a 65% no DDQN, depois do início. As diferenças entre as melhores ações são pequenas perto do erro das redes.

![P5](results/figures/P5_by_microstep.png)

**P5:** dentro do turno, Δ quase não muda com o micro-passo j. Na mediana das seeds, o DQN vai de +0,83 em j = 0 para +0,79 em j = 4; o DDQN, de +0,04 para +0,02. Só entram turnos que chegam a j = 4.

![P6](results/figures/P6_by_action_count.png)

**P6:** dentro de cada mapa, a superestimação do DQN tende a *cair* quando o número de ações legais |L(s)| cresce. A regressão de `max Q − G` em `log |L(s)|`, com efeito fixo de mapa, dá inclinação negativa em 5 de 6 seeds do DQN e em 6 de 6 do DDQN.

Isso contraria a intuição de que mais ações dão mais viés do max. A análise, porém, é descritiva e confundida: |L(s)| cresce com o número de tropas e territórios, ou seja, nos estados mais perto da vitória, onde o retorno real é alto e bem aprendido.

## 5. Desempenho contra oponentes fixos

![P7](results/figures/P7_win_rate.png)

**P7** mostra a taxa de vitória ao longo do treino. O eixo x está em turnos do aprendiz (escala log), para comparar os três algoritmos pela experiência.
- O DQN chega a ≈ 0,98 com ≈ 0,1 M turnos, cai para ≈ 0,2 entre 0,2 e 0,35 M e volta a subir no fim, com grande variação entre seeds.
- O DDQN tem uma queda breve (≈ 0,8 em ≈ 0,2 M) e depois fica em ≈ 0,99.
- O PPO sobe devagar e sem quedas até 1,00, mas precisa de muito mais experiência.

**Tabela T2: checkpoint final contra os oponentes fixos** (média das seeds e dos 8 mapas de treino):

| Algoritmo | Oponente | Vitória | Empate | Derrota | Duração (turnos) | Ordens rejeitadas |
|---|---|---|---|---|---|---|
| DQN | `seq_random` | 0,70 | 0,03 | 0,27 | 24,3 | 0,055 |
| DQN | `masked_random` | 0,76 | 0,07 | 0,17 | 27,1 | 0,055 |
| DQN | `heuristic` | 0,05 | 0,00 | 0,95 | 10,6 | 0,162 |
| DDQN | `seq_random` | 0,99 | 0,00 | 0,01 | 6,1 | 0,069 |
| DDQN | `masked_random` | 1,00 | 0,00 | 0,00 | 5,2 | 0,080 |
| DDQN | `heuristic` | 0,30 | 0,02 | 0,68 | 12,7 | 0,129 |
| PPO eq (it. 120) | `seq_random` | 0,90 | 0,01 | 0,09 | 19,6 | 0,485 |
| PPO eq (it. 120) | `masked_random` | 1,00 | 0,00 | 0,00 | 13,4 | 0,458 |
| PPO eq (it. 120) | `heuristic` | 0,01 | 0,00 | 0,98 | 10,1 | 0,575 |
| PPO final (it. 1 000) | `seq_random` | 1,00 | 0,00 | 0,00 | 6,3 | 0,546 |
| PPO final (it. 1 000) | `masked_random` | 1,00 | 0,00 | 0,00 | 5,7 | 0,544 |
| PPO final (it. 1 000) | `heuristic` | 0,46 | 0,01 | 0,53 | 16,3 | 0,593 |

DQN e DDQN jogam de forma gulosa; o PPO, de forma estocástica.

- **H3 (bilateral).** A diferença de vitória DDQN − DQN contra `seq_random` no final é +0,29 [−0,06; +0,64]. O DDQN vence mais em 6 de 6 pares, mas o IC cruza zero por causa da variação do DQN entre seeds (de 0,10 a 0,98).
- **Duração.** O DDQN vence em ≈ 6 turnos; o DQN leva ≈ 24, e as suas partidas mais longas são as das seeds em que a política piorou.
- **DDQN contra PPO com a mesma experiência (`ppo_eq`).** O DDQN supera o PPO: 0,99 contra 0,90 diante do `seq_random` e 0,30 contra 0,01 diante do `heuristic`. Contra `masked_random`, os dois vencem quase todos os jogos: o DDQN perde 3 de 1 200 e o PPO empata 1 de 600, ou seja, 0,998 de vitórias cada.
- **Quando o PPO alcança o DDQN.** Contra o `seq_random`, por volta da iteração 350: 0,99 com ≈ 1,3 M turnos de assento, ≈ 3 vezes a experiência de `ppo_eq` (P7). Com ≈ 8 vezes mais experiência (`ppo_final`), vence 1,00 contra o `seq_random` e supera o DDQN também contra o `heuristic` (0,46 contra 0,30). Os checkpoints intermediários do PPO não foram avaliados contra o `heuristic`, então não se sabe em que ponto ele passa o DDQN ali.
- **A comparação não é limpa.** O PPO treina por self-play, e os agentes Q contra `seq_random`, que é também o oponente desta tabela (SPEC §8.4).
- **Ordens rejeitadas do PPO: ≈ 50%.** Ele escolhe as K ordens do turno de uma vez, com máscaras do início do turno, e várias ordens disputam as mesmas tropas; na pesquisa, a taxa era de 43% a 62%. Os agentes Q escolhem uma ordem por vez, com máscaras que descontam o que já foi gasto no turno.
- **Ordens rejeitadas dos agentes Q: 5% a 16%.** Não são máscaras erradas. Com turnos simultâneos, uma ordem pode perder a origem ou o alvo para uma ordem do oponente executada antes dela no sorteio. Contra um oponente passivo, a única rejeição possível é o ataque a um alvo que o próprio agente já capturou no turno (teste em `tests/test_seqmdp.py`).

## 6. Torneios

Round robin com 21 agentes (SPEC §10):
- os 12 agentes Q no checkpoint final, gulosos;
- `ppo_final` e `ppo_eq` das 3 seeds, estocásticos;
- `heuristic`, `seq_random` e `masked_random`.

São 210 pares e 10 jogos por par e por mapa, com assentos alternados. Os ratings são Bradley-Terry em unidades Elo, com `masked_random` = 0. A recompensa do torneio é só o resultado, sem shaping. **Pontuação** = vitórias + ½ empates, por jogo (T4).

### 6.1 Torneio T1: os 8 mapas de treino (16 800 jogos)

**T3: ratings**

| Agente | Rating [IC 95%] | Por seed |
|---|---|---|
| heuristic | +1 071 [+1 038; +1 109] (bootstrap) | |
| PPO final | +1 046 [+1 003; +1 088] | +1 064, +1 031, +1 042 |
| **Double DQN** | **+874** [+848; +901] | +893, +893, +846, +905, +852, +857 |
| PPO eq | +559 [+532; +585] | +550, +556, +571 |
| **DQN** | **+419** [+44; +795] | −172, +373, +580, +760, +749, +225 |
| seq_random | +183 [+148; +224] (bootstrap) | |
| masked_random | 0 (âncora) | |

Para os agentes aprendidos, o IC é t entre seeds; para as referências, bootstrap.

H3 no torneio: o rating DDQN − DQN, pareado por seed, é **+455** [+73; +837], positivo nos 6 pares (de +103 a +1 065).
- O DDQN é também muito mais estável entre seeds: os 6 ratings ficam entre +846 e +905, e os do DQN vão de −172 a +760.
- O DQN s1, cuja política colapsou no fim do treino (§2), fica abaixo do `masked_random`.

**T4: pontuação algoritmo contra algoritmo** (linha contra coluna; os ICs de Wilson estão em `results/tables/tournament.md`):

| | DQN | DDQN | PPO eq | PPO final | heuristic | seq_random | masked_random |
|---|---|---|---|---|---|---|---|
| DQN | — | 0,14 | 0,42 | 0,07 | 0,05 | 0,71 | 0,80 |
| DDQN | 0,86 | — | 0,85 | 0,26 | 0,26 | 0,99 | 1,00 |
| PPO eq | 0,58 | 0,15 | — | 0,05 | 0,01 | 0,90 | 1,00 |
| PPO final | 0,93 | 0,74 | 0,95 | — | 0,47 | 1,00 | 1,00 |

Entre agentes aprendidos, 3% dos jogos empatam, e a duração média é de 15,9 turnos.

Leitura do torneio T1:
- Com a mesma experiência, a ordem é DDQN > PPO eq > DQN. O DDQN pontua 0,85 contra o `ppo_eq` e 0,86 contra o DQN.
- O PPO final, com ≈ 8 vezes mais experiência e treinado contra si mesmo, supera o DDQN (0,74) e fica quase igual ao `heuristic` (0,47). O DDQN, treinado só contra `seq_random`, pontua 0,26 contra os dois.

**T5: ordens** (todos os turnos menos o último de cada jogo):

| Agente | Ordens por turno | Ordens rejeitadas | Tropas por ordem de movimento |
|---|---|---|---|
| DQN | 4,08 | 5,5% | 13,8 |
| DDQN | 3,13 | 7,1% | 7,9 |
| PPO eq | 5,00 | 50,0% | 7,2 |
| PPO final | 5,00 | 54,9% | 9,6 |
| heuristic | 1,71 | 3,1% | 16,6 |
| seq_random | 3,69 | 8,2% | 4,6 |
| masked_random | 5,00 | 34,5% | 3,5 |

- O PPO sempre usa as 5 ordens, e metade delas é rejeitada.
- Os agentes Q param antes (STOP) e têm poucas rejeições.
- O `heuristic`, o agente mais forte, usa menos de 2 ordens por turno e concentra as tropas.

### 6.2 Torneio T2: os 18 mapas maiores, nunca vistos no treino (37 800 jogos)

![P8](results/figures/P8_tournament_ratings.png)

Os buckets de tamanho são os do round_robin, e o rótulo "small (6-12)" é o nome dele. No torneio T2, os mapas pequenos têm de 8 a 12 territórios, os médios de 16 a 22 e os grandes de 28 a 30 (SPEC §3.2). As redes treinaram com no máximo 3 regiões e jogam aqui com até 5, pelo padding de regiões.

**T3: ratings** (agentes aprendidos: média das seeds [IC t]):

| Agente | Todos | Pequenos (8-12) | Médios (16-22) | Grandes (28-30) |
|---|---|---|---|---|
| heuristic | +1 046 | +1 042 | +1 039 | +860 |
| PPO final | +381 [+180; +582] | +557 [+446; +668] | +321 [+68; +575] | +317 [+48; +586] |
| PPO eq | +176 [+127; +224] | +240 [+183; +296] | +168 [+125; +212] | +138 [+79; +197] |
| **Double DQN** | **+165** [+90; +240] | **+427** [+318; +536] | **+67** [−4; +139] | **+54** [+3; +105] |
| **DQN** | **+69** [−11; +149] | **+161** [+38; +283] | **+34** [−31; +99] | **+46** [−38; +130] |
| seq_random | +59 | +132 | +46 | +7 |
| masked_random | 0 | 0 | 0 | 0 |

H3 no torneio T2 (rating DDQN − DQN, pareado por seed). O T2 inteiro é o teste de H3; a divisão por bucket é exploratória (H4).

| Bucket | Diferença [IC t] | Pares positivos |
|---|---|---|
| todos | +96 [−50; +242] | 4/6 |
| pequenos | **+266** [+48; +484] | 6/6 |
| médios | +33 [−94; +161] | 4/6 |
| grandes | +8 [−114; +131] | 4/6 |

Empates entre agentes aprendidos: 28% nos mapas pequenos (43 turnos em média), 63% nos médios (77 turnos) e 65% nos grandes (81 turnos).

Leitura do torneio T2 (H4, exploratória):
- **Mapas pequenos (8 a 12 territórios):** a ordem do torneio T1 se mantém: PPO final ≳ DDQN > PPO eq > DQN. O DDQN pontua 0,78 contra o DQN e 0,77 contra o `ppo_eq`.
- **Mapas médios e grandes:**
  - Os agentes Q ficam perto dos agentes aleatórios. Os ratings deles (+34 a +67) são da ordem do `seq_random` (+46 e +7).
  - O DDQN deixa de se distinguir do DQN (pontuação 0,52 e 0,51).
  - A maioria dos jogos entre agentes aprendidos termina empatada no limite de 100 turnos.
  - O PPO generaliza melhor: com a mesma experiência, o `ppo_eq` pontua 0,59 contra o DDQN nos médios e nos grandes.
- **O `heuristic` domina o torneio T2.** Contra cada algoritmo aprendido (DQN, DDQN, PPO eq e PPO final; T4), pontua de 0,96 a 1,00 em todos os buckets. Contra agentes individuais, o mínimo é 0,91 (`ddqn_s4`, nos mapas pequenos), seguido de 0,92 (`ppo_s1`); nos médios o mínimo é 0,99, e nos grandes, 1,00. Nenhum dos três algoritmos, treinado em mapas de 3 a 6 territórios, aprendeu uma estratégia que escale para 16 a 30.

**T5 no torneio T2:**
- Os agentes Q usam ≈ 4,4 a 4,7 ordens por turno, com 1% a 3% de rejeições e ≈ 15 a 27 tropas por ordem de movimento.
- O PPO usa sempre 5, com 28% a 39% de rejeições e ≈ 6 a 12 tropas por ordem de movimento.

### 6.3 Passe com ε = 0,05 (regra de empates da SPEC §10.3)

A regra, fixada antes do torneio, disparou nos buckets médio (63% de empates entre agentes aprendidos) e grande (65%). Os 18 agentes aprendidos jogaram de novo os 12 mapas desses buckets, com ε = 0,05 nos agentes Q: 153 pares × 12 mapas × 10 jogos = 18 360 jogos. Sem `masked_random` no elenco, os ratings têm média 0.

| Agente | Rating, todos [IC t] | Médios | Grandes |
|---|---|---|---|
| PPO final | +209 [−35; +453] | +208 | +208 |
| PPO eq | +43 [+3; +83] | +49 | +23 |
| Double DQN | −45 [−120; +30] | −42 | −52 |
| DQN | −81 [−159; −3] | −87 | −63 |

- **Os empates quase não mudam:** 60% nos médios e 65% nos grandes. Logo, os empates não vêm de políticas gulosas presas em ciclos.
  - Eles se concentram nos jogos entre agentes Q (81% de empates nos médios, 84% nos grandes) e nos de `ppo_eq` contra `ppo_eq` (93% e 98%).
  - O `ppo_final`, ao contrário, termina boa parte dos jogos: contra os outros algoritmos aprendidos, vence de 51% a 66%, empata de 33% a 49% e perde no máximo 5%.
- **A ordem fica igual à do torneio T2 guloso:** PPO final > PPO eq > DDQN ≈ DQN. O DDQN − DQN pareado é +36 [−107; +180], positivo em 4 de 6 pares.

## 7. Limitações

- **Um único oponente de treino.** DQN e DDQN treinam contra `seq_random`; o PPO treina por self-play (SPEC §8.4). As medidas de superestimação usam o mesmo oponente do treino. Isso deixa o problema estacionário e a verdade bem definida, mas os agentes Q nunca viram um oponente forte: contra o `heuristic`, o DDQN vence 30% e o DQN 5%.
- **Configuração escolhida na validação.** γ = 0,95 e a cópia da alvo a cada 1 000 updates foram escolhidos numa validação com uma seed (101), separada das seeds 1 a 6 das runs principais. A configuração de livro (V0) diverge nos dois algoritmos; isso fica como resultado complementar com uma seed (SPEC §17.7).
- **Seis seeds.** O menor p possível do Wilcoxon exato com 6 pares é 1/64. Os ICs t sobre 6 seeds são largos quando o DQN varia muito entre seeds.
- **Recompensa com shaping.** A verdade de referência usa a mesma recompensa do treino, então Δ continua exato, mas os valores não são probabilidades de vitória. A recompensa é +0,05 / −0,05 pela variação líquida de territórios no turno, +1 na vitória, −1 na derrota e 0 no limite de 100 turnos.
- **P6 é descritivo** e confundido pelo valor do estado (§4).
- **Generalização.** Os três algoritmos treinaram em mapas de 3 a 6 territórios, e as redes veem as regiões extras dos mapas maiores só pelo padding com zeros. O torneio T2 mede o quanto cada política se transfere, não o quanto cada algoritmo aprenderia nesses mapas.
- **PPO contra agentes Q.** Os braços diferem em mais do que o algoritmo (SPEC §8.4):
  - oponente de treino: self-play contra `seq_random`;
  - formulação das ações: K slots independentes contra micro-passos;
  - desconto: γ = 0,99 contra 0,95 por turno;
  - teto de tropas: no máximo 19 por ordem no PPO, sem teto nos agentes Q;
  - limite de turnos: bootstrap contra terminal;
  - política em teste: estocástica contra gulosa.

  O `ppo_eq` iguala a experiência, não o resto.

## 8. Arquivos e reprodução

Versionado em `results/`:

| Caminho | Conteúdo |
|---|---|
| `tables/tables.md`, `tables.json` | Tabela T1 e os testes de H1 a H3 (nos dois arquivos); Tabela T2 só no `tables.md` |
| `tables/tournament.md`, `tournament.json` | T3 a T5, H3 no torneio e a regra de empates, para os torneios T1 e T2 e o passe com ε |
| `figures/` | P1 a P8 (PNG e PDF) e `P6_slopes.json` |
| `ppo_eval.json` | avaliação dos checkpoints PPO (a cada 50 iterações, `ppo_eq` e o final) e a escolha do `ppo_eq` |
| `models/` | os checkpoints do torneio: os 12 `final.pt` Q, com R = 3 (o padding para R = 5 é feito na carga), e os 6 PPO (`ppo_final` e `ppo_eq` das 3 seeds), já com padding para R = 5 |
| `tournament/` | as specs do torneio (com os SHA-256), mais os `ratings.csv`, `pairwise.csv` e figuras de cada round robin |
| `runs_light/` | de cada run Q: config, `results.json`, log de treino e a avaliação de cada checkpoint |
| `ppo_runs/` | o `results.json` de cada run PPO (proveniência) |
| `validation/` | o estudo de configuração da SPEC §17.7 (V0, V1, V2; seed 101; 500 mil transições): config, log de treino e `results.json` de cada run, e a avaliação gulosa em 300 mil e 500 mil (`eval.json`) |
| `logs/` | as saídas da avaliação e dos testes (58 testes passam) |

As saídas grandes ficam em `runs/`, fora do git:
- os checkpoints intermediários;
- os registros por decisão (`.dec.npy`), de que P5 e P6 precisam;
- o `results.json` completo de cada torneio.

`analysis.tables` e `analysis.plots` também rodam sobre `results/runs_light/*`; só P5 e P6 saem vazios sem os `.dec.npy`. Os comandos de cada passo estão no [README.md](README.md).
