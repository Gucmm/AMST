# Experimentos: hepatite A, modelos com redes entre UFs (versão 9)

Protocolo rolling origin (17 origens, 2015-06 a 2023-06; horizontes h = 1, 3, 6), comparando modelos com e sem
rede. As redes inferidas são **probabilísticas**: cada aresta é um sorteio Bernoulli com probabilidade
P = peso^γ. Não há limite no número de arestas; a densidade é consequência de γ e dos pesos.

## Como rodar

    pip install -r requirements.txt
    python testes/test_vazamento.py        # 18 testes
    python run_experimentos.py             # protocolo principal (com LightGBM)
    python run_limiares.py                 # varredura de γ e redes paramétricas (hib2)
    python verificar_densidade.py          # densidade por γ nos 50 cortes (sem filtro)
    python run_tudo.py                     # tudo, na ordem; saída em resultados/
    python run_tudo.py --smoke             # painel sintético minúsculo, só para checar execução

Colab: `pipeline_colab_v12.ipynb` com o zip deste projeto no painel de arquivos.

## Redes inferidas (probabilísticas)

| Rede | Peso w (em [0, 1]) | Dirigida | Sorteio |
|---|---|---|---|
| `var`, `var0` | \|coeficiente\| do VAR / máximo | sim | Bernoulli(w^γ) |
| `te_g{γ}` | 1 − q-valor BH do p-valor por permutação da TE | sim | Bernoulli(w^γ) |
| `sim_g{γ}` | max(correlação dos resíduos, 0) | não | Bernoulli(w^γ) |
| `comunidade` | correlação dentro da comunidade Louvain | não | Bernoulli(w^γ) |

O parâmetro **γ** (`config.GAMA_PRINCIPAL`, grade `config.GAMAS` = 0,5; 1; 2; 4) é o controle da densidade.
Por que o peso da TE é 1 − q e não 1 − p: sob a hipótese nula os p-valores são uniformes, então 1 − p daria peso
médio de 0,5 aos pares sem nenhuma relação. Com 1 − q, pares sem evidência ficam perto de zero.

Sementes: cada realização usa um gerador derivado de (semente-mestra 42, origem, tipo da rede), por
`hepaexp/sementes.py`. Com a mesma semente, γ maior gera rede contida na de γ menor. Mudar uma origem ou uma rede
muda só o seu sorteio.

## Redes paramétricas (sem incidência)

| Rede | Probabilidade | Parâmetro |
|---|---|---|
| `bloco_in{p}` | mesma região do IBGE **ou** fronteira: p; ambas: 1 − (1 − p)²; demais pares: 0,10 | p ∈ {0,3; 0,4; 0,5} |
| `pop_c{c}` | p_ij = min(1, c · s_i · s_j), s = população / maior população (Censo 2022) | c ∈ {4; 8; 16} |
| `comb_in{p}` | 1 − (1 − p_pop)(1 − p_bloco), com c = 8 no populacional | p ∈ {0,3; 0,4} |
| `regional`, `geo` | controles fixos: mesma região do IBGE; fronteira terrestre | — |

As paramétricas usam uma realização com semente fixa (42), e os números aleatórios são os mesmos para todas.

## Reprodutibilidade

- `fixar_sementes()` é chamado no início de cada script (random e numpy legado).
- Todo sorteio usa `gerador(*chaves)`, com chaves estáveis (crc32), não a ordem de execução.
- LightGBM com `deterministic=True` e `force_col_wise=True`.
- `run_tudo.py` define `PYTHONHASHSEED=0` para os processos filhos. Em notebooks, a variável só vale se definida
  antes do interpretador iniciar; os resultados não dependem de hash de strings.
- Teste `test_reprodutibilidade` confere chaves estáveis e independência entre componentes.

## Arquivos de saída (resultados/)

| Arquivo | Conteúdo |
|---|---|
| `resumo_modelos.csv` | MASE, AP de surto e razão contra o sazonal ingênuo, por modelo e horizonte |
| `comparacoes_pareadas.csv` | diferença de MASE (A − B) com IC 95% por bootstrap em origens e teste DM |
| `comparacoes_AP.csv` | diferença de AP de surto com IC 95% |
| `redes_por_origem.csv` | tamanho, densidade, reciprocidade, fração em fronteira por origem (realização) |
| `resumo_por_estrato.csv` | MASE e AP por estrato do teste |
| `estados_mase.csv`, `estados_extremos.csv` | erro e acerto por UF no protocolo principal |
| `grade_gama.csv`, `comparacoes_gama.csv` | varredura de γ: MASE, diferença para o sem rede, estatísticas da rede |
| `redes_gama_por_origem.csv`, `previsoes_gama.csv` | estatísticas e previsões da varredura |
| `estados_gama_mase.csv`, `estados_gama_extremos.csv` | erro e acerto por UF na varredura |
| `densidade_por_gama.csv` | número de arestas por γ nos 50 cortes (relatório, sem filtro) |
| `grid_lgbm.csv` | MASE de validação de cada configuração de LightGBM |
| `previsoes*.csv` | previsões brutas (origem, h, UF, modelo, real, previsão) |

## Erro e acerto por estado

- **MASE por UF:** erro médio na escala do sazonal ingênuo, por modelo, horizonte e UF.
- **Taxa de acerto:** fração das previsões (origem, h) em que o modelo erra menos que a média de 3 meses na mesma
  UF e origem. Não é acerto de classificação.
- **Ressalva:** cada UF tem no máximo 17 origens por horizonte, e essas origens se sobrepõem no tempo.

## Limitações

- VAR, TE e similaridade são inferidos só com dados até a origem. Os testes verificam isso para as previsões.
- Sem limite de arestas, a densidade das redes depende de γ e da distribuição dos pesos. A similaridade de
  resíduos é densa em γ = 1 (a correlação entre UFs é, em geral, positiva por causa do choque comum); γ maior
  a torna mais esparsa. `densidade_por_gama.csv` mostra a densidade média por γ.
- O teste de TE usa 27 UFs e cerca de 190 meses; as contagens por célula são pequenas.
- As redes paramétricas não usam dados: servem como referência de tamanho e estrutura, não como hipótese sobre a
  transmissão. O modelo populacional favorece aresta entre estados populosos por construção.
- Não há dados de mobilidade ou contato. Uma rede de sincronia não é prova de transmissão entre UFs.
- Os resultados da varredura são sobre o híbrido linear. O LightGBM roda só no protocolo principal.

## Mudanças em relação à versão 8

Retirado:
- Limiares fixos (α da TE, τ da similaridade) e a grade de limiares.
- Verificação de faixa de arestas (`verificar_faixa_arestas.py`) e o filtro por contagem de arestas.
- Calibração do modelo populacional para um número alvo de arestas (agora o parâmetro é c).

Adicionado:
- Redes inferidas probabilísticas com γ como parâmetro de controle (`hepaexp/redes.py`, seção de pesos).
- `hepaexp/sementes.py` (sementes derivadas por componente) e `verificar_densidade.py`.
- Testes de monotonia e aninhamento em γ, de reprodutibilidade e do modelo populacional com c.

## Versão 13: normalização por nó, grid search e estabilidade (5 sementes)

- **Normalização por nó** (`hepaexp/normalizacao.py`): cada UF é padronizada com média e desvio estimados só com dados até a origem. Ridge e LightGBM trabalham nessa escala e as previsões voltam à escala original antes de qualquer métrica. Sazonal ingênuo e média de 3 meses não são normalizados. Teste: `test_normalizacao_por_no_sem_vazamento_e_invertivel`.
- **Grid search** (`hepaexp/grid.py`): 18 configurações do LightGBM (num_leaves × n_estimators × learning_rate), avaliadas em validação e em cada uma das 5 sementes de `config.SEMENTES`. Critério: mediana do MASE entre sementes.
- **Estabilidade** (`run_estabilidade.py`): protocolo completo para cada semente. Saídas: `resumo_mediana.csv`, `comparacoes_mediana.csv`, `estabilidade_mase.csv` (mediana, mín, máx, desvio), `mase_ap_por_semente.csv` e `previsoes_mediana.csv`.
- **Varredura de γ e densidade** (`run_limiares.py`, `verificar_densidade.py`): também usam as 5 sementes; os números apresentados são medianas.

Tempo: o teste com 2 origens e 2 sementes levou cerca de 4,5 min. O protocolo completo (17 origens × 5 sementes) deve levar algumas horas em CPU, a maior parte em permutações da TE e no LightGBM.

## Versão 14 (parcial): sem avaliação em múltiplas sementes

- Removidos: `config.SEMENTES`, `run_estabilidade.py`, a média/mediana entre sementes no grid de LightGBM, na varredura de γ e na verificação de densidade. Agora há uma semente só (`config.SEMENTE` = 42).
- O grid de LightGBM (18 configurações) escolhe pelo MASE médio nas origens de validação.
- `run_tudo.py` chama `run_experimentos.py` no lugar de `run_estabilidade.py`.
- Saídas renomeadas: `previsoes_gama.csv`, `redes_gama_por_origem.csv`, `densidade_por_corte.csv`.
- Ainda não incluídos: GConvGRU, DCRNN, EpiGNN, Gmamba (ver proposta enviada junto com esta versão).

## Versão 14: modelos de grafo (GConvGRU, DCRNN, EpiGNN, Gmamba)

- `hepaexp/gnn.py`: versões simplificadas em PyTorch puro, sobre matriz de adjacência densa. Requer `torch`.
- `run_gnn.py`: todas as redes (inferidas, paramétricas, controles e sem rede) x 4 arquiteturas.
  - EpiGNN e Gmamba: grid de 4 configurações (hidden ∈ {16, 32} × lookback ∈ {6, 12}), escolhido por validação.
  - GConvGRU e DCRNN: configuração fixa (hidden 32, lookback 12), sem grid, por tempo de execução.
- Saídas: `grade_gnn.csv`, `resumo_gnn.csv`, `matriz_gnn_mase.csv`, `comparacoes_gnn.csv`, `previsoes_gnn.csv`, `estados_gnn_mase.csv`.
- Execução longa (horas em CPU); não testada no painel real nesta versão.
- `run_tudo.py` inclui a etapa `gnn`.
