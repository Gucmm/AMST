# -*- coding: utf-8 -*-
"""Configuracao dos experimentos (versao 9). Caminhos relativos a pasta experimentos/."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
ARQ_PAINEL = RAIZ / "dados" / "log_incidencia_uf_mensal.csv"   # log1p(incidencia mensal por 100 mil)
ARQ_POP = RAIZ / "dados" / "populacao_uf_censo2022.csv"       # populacao 2022 (IBGE; referencias no arquivo)
SAIDA = RAIZ / "resultados"

# Vizinhanca geografica entre UFs (codigos IBGE). Conferida contra a malha de estados (dados/fronteiras_malha.csv).
_VIZ_COD = {11:[13,51,12], 12:[11,13], 13:[11,12,14,15,51], 14:[13,15], 15:[16,13,14,51,17,21],
            16:[15], 17:[15,21,22,29,52,51], 21:[15,17,22], 22:[21,23,26,29,17], 23:[22,24,25,26],
            24:[23,25], 25:[24,23,26], 26:[23,25,27,29,22], 27:[26,28,29], 28:[27,29],
            29:[28,27,26,22,17,52,31,32], 31:[29,32,33,35,52,53,50], 32:[29,31,33], 33:[32,31,35],
            35:[31,33,41,50], 41:[35,42,50], 42:[41,43], 43:[42],
            50:[51,52,31,35,41], 51:[11,13,15,17,52,50], 52:[51,50,31,29,17,53], 53:[52,31]}
UFNOME = {11:"RO",12:"AC",13:"AM",14:"RR",15:"PA",16:"AP",17:"TO",21:"MA",22:"PI",23:"CE",
          24:"RN",25:"PB",26:"PE",27:"AL",28:"SE",29:"BA",31:"MG",32:"ES",33:"RJ",35:"SP",
          41:"PR",42:"SC",43:"RS",50:"MS",51:"MT",52:"GO",53:"DF"}
VIZ_SIGLA = {UFNOME[u]: [UFNOME[v] for v in vs] for u, vs in _VIZ_COD.items()}

# Protocolo de avaliacao (rolling origin, passo de 6 meses)
ORIGENS = [f"{a}-{m:02d}" for a in range(2015, 2024) for m in (6, 12)][:-1]   # 2015-06 a 2023-06 (17 origens)
ESTRATOS = {"E1_transicao": ("2015-07", "2016-12"), "E2_baixo_estavel": ("2017-01", "2019-12"),
            "E3_quase_zero": ("2020-01", "2021-12"), "E4_recuperacao": ("2022-01", "2023-12")}
HORIZONTES = (1, 3, 6)
PERIODO_SAZONAL = 12

REGIOES = {"N":["RO","AC","AM","RR","PA","AP","TO"], "NE":["MA","PI","CE","RN","PB","PE","AL","SE","BA"],
           "SE":["MG","ES","RJ","SP"], "S":["PR","SC","RS"], "CO":["MS","MT","GO","DF"]}
ANO_VACINA = "2014-01"    # inicio do regime de vacinacao (hipotese de regime)
PANDEMIA = ("2020-03", "2021-12")
QUANTIL_SURTO = 0.90      # surto = variacao anual acima do quantil 90 do proprio treino da UF

# Transfer entropy: p-valor por permutacao (B deslocamentos circulares da fonte, atraso >= 12 meses).
PERM_B = 199

# Redes inferidas, probabilisticas: P(aresta) = peso ** GAMA. GAMA e o unico parametro de controle da densidade
# das redes inferidas (TE, similaridade, VAR, comunidade). Nao ha limite de numero de arestas.
GAMA_PRINCIPAL = 1.0             # gama usado no protocolo principal (peso direto)
GAMAS = (0.5, 1.0, 2.0, 4.0)     # grade da varredura (TE e similaridade)

# Redes parametricas (nao usam incidencia; sorteio com semente fixa, mesma semente para todas)
BLOCO_P_IN = (0.3, 0.4, 0.5)     # mesma regiao do IBGE OU fronteira terrestre
BLOCO_P_OUT = 0.10               # demais pares (fixado para ter menos parametros)
BLOCO_PRINCIPAL = 0.4
POP_C = (4.0, 8.0, 16.0)         # populacional: p_ij = min(1, c * s_i * s_j); c e o controle
POP_PRINCIPAL = 8.0
COMB_C = 8.0                     # parte populacional do combinado (mesmo c do modelo populacional principal)
COMB_P_IN = (0.3, 0.4)           # parte de blocos do combinado; p_out = COMB_P_OUT
COMB_P_OUT = 0.10
COMB_PRINCIPAL = 0.4

# Comunidades (Louvain sobre as correlacoes positivas dos residuos)
RESOLUCAO_COMUNIDADE = 1.0

# Grid de LightGBM: so no protocolo de modelos, com origens de VALIDACAO (alvos ate 2014-12; o teste comeca em 2015-06)
GRADE_LGBM = [dict(num_leaves=l, n_estimators=n, learning_rate=lr)
              for l in (4, 8, 16) for n in (150, 300, 600) for lr in (0.05, 0.1)]
ORIGENS_VALIDACAO = ["2013-06", "2014-06"]

# Semente unica (ver hepaexp/sementes.py). Sem avaliacao em multiplas sementes.
SEMENTE = 42
RIDGE_ALPHA = 10.0        # regularizacao usada apenas se o treino for curto demais para escolher alpha

# Guardas: o protocolo padrao comeca em 2015-06 (o periodo de validacao termina em 2014-12).
assert ORIGENS[0] == "2015-06" and ORIGENS[-1] == "2023-06", ORIGENS
assert max(ORIGENS_VALIDACAO) <= "2014-06", "origens de validacao devem terminar antes do teste"
assert BLOCO_PRINCIPAL in BLOCO_P_IN
assert GAMA_PRINCIPAL in GAMAS and POP_PRINCIPAL in POP_C and COMB_PRINCIPAL in COMB_P_IN

# Modelos de grafo-temporais (PyTorch). Grade: 2 parametros no total (hidden x lookback); demais fixos.
ARQUITETURAS_GNN = ("gconvgru", "dcrnn", "epignn", "gmamba")
GRADE_GNN = [dict(hidden=h, lookback=L) for h in (16, 32) for L in (6, 12)]
GNN_EPOCAS = 100
GNN_LR = 0.01
# Modelos pesados (GRU em grafo): sem grid, configuracao fixa (tempo de execucao).
ARQUITETURAS_PESADAS = ("gconvgru", "dcrnn")
CFG_FIXA_PESADA = dict(hidden=32, lookback=12)
