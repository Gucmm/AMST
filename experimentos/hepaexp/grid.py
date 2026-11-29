# -*- coding: utf-8 -*-
"""Grid search do LightGBM com dados normalizados por no, em origens de VALIDACAO (alvos ate 2014-12).

Grade: num_leaves x n_estimators x learning_rate (config.GRADE_LGBM). Para cada configuracao, o erro e o MASE
medio nas origens e horizontes, calculado com a semente config.SEMENTE. O criterio de escolha e o
MENOR erro medio.
O teste (a partir de 2015-06) nao entra em nenhuma etapa deste grid.
"""
import numpy as np
import pandas as pd
from .config import GRADE_LGBM, ORIGENS_VALIDACAO, HORIZONTES, GAMA_PRINCIPAL, SEMENTE
from .redes import te_pvalores, peso_te, nome_inferida, matriz_pressao, rede_probabilistica
from .validacao import previsoes_origem
from .avaliacao import enriquecer

NOME_TE = nome_inferida("te", GAMA_PRINCIPAL)


def _previsoes_validacao(u, params, origens=ORIGENS_VALIDACAO, horizontes=HORIZONTES, semente=SEMENTE):
    """Previsoes (origem, h) da configuracao `params`, so com origens de validacao."""
    linhas = []
    for T_str in origens:
        T = pd.Timestamp(T_str + "-01")
        _, P_te = te_pvalores(u.loc[:T], semente=semente)
        A = rede_probabilistica(peso_te(P_te), True, T_str, "te", gama=GAMA_PRINCIPAL, semente=semente)
        prev = previsoes_origem(u, T, {NOME_TE: matriz_pressao(A)}, horizontes, familia="completa",
                                params_ml=params, semente=semente)
        linhas += [dict(x, origem=T_str, cfg=str(params)) for x in prev if x["modelo"] == f"hibrido_{NOME_TE}"]
    return enriquecer(pd.DataFrame(linhas), u, origens)


def escolher_lgbm(u, origens=ORIGENS_VALIDACAO, horizontes=HORIZONTES, semente=SEMENTE):
    """Grid de LightGBM com uma semente. Devolve (tabela do grid, configuracao escolhida, previsoes).
    Criterio: menor MASE medio nas origens de validacao."""
    linhas = []
    for params in GRADE_LGBM:
        E = _previsoes_validacao(u, params, origens, horizontes, semente)
        m = float(E.erro_mase.mean()) if len(E) else np.nan
        linhas.append(dict(cfg=str(params), MASE_validacao=m, n=len(E)))
    tab = pd.DataFrame(linhas).sort_values("MASE_validacao").reset_index(drop=True)
    melhor = tab.cfg.iloc[0]
    escolhido = next(p for p in GRADE_LGBM if str(p) == melhor)
    return tab, escolhido, None
