# -*- coding: utf-8 -*-
"""Features de cada (UF, t) usando somente informacao ate t (shifts sempre para o passado)."""
import numpy as np
import pandas as pd
from .dados import para_incidencia


def features_locais(u: pd.DataFrame) -> dict:
    """Retorna dict nome -> DataFrame (tempo x UF). Todos sao deslocados para o passado."""
    f = {}
    for k in (1, 2, 3, 6, 12):
        f[f"lag{k}"] = u.shift(k)
    f["media3"] = u.shift(1).rolling(3).mean()
    f["media12"] = u.shift(1).rolling(12).mean()
    f["media3c"] = u.rolling(3).mean()           # inclui u_t (mesma definicao de prever_media3)
    mes = pd.Series(u.index.month, index=u.index)
    f["mes_sin"] = pd.DataFrame(np.sin(2 * np.pi * mes / 12).values[:, None].repeat(u.shape[1], 1),
                                index=u.index, columns=u.columns)
    f["mes_cos"] = pd.DataFrame(np.cos(2 * np.pi * mes / 12).values[:, None].repeat(u.shape[1], 1),
                                index=u.index, columns=u.columns)
    # regimes conhecidos antecipadamente (calendario): nao dependem de dados futuros
    from .config import ANO_VACINA, PANDEMIA
    pos_vac = (u.index >= pd.Timestamp(ANO_VACINA)).astype(float)
    pand = ((u.index >= pd.Timestamp(PANDEMIA[0])) & (u.index <= pd.Timestamp(PANDEMIA[1]))).astype(float)
    f["pos_vacina"] = pd.DataFrame(np.repeat(pos_vac[:, None], u.shape[1], 1), index=u.index, columns=u.columns)
    f["pandemia"] = pd.DataFrame(np.repeat(pand[:, None], u.shape[1], 1), index=u.index, columns=u.columns)
    return f


def features_rede(u: pd.DataFrame, P: np.ndarray, inc: pd.DataFrame = None) -> dict:
    """Features que dependem da rede P (matriz de pressao, linhas somando 1 ou zero).

    vizinhos_lag1: media ponderada de u_{t-1} dos vizinhos.
    pressao_t:     log1p( sum_j P_ij * inc_j,t ) com fallback para o proprio no em nos isolados.
    grau:          numero de vizinhos (constante no tempo).
    """
    if inc is None:
        inc = para_incidencia(u)          # incidencia crua (escala de casos) para a pressao
    isolado = P.sum(axis=1) == 0
    pressao_inc = inc.values @ P.T
    pressao_inc[:, isolado] = inc.values[:, isolado]
    pressao = pd.DataFrame(np.log1p(pressao_inc), index=u.index, columns=u.columns)
    viz_lag1 = u.shift(1).values @ P.T
    viz_lag1[:, isolado] = u.shift(1).values[:, isolado]
    grau = pd.DataFrame(np.tile((P > 0).sum(axis=1), (len(u), 1)), index=u.index, columns=u.columns)
    lin = u.values @ P.T                       # base linear: P u_t (log-escala, coerente com o gerador)
    lin[:, isolado] = u.values[:, isolado]
    return {"pressao": pressao,
            "pressao_lin": pd.DataFrame(lin, index=u.index, columns=u.columns),
            "vizinhos_lag1": pd.DataFrame(viz_lag1, index=u.index, columns=u.columns),
            "grau": grau}


def empilhar(dic: dict, u: pd.DataFrame) -> pd.DataFrame:
    """Transforma dicionario de matrizes (tempo x UF) em tabela longa com colunas (t, uf, feature...)."""
    partes = []
    for nome, M in dic.items():
        s = M.stack(future_stack=True).rename(nome)
        partes.append(s)
    T = pd.concat(partes, axis=1)
    T.index = T.index.set_names(["t", "uf"])
    return T.reset_index()
