# -*- coding: utf-8 -*-
"""Carregamento do painel mensal (UF x mes) em escala log1p(incidencia por 100 mil) e da populacao por UF."""
import numpy as np
import pandas as pd
from .config import ARQ_PAINEL, ARQ_POP


def carregar_painel(caminho=ARQ_PAINEL) -> pd.DataFrame:
    """Retorna DataFrame com indice mensal (datetime) e colunas = siglas das UFs, valores u = log1p(inc)."""
    u = pd.read_csv(caminho, encoding="utf-8-sig", index_col=0)
    u.index = pd.to_datetime(u.index + "-01")
    u = u.astype(float)
    if u.isna().any().any():
        raise ValueError("painel contem valores ausentes; tratar antes de rodar os experimentos")
    return u


def carregar_populacao(caminho=ARQ_POP) -> pd.Series:
    """Populacao residente por UF (IBGE, Censo 2022). Fonte e referencias no proprio arquivo CSV."""
    p = pd.read_csv(caminho, encoding="utf-8-sig")
    s = p.set_index("uf")["populacao_2022"].astype(float)
    if len(s) != 27 or s.isna().any() or (s <= 0).any():
        raise ValueError("populacao: esperadas 27 UFs com valores positivos")
    return s


def para_incidencia(u: pd.DataFrame) -> pd.DataFrame:
    """Inverte log1p: incidencia mensal por 100 mil."""
    return np.expm1(u)
