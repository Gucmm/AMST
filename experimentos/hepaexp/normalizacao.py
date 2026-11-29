# -*- coding: utf-8 -*-
"""Normalizacao por no (UF) antes dos modelos.

Cada UF tem media e desvio padrao proprios, estimados SO com os dados ate a origem T. A serie u_it passa a
ser (u_it - mu_i) / sd_i. As previsoes dos modelos (hib2 e LightGBM) saem nessa escala e sao devolvidas a escala
original com pred = pred_norm * sd_i + mu_i antes de qualquer metrica. Os modelos de referencia (sazonal ingenuo
e media de 3 meses) nao usam normalizacao.
"""
import pandas as pd


def parametros_no(u: pd.DataFrame, T) -> tuple[pd.Series, pd.Series]:
    """Media e desvio por UF usando somente u ate T. Desvio zero vira 1 (serie constante)."""
    tr = u.loc[:T]
    mu = tr.mean()
    sd = tr.std(ddof=0).replace(0.0, 1.0)
    return mu, sd


def normalizar(u: pd.DataFrame, mu: pd.Series, sd: pd.Series) -> pd.DataFrame:
    return (u - mu) / sd


def afim_tab(tab: pd.DataFrame, colunas, mu: pd.Series, sd: pd.Series) -> pd.DataFrame:
    """Aplica (x - mu_uf) / sd_uf nas colunas de uma tabela longa com coluna 'uf'."""
    tab = tab.copy()
    m, s = tab["uf"].map(mu), tab["uf"].map(sd)
    for c in colunas:
        tab[c] = (tab[c] - m) / s
    return tab


def desnormalizar_serie(valores, ufs, mu: pd.Series, sd: pd.Series):
    """Volta a previsao da escala normalizada para a escala de u (pred * sd + mu, por UF)."""
    import numpy as np
    m = np.array([mu[uf] for uf in ufs])
    s = np.array([sd[uf] for uf in ufs])
    return np.asarray(valores, dtype=float) * s + m
