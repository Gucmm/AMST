# -*- coding: utf-8 -*-
"""Avaliacao compartilhada pelo protocolo principal e pela varredura de limiares.

Entrada: tabela de previsoes (origem, h, uf, modelo, real, pred) produzida por validacao.previsoes_origem.
"""
import numpy as np
import pandas as pd
from .config import ESTRATOS, HORIZONTES, SEMENTE
from .metricas import (mase_escala, limiares_surto, average_precision_seguro, ic_bootstrap_diferenca,
                       teste_dm, ic_ap_bootstrap)


def enriquecer(P: pd.DataFrame, u: pd.DataFrame, origens) -> pd.DataFrame:
    """Acrescenta erro absoluto, MASE (escala do sazonal ingenuo no treino), surto observado e score de surto.

    Surto (observado): variacao anual (real - base) acima do quantil do proprio treino da UF.
    Base = sazonal ingenuo, u(alvo - 12 meses). Score = pred - base (quanto a previsao sobe em relacao ao ano anterior).
    """
    P = P.copy()
    esc = {o: mase_escala(u.loc[:pd.Timestamp(o + "-01")]) for o in origens}
    thr = {o: limiares_surto(u.loc[:pd.Timestamp(o + "-01")]) for o in origens}
    P["erro"] = (P.real - P.pred).abs()
    P["erro_mase"] = [e / esc[o][uf] for e, o, uf in zip(P.erro, P.origem, P.uf)]
    lag = {(o, h): u.loc[pd.Timestamp(o + "-01") + pd.DateOffset(months=h - 12)]
           for o in origens for h in HORIZONTES}
    P["base_lag"] = [lag[(o, h)][uf] for o, h, uf in zip(P.origem, P.h, P.uf)]
    P["surto"] = [int((r - b) > thr[o][uf]) for r, b, o, uf in zip(P.real, P.base_lag, P.origem, P.uf)]
    P["score"] = P.pred - P.base_lag
    P["alvo"] = [(pd.Timestamp(o + "-01") + pd.DateOffset(months=h)).strftime("%Y-%m") for o, h in zip(P.origem, P.h)]
    return P


def resumir(P: pd.DataFrame) -> pd.DataFrame:
    R = []
    for (m, h), g in P.groupby(["modelo", "h"]):
        R.append(dict(modelo=m, h=h, MASE=g.erro_mase.mean(),
                      AP_surto=average_precision_seguro(g.surto, g.score),
                      taxa_base_surto=g.surto.mean(), n=len(g)))
    return pd.DataFrame(R)


def por_estrato(P: pd.DataFrame) -> pd.DataFrame:
    def estrato_de(a):
        for nome, (ini, fim) in ESTRATOS.items():
            if ini <= a <= fim:
                return nome
        return "fora"
    Q = P.assign(estrato=P.alvo.map(estrato_de))
    L = []
    for (m, h, e), g in Q[Q.estrato != "fora"].groupby(["modelo", "h", "estrato"]):
        L.append(dict(estrato=e, modelo=m, h=h, MASE=g.erro_mase.mean(),
                      AP_surto=average_precision_seguro(g.surto, g.score),
                      n_surtos_positivos=int(g.surto.sum()), n_previsoes=len(g)))
    return pd.DataFrame(L)


def comparar(P: pd.DataFrame, pares, horizontes=HORIZONTES, semente=SEMENTE) -> pd.DataFrame:
    """Diferenca de MASE medio (A - B) com IC 95% por bootstrap em origens e teste Diebold-Mariano."""
    modelos = set(P.modelo.unique())
    erro_orig = P.groupby(["modelo", "h", "origem"]).erro_mase.mean()
    linhas = []
    for h in horizontes:
        for a, b in pares:
            if a not in modelos or b not in modelos:
                continue
            ea = erro_orig.loc[(a, h)]
            eb = erro_orig.loc[(b, h)].reindex(ea.index)
            dif = (ea - eb).values
            lo, hi = ic_bootstrap_diferenca(dif, semente=semente)
            ea_p = P[(P.modelo == a) & (P.h == h)].sort_values(["origem", "uf"]).erro.values
            eb_p = P[(P.modelo == b) & (P.h == h)].sort_values(["origem", "uf"]).erro.values
            dm, pdm = teste_dm(ea_p, eb_p, h=h) if len(ea_p) == len(eb_p) else (np.nan, np.nan)
            linhas.append(dict(h=h, A=a, B=b, dif_MASE=np.nanmean(dif), IC95_inf=lo, IC95_sup=hi,
                               DM=dm, p_DM=pdm, origens_A_melhor=int(np.sum(dif < 0)),
                               origens=int(np.isfinite(dif).sum())))
    return pd.DataFrame(linhas)


def comparar_ap(P: pd.DataFrame, pares, horizontes=HORIZONTES, B=1000, semente=SEMENTE) -> pd.DataFrame:
    modelos = set(P.modelo.unique())
    linhas = []
    for h in horizontes:
        for a, b in pares:
            if a not in modelos or b not in modelos:
                continue
            m, lo, hi = ic_ap_bootstrap(P, a, b, h, B=B, semente=semente)
            linhas.append(dict(h=h, A=a, B=b, dif_AP=m, IC95_inf=lo, IC95_sup=hi))
    return pd.DataFrame(linhas)
