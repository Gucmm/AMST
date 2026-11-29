# -*- coding: utf-8 -*-
"""Metricas: erro na escala log (MAE, MASE) e deteccao de surto (average precision, AP)."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from .config import QUANTIL_SURTO


def mase_escala(u_treino: pd.DataFrame) -> pd.Series:
    """Denominador do MASE por UF: MAE do sazonal ingenuo dentro do treino."""
    d = (u_treino - u_treino.shift(12)).abs().mean()
    return d.replace(0, np.nan)


def limiares_surto(u_treino: pd.DataFrame) -> pd.Series:
    """Surto = aumento anormal em relacao ao mesmo mes do ano anterior:
    (u_t - u_{t-12}) acima do quantil QUANTIL_SURTO das variacoes anuais da propria UF no treino.
    Definido em variacao (nao em nivel) para nao depender do colapso de 2015-2021."""
    return (u_treino - u_treino.shift(12)).dropna().quantile(QUANTIL_SURTO)


def average_precision_seguro(y_true, score) -> float:
    y = np.asarray(y_true, int)
    if y.sum() == 0 or y.sum() == len(y):
        return np.nan
    return float(average_precision_score(y, score))


def ic_bootstrap_diferenca(dif_por_origem, B=2000, semente=0, conf=0.95):
    """IC por bootstrap em blocos (cada origem e um bloco) para a media da diferenca de erros."""
    rng = np.random.default_rng(semente)
    x = np.asarray(dif_por_origem, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan
    medias = np.array([rng.choice(x, size=len(x), replace=True).mean() for _ in range(B)])
    a = (1 - conf) / 2
    return float(np.quantile(medias, a)), float(np.quantile(medias, 1 - a))


def teste_dm(e1, e2, h=1):
    """Diebold-Mariano sobre perdas absolutas. d = |e1| - |e2| (negativo: modelo 1 melhor).

    Variancia de longo prazo por Newey-West com defasagens h-1 (erros de h passos sao autocorrelacionados).
    Retorna (estatistica, p-valor bilateral normal).
    """
    from scipy import stats
    d = np.abs(np.asarray(e1, float)) - np.abs(np.asarray(e2, float))
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 10:
        return np.nan, np.nan
    dc = d - d.mean()
    var = np.dot(dc, dc) / n
    for k in range(1, max(h - 1, 0) + 1):
        gam = np.dot(dc[k:], dc[:-k]) / n
        var += 2 * (1 - k / (h)) * gam
    if var <= 0:
        return np.nan, np.nan
    stat = d.mean() / np.sqrt(var / n)
    return float(stat), float(2 * (1 - stats.norm.cdf(abs(stat))))


def ic_ap_bootstrap(P, mA, mB, h, B=1000, semente=0, conf=0.95):
    """IC por bootstrap em blocos de origem para AP(A) - AP(B) (AP pooled sobre UFs e origens).

    P: tabela com colunas modelo, h, origem, uf, surto, score. Retorna (media, inf, sup).
    """
    rng = np.random.default_rng(semente)
    A = P[(P.modelo == mA) & (P.h == h)].sort_values(["origem", "uf"])
    Bm = P[(P.modelo == mB) & (P.h == h)].sort_values(["origem", "uf"])
    origens = A.origem.unique()
    ga = {o: g for o, g in A.groupby("origem")}
    gb = {o: g for o, g in Bm.groupby("origem")}
    def ap(os_):
        ya = np.concatenate([ga[o].surto.values for o in os_])
        sa = np.concatenate([ga[o].score.values for o in os_])
        yb = np.concatenate([gb[o].surto.values for o in os_])
        sb = np.concatenate([gb[o].score.values for o in os_])
        from sklearn.metrics import average_precision_score
        if ya.sum() == 0 or ya.sum() == len(ya):
            return np.nan, np.nan
        return average_precision_score(ya, sa) - average_precision_score(yb, sb), None
    base, _ = ap(list(origens))
    vals = []
    for _ in range(B):
        amostra = rng.choice(origens, size=len(origens), replace=True)
        v, _ = ap(list(amostra))
        if np.isfinite(v):
            vals.append(v)
    a = (1 - conf) / 2
    return float(base), float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))
