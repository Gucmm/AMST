# -*- coding: utf-8 -*-
"""Protocolo rolling origin. Em cada origem T so ha dados ate T (alvos de treino com t + h <= T)."""
import numpy as np
import pandas as pd
from .features import features_locais, features_rede, empilhar
from .modelos import LOCAIS, REDE, prever_snaive, prever_media3, prever_ml, prever_ridge_tunado
from .normalizacao import parametros_no, normalizar, afim_tab, desnormalizar_serie
from .dados import para_incidencia
from .config import SEMENTE


def construir_tabela(u, base_loc, P, horizontes, inc=None):
    dic = dict(base_loc)
    dic.update(features_rede(u, P, inc))
    tab = empilhar(dic, u)
    for h in horizontes:
        alvo = u.shift(-h).stack(future_stack=True).rename(f"y{h}")
        alvo.index = alvo.index.set_names(["t", "uf"])
        tab = tab.merge(alvo.reset_index(), on=["t", "uf"], how="left")
    return tab


def perfil_sazonal(u, T) -> pd.DataFrame:
    """Perfil sazonal POR UF (mes x UF), estimado so com dados ate T."""
    tr = u.loc[:T]
    return (tr - tr.mean()).groupby(tr.index.month).mean()


def adiciona_sazonal(tab, prof):
    tab = tab.copy()
    meses = tab["t"].dt.month.values
    tab["sazonal_uf"] = [prof.at[m, uf] for m, uf in zip(meses, tab["uf"].values)]
    return tab


def _recorte_janela(tr, T, h, janela):
    """Mantem so alvos dos ultimos `janela` meses (+h) ate T. janela None = treino expansivo."""
    if not janela:
        return tr
    return tr[tr["t"] > T - pd.DateOffset(months=janela + h)]


def previsoes_origem(u, T, redes: dict, horizontes, familia="completa", base_hib="media3c", janela_hib=36,
                     params_ml=None, semente=SEMENTE, normalizar_no=True):
    """Previsoes na origem T para todas as redes de `redes` (nome -> matriz de pressao).

    familia='completa': baselines, LightGBM (sem rede, rede, hibrido) e hibridos lineares.
    familia='hib2':     media de 3 meses, controle sem rede e hibridos lineares com base P u_t (rapido; usado na varredura).
    """
    n = u.shape[1]
    # normalizacao por no: parametros so ate T; os modelos (hib2 e LightGBM) trabalham em un
    if normalizar_no:
        mu, sd = parametros_no(u, T)
        un = normalizar(u, mu, sd)
    else:
        mu, sd = pd.Series(0.0, index=u.columns), pd.Series(1.0, index=u.columns)
        un = u
    inc = para_incidencia(u)
    prof = perfil_sazonal(un, T)
    base_loc = features_locais(un)
    cols_nivel = ["pressao", "pressao_lin", "vizinhos_lag1"]
    def monta(P):
        tab = construir_tabela(un, base_loc, P, horizontes, inc=inc)
        tab = afim_tab(tab, ["pressao"], mu, sd)          # pressao esta em escala log de casos: mesma transformacao
        return adiciona_sazonal(tab, prof)
    tab_sem = monta(np.zeros((n, n)))
    tabs = {k: monta(P) for k, P in redes.items()}
    saida = []

    def tr_te(tab, h):
        ok = tab[f"y{h}"].notna() & (tab["t"] <= T - pd.DateOffset(months=h))
        tr = tab[ok].dropna(subset=LOCAIS + REDE)
        te = tab[tab["t"] == T].dropna(subset=LOCAIS + REDE)
        assert tr["t"].max() + pd.DateOffset(months=h) <= T, "vazamento: alvo de treino alem de T"
        return tr, te

    def volta(vals, ufs):
        """Previsoes na escala normalizada -> escala original (so para os modelos com normalizacao)."""
        return desnormalizar_serie(vals, ufs, mu, sd) if normalizar_no else np.asarray(vals, dtype=float)

    for h in horizontes:
        real = u.shift(-h).loc[T]

        def reg(nome, uf_list, valores, normalizado=False):
            if normalizado:
                valores = volta(valores, list(uf_list))
            for uf, v in zip(uf_list, valores):
                saida.append(dict(origem=T, h=h, uf=uf, modelo=nome, real=float(real[uf]), pred=float(v)))

        teste = list(u.columns)
        reg("media3", teste, prever_media3(u, T)[teste].values)            # referencia: escala original

        tr, te = tr_te(tab_sem, h)
        tr = _recorte_janela(tr, T, h, janela_hib)
        reg("hib2_sem_rede", te["uf"], prever_ridge_tunado(tr, te, LOCAIS + ["pressao_lin"], f"y{h}", base_hib, T, h), normalizado=True)
        for nome, tab in tabs.items():
            tr, te = tr_te(tab, h)
            tr = _recorte_janela(tr, T, h, janela_hib)
            reg(f"hib2_{nome}", te["uf"], prever_ridge_tunado(tr, te, LOCAIS + ["pressao_lin"], f"y{h}", base_hib, T, h), normalizado=True)

        if familia == "hib2":
            continue

        reg("snaive", teste, prever_snaive(u, T, h)[teste].values)
        tr, te = tr_te(tab_sem, h)
        reg("hibrido_sem_rede", te["uf"], prever_ml(tr, te, LOCAIS + REDE, f"y{h}", base="pressao", params=params_ml, semente=semente), normalizado=True)
        for nome, tab in tabs.items():
            tr, te = tr_te(tab, h)
            reg(f"ml_rede_{nome}", te["uf"], prever_ml(tr, te, LOCAIS + REDE, f"y{h}", params=params_ml, semente=semente), normalizado=True)
            reg(f"hibrido_{nome}", te["uf"], prever_ml(tr, te, LOCAIS + REDE, f"y{h}", base="pressao", params=params_ml, semente=semente), normalizado=True)
    return saida
