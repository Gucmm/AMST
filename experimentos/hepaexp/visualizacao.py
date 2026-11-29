# -*- coding: utf-8 -*-
"""Preparacao dos dados das figuras (sem desenho). Usa so as previsoes ja gravadas (previsoes*.csv).

- juntar_previsoes: une o protocolo principal (modelos com LightGBM) e a varredura (modelos lineares);
- erro_acumulado_por_uf: soma do MASE por UF e modelo, nas origens (e horizonte escolhido);
- serie_erro_global: MASE medio entre UFs por mes-alvo e erro acumulado no tempo, por modelo;
- ranking_estados: estado mais problematico em comum entre os modelos e estado que eles mais acertam;
- centroides_uf: posicao de cada UF (centroide aproximado da malha), para desenhar o grafo geografico.
"""
import json
import numpy as np
import pandas as pd
from .config import RAIZ


def juntar_previsoes(P_principal: pd.DataFrame, P_limiares: pd.DataFrame) -> pd.DataFrame:
    """Une as duas tabelas. Em caso de repeticao (mesmo modelo), vale o protocolo principal."""
    P = pd.concat([P_principal, P_limiares], ignore_index=True)
    P = P.drop_duplicates(subset=["origem", "h", "uf", "modelo"], keep="first").copy()
    P["alvo"] = pd.to_datetime(P["alvo"])
    P["incid_real"] = np.expm1(P["real"])          # casos por 100 mil (escala original)
    P["incid_pred"] = np.expm1(P["pred"])
    return P


def erro_acumulado_por_uf(P: pd.DataFrame, h: int) -> pd.DataFrame:
    """Soma do MASE nas origens, por UF (linhas) e modelo (colunas), para o horizonte h."""
    Q = P[P.h == h]
    return Q.pivot_table(index="uf", columns="modelo", values="erro_mase", aggfunc="sum")


def serie_erro_global(P: pd.DataFrame, h: int):
    """Retorna (medio, acumulado): MASE medio entre UFs por mes-alvo e modelo, e a soma acumulada no tempo."""
    Q = P[P.h == h]
    medio = Q.groupby(["alvo", "modelo"]).erro_mase.mean().unstack("modelo").sort_index()
    return medio, medio.cumsum()


def ranking_estados(P: pd.DataFrame, h: int) -> pd.DataFrame:
    """Uma linha por UF. erro_medio = media do MASE sobre modelos e origens. n_top3 = em quantos modelos a UF
    esta entre as 3 com maior erro (quanto maior, mais comum e o problema entre os modelos)."""
    Q = P[P.h == h]
    por_modelo = Q.groupby(["modelo", "uf"]).erro_mase.mean().unstack("modelo")
    erro_medio = por_modelo.mean(axis=1)
    top3 = por_modelo.rank(axis=0, ascending=False, method="first") <= 3
    out = pd.DataFrame({"erro_medio_modelos": erro_medio, "n_modelos_top3_pior": top3.sum(axis=1)})
    return out.sort_values("erro_medio_modelos", ascending=False)


def estados_destaque(P: pd.DataFrame, h: int):
    """(UF mais problematica em comum, UF em que os modelos mais acertam em media)."""
    R = ranking_estados(P, h)
    return R.index[0], R.index[-1]


def centroides_uf(caminho=RAIZ / "dados" / "malha" / "br_states.json") -> dict:
    """Centroide aproximado (media dos vertices) de cada UF, em (longitude, latitude)."""
    gj = json.load(open(caminho, encoding="utf-8"))
    out = {}
    for f in gj["features"]:
        sigla = f["properties"].get("SIGLA", f.get("id"))
        geom = f["geometry"]
        polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        pts = np.array([p for poly in polys for p in poly[0]], dtype=float)
        out[sigla] = (float(pts[:, 0].mean()), float(pts[:, 1].mean()))
    return out
