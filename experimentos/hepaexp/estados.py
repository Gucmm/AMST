# -*- coding: utf-8 -*-
"""Erro e acerto POR ESTADO (UF) para cada modelo e cada rede.

Definicoes (todas sobre o MASE de cada previsao, a mesma escala usada no protocolo principal):
  MASE_uf        : erro medio do modelo na UF, media sobre origens e alvos do horizonte h.
  taxa_acerto    : fracao das previsoes (origem, h) em que o modelo erra MENOS que a media de 3 meses
                   na mesma UF e origem. E a medida de "acerto" usada aqui; nao e acerto de classificacao.
  rank_erro      : 1 = UF com maior erro para aquele modelo e horizonte; N = UF com menor erro.

As conclusoes sobre "onde o modelo erra" sao descritivas: com 17 origens, cada UF tem poucas observacoes
independentes e as diferencas pequenas entre UFs nao devem ser lidas sem o intervalo do protocolo principal.
"""
import numpy as np
import pandas as pd


def por_estado(P: pd.DataFrame, ref="media3") -> pd.DataFrame:
    """Tabela longa: modelo, h, uf, MASE, taxa_acerto_vs_ref, n, rank_erro."""
    g = P.groupby(["modelo", "h", "uf"]).erro_mase.agg(MASE="mean", n="size").reset_index()
    R = P[P.modelo == ref][["origem", "h", "uf", "erro_mase"]].rename(columns={"erro_mase": "erro_ref"})
    M = P.merge(R, on=["origem", "h", "uf"], how="left")
    M["bate_ref"] = (M.erro_mase < M.erro_ref).astype(float)
    M.loc[M.modelo == ref, "bate_ref"] = np.nan
    acerto = (M.groupby(["modelo", "h", "uf"]).bate_ref.mean()
              .rename("taxa_acerto_vs_ref").reset_index())
    out = g.merge(acerto, on=["modelo", "h", "uf"], how="left")
    out["rank_erro"] = out.groupby(["modelo", "h"]).MASE.rank(ascending=False, method="first").astype(int)
    return out.sort_values(["modelo", "h", "rank_erro"]).reset_index(drop=True)


def extremos(E: pd.DataFrame, k=3) -> pd.DataFrame:
    """Por (modelo, h): as k UFs com maior erro, as k com menor erro e a UF em que o modelo mais acerta.

    'mais acerta' = maior taxa_acerto_vs_ref (empate desfeito pelo menor MASE).
    """
    linhas = []
    for (m, h), g in E.groupby(["modelo", "h"]):
        g = g.sort_values("MASE", ascending=False)
        piores = g.head(k)
        melhores = g.tail(k).iloc[::-1]
        acerta = g.dropna(subset=["taxa_acerto_vs_ref"]).sort_values(
            ["taxa_acerto_vs_ref", "MASE"], ascending=[False, True])
        linhas.append(dict(
            modelo=m, h=h,
            UFs_mais_erram=", ".join(f"{r.uf} ({r.MASE:.3f})" for r in piores.itertuples()),
            UFs_menos_erram=", ".join(f"{r.uf} ({r.MASE:.3f})" for r in melhores.itertuples()),
            UF_mais_acerta=(acerta.iloc[0].uf if len(acerta) else ""),
            taxa_acerto_UF_mais_acerta=(float(acerta.iloc[0].taxa_acerto_vs_ref) if len(acerta) else np.nan)))
    return pd.DataFrame(linhas)


def matriz_uf(E: pd.DataFrame, h: int, coluna="MASE") -> pd.DataFrame:
    """Matriz UF x modelo para heatmap (um horizonte)."""
    G = E[E.h == h].pivot(index="uf", columns="modelo", values=coluna)
    return G
