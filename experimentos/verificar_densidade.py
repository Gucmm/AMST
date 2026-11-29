# -*- coding: utf-8 -*-
"""Relatorio de densidade das redes probabilisticas por gama. SEM filtro: nao escolhe nem descarta configuracoes.

Para cada gama e corte (semente unica config.SEMENTE), registra o numero de arestas. Serve para ver o efeito de gama sobre a densidade, nao para selecionar um gama.

Saida: resultados/densidade_por_gama.csv (uma linha por rede, gama e estatistica).
Uso:  python verificar_densidade.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hepaexp import config
from hepaexp.sementes import fixar_sementes
from hepaexp.dados import carregar_painel
from hepaexp.redes import (te_pvalores, peso_te, peso_similaridade, correlacao_residuos, rede_probabilistica,
                           nome_inferida, simetrizar)

N_CORTES = 50


def cortes():
    inicio, fim = pd.Timestamp("2015-06-01"), pd.Timestamp("2023-06-01")
    dias = np.linspace(0, (fim - inicio).days, N_CORTES)
    return [inicio + pd.Timedelta(days=int(round(d))) for d in dias]


def main():
    fixar_sementes(config.SEMENTE)
    u = carregar_painel()
    linhas = []
    s_ = config.SEMENTE
    for T in cortes():
        T_str = T.strftime("%Y-%m")
        treino = u.loc[:T]
        _, P_te = te_pvalores(treino, semente=s_)
        R = correlacao_residuos(treino)
        for g in config.GAMAS:
            A_te = rede_probabilistica(peso_te(P_te), True, T_str, "te", gama=g, semente=s_)
            A_sim = rede_probabilistica(peso_similaridade(R), False, T_str, "sim", gama=g, semente=s_)
            n = u.shape[1]
            linhas.append(dict(rede=nome_inferida("te", g), gama=g, origem=T_str, semente=s_,
                               arestas=int(A_te.sum()), densidade=A_te.sum() / (n * (n - 1))))
            linhas.append(dict(rede=nome_inferida("sim", g), gama=g, origem=T_str, semente=s_,
                               arestas=int(simetrizar(A_sim).sum() / 2),
                               densidade=simetrizar(A_sim).sum() / (n * (n - 1))))
    D = pd.DataFrame(linhas)
    M = D.copy()
    S = (M.groupby(["rede", "gama"]).agg(arestas_media=("arestas", "mean"), arestas_min=("arestas", "min"),
                                         arestas_max=("arestas", "max"), densidade_media=("densidade", "mean"))
         .reset_index())
    out = Path(config.SAIDA)
    out.mkdir(parents=True, exist_ok=True)
    D.to_csv(out / "densidade_por_corte.csv", index=False, encoding="utf-8-sig")
    S.to_csv(out / "densidade_por_gama.csv", index=False, encoding="utf-8-sig")
    print(S.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
