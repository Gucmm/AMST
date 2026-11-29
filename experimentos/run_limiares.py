# -*- coding: utf-8 -*-
"""Varredura do parametro gama (controle da densidade) das redes inferidas, mais as redes parametricas e controles.

Redes probabilisticas, P(aresta) = peso ** gama, sem limite de numero de arestas:
  - te_g{g}  e sim_g{g} para g em config.GAMAS (mesmos pesos, um sorteio por gama, com semente da origem).
  - var, var0, comunidade no gama principal (config.GAMA_PRINCIPAL).
  - parametricas (fixas, semente fixa): bloco, populacional e combinada (redes.redes_parametricas).
  - controles: regional e geografica.

Saidas em --saida (padrao resultados/):
  grade_gama.csv                 MASE por rede e horizonte, diferenca para o sem rede
  comparacoes_gama.csv           diferenca de MASE contra hib2_sem_rede (IC bootstrap e DM)
  previsoes_gama.csv             previsoes brutas
  estados_gama_mase.csv, estados_gama_extremos.csv

Uso:
  python run_limiares.py                                   # semente unica (config.SEMENTE)
  python run_limiares.py --origens 2013-06,2014-06 --saida pasta/   # teste pequeno
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hepaexp import config
from hepaexp.sementes import fixar_sementes
from hepaexp.dados import carregar_painel, carregar_populacao
from hepaexp.redes import (matriz_geografica, matriz_regional, redes_parametricas, matriz_pressao,
                           te_pvalores, peso_te, peso_similaridade, peso_var, rede_probabilistica,
                           coeficientes_var, correlacao_residuos, rede_comunidade, nmi_regioes,
                           estatisticas_rede, nome_inferida)
from hepaexp.validacao import previsoes_origem
from hepaexp.avaliacao import enriquecer, resumir, comparar
from hepaexp.sementes import fixar_sementes
from hepaexp.estados import por_estado, extremos


def construir_redes_origem(treino, cols, fixas, origem, gamas=config.GAMAS, semente=config.SEMENTE):
    """nome -> dict(A, tipo, gama, nmi, ncom) para uma origem. `fixas`: nome -> (tipo, W)."""
    _, P_te = te_pvalores(treino, semente=semente)   # calculo caro: uma vez por origem e semente
    R = correlacao_residuos(treino)
    W_com, rot = rede_comunidade(R, cols, semente=semente)
    out = {}
    base = {"te": (True, peso_te(P_te)), "sim": (False, peso_similaridade(R))}
    for tipo, (dirigida, W) in base.items():
        for g in gamas:
            A = rede_probabilistica(W, dirigida, origem, tipo, gama=g, semente=semente)
            out[nome_inferida(tipo, g)] = dict(A=A, tipo=tipo, gama=g, nmi=np.nan, ncom=np.nan)
    g0 = config.GAMA_PRINCIPAL
    for nome, (dirigida, W) in {"var": (True, peso_var(coeficientes_var(treino, covariavel_comum=True))),
                                "var0": (True, peso_var(coeficientes_var(treino, covariavel_comum=False))),
                                "comunidade": (False, W_com)}.items():
        A = rede_probabilistica(W, dirigida, origem, nome, gama=g0, semente=semente)
        out[nome] = dict(A=A, tipo="comunidade" if nome == "comunidade" else "var", gama=g0,
                         nmi=nmi_regioes(rot, cols) if nome == "comunidade" else np.nan,
                         ncom=len(set(rot)) if nome == "comunidade" else np.nan)
    for nome, (tipo, W) in fixas.items():   # parametricas: ja vem com a semente passada em redes_parametricas
        out[nome] = dict(A=W, tipo=tipo, gama=np.nan, nmi=np.nan, ncom=np.nan)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--painel", default=str(config.ARQ_PAINEL))
    ap.add_argument("--origens", default=None, help="lista separada por virgula, ex. 2014-06,2015-06")
    ap.add_argument("--saida", default=str(config.SAIDA))
    args = ap.parse_args()
    s_ = config.SEMENTE
    fixar_sementes(s_)
    SAIDA = Path(args.saida)
    SAIDA.mkdir(parents=True, exist_ok=True)
    origens = args.origens.split(",") if args.origens else config.ORIGENS

    u = carregar_painel(args.painel)
    cols = list(u.columns)
    W_geo, W_reg = matriz_geografica(cols), matriz_regional(cols)
    fixas = {nome: ("parametrica", W) for nome, (_, W) in
             redes_parametricas(cols, carregar_populacao(), semente=s_).items()}
    fixas.update({"regional": ("controle", W_reg), "geo": ("controle", W_geo)})

    prev, info = [], []
    for T_str in origens:
        T = pd.Timestamp(T_str + "-01")
        redes_bin = construir_redes_origem(u.loc[:T], cols, fixas, T_str, semente=s_)
        redes = {nome: matriz_pressao(d["A"]) for nome, d in redes_bin.items()}
        prev += [dict(x, origem=T_str) for x in previsoes_origem(
            u, T, redes, config.HORIZONTES, familia="hib2", semente=s_)]
        for nome, d in redes_bin.items():
            info.append(dict(origem=T_str, rede=nome, tipo=d["tipo"], gama=d["gama"],
                             nmi_regioes=d["nmi"], n_comunidades=d["ncom"],
                             **estatisticas_rede(d["A"], W_geo, W_reg)))
        print(f"origem {T_str} feita", flush=True)

    P = enriquecer(pd.DataFrame(prev), u, origens)
    P["rede"] = P.modelo.str.replace("^hib2_", "", regex=True)
    P.to_csv(SAIDA / "previsoes_gama.csv", index=False, encoding="utf-8-sig")
    I = pd.DataFrame(info)
    I.to_csv(SAIDA / "redes_gama_por_origem.csv", index=False, encoding="utf-8-sig")

    R = resumir(P[P.modelo.str.startswith("hib2_")].assign(modelo=lambda d: d.rede))
    base = R[R.modelo == "sem_rede"].set_index("h")["MASE"]
    R["dif_MASE_vs_sem_rede"] = [m - base[h] for m, h in zip(R.MASE, R.h)]
    estat = I.groupby("rede").agg(tipo=("tipo", "first"), gama=("gama", "first"),
                                  arestas_nao_dirigidas=("arestas_nao_dirigidas", "mean"),
                                  densidade_dirigida=("densidade_dirigida", "mean"))
    G = R.merge(estat, left_on="modelo", right_index=True, how="left").rename(columns={"modelo": "rede"})
    G = G.sort_values(["tipo", "gama", "h"], na_position="first")
    G.to_csv(SAIDA / "grade_gama.csv", index=False, encoding="utf-8-sig")

    pares = [(f"hib2_{r}", "hib2_sem_rede") for r in G.rede.unique() if r != "sem_rede"]
    comparar(P, pares, semente=s_).to_csv(SAIDA / "comparacoes_gama.csv", index=False, encoding="utf-8-sig")

    E = por_estado(P)
    E.to_csv(SAIDA / "estados_gama_mase.csv", index=False, encoding="utf-8-sig")
    extremos(E).to_csv(SAIDA / "estados_gama_extremos.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 220)
    print("\nGRADE (h = 3):")
    print(G[G.h == 3][["rede", "tipo", "gama", "arestas_nao_dirigidas", "MASE", "dif_MASE_vs_sem_rede"]]
          .round(3).to_string(index=False))


if __name__ == "__main__":
    main()
