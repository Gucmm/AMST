# -*- coding: utf-8 -*-
"""Protocolo principal (rolling origin) dos modelos com cada rede. Grava em --saida (padrao resultados/).

Antes do teste, um grid pequeno de LightGBM (hepaexp/grid.py) escolhe os hiperparametros usando SO origens de
validacao (2013-06 e 2014-06). Depois o protocolo roda no periodo de teste (17 origens a partir de 2015-06).

Redes inferidas (dados ate a origem T), todas PROBABILISTICAS: cada rede e uma realizacao Bernoulli com
P(aresta) = peso ** GAMA_PRINCIPAL (config.py). Sem limite de numero de arestas.
  var        VAR (lasso), dirigido, com covariavel comum; peso = |coeficiente| normalizado
  var0       mesmo VAR sem covariavel comum
  te_g{g}    transfer entropy, dirigida; peso = 1 - q-valor BH do p-valor por permutacao
  sim_g{g}   similaridade de residuos, simetrica; peso = correlacao (positiva)
  comunidade Louvain sobre correlacoes positivas de residuos; peso = correlacao dentro da comunidade
Redes parametricas (sem incidencia, semente fixa): bloco_in0.4, pop_c8, comb_in0.4 (ver redes.py).
Controles fixos: regional e geo.

Uso:
  python run_experimentos.py                       # protocolo completo (exige lightgbm)
  python run_experimentos.py --familia hib2        # so modelos lineares (sem grid e sem LightGBM)
  python run_experimentos.py --gama 2.0            # outro gama (controle da densidade)
  python run_experimentos.py --painel X.csv --origens 2013-06,2014-06 --saida pasta/   # teste pequeno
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
                           simetrizar, estatisticas_rede, nome_bloco, nome_pop, nome_comb, nome_inferida)
from hepaexp.validacao import previsoes_origem
from hepaexp.avaliacao import enriquecer, resumir, por_estrato, comparar, comparar_ap
from hepaexp.estados import por_estado, extremos
from hepaexp.grid import escolher_lgbm


def nomes(gama):
    """Nomes das redes do protocolo para um gama: TE, similaridade, bloco, populacional e combinado."""
    return dict(TE=nome_inferida("te", gama), SIM=nome_inferida("sim", gama),
                BLOCO=nome_bloco(config.BLOCO_PRINCIPAL), POP=nome_pop(config.POP_PRINCIPAL),
                COMB=nome_comb(config.COMB_PRINCIPAL))


def comparacoes(n):
    TE, SIM, BLOCO, POP, COMB = n["TE"], n["SIM"], n["BLOCO"], n["POP"], n["COMB"]
    comp = [
        ("hib2_var", "hib2_sem_rede"), ("hib2_var", "hib2_var0"), ("hib2_var", "media3"),
        (f"hib2_{TE}", "hib2_sem_rede"), (f"hib2_{TE}", "hib2_var"), (f"hib2_{TE}", "media3"),
        (f"hib2_{SIM}", "hib2_sem_rede"), ("hib2_comunidade", "hib2_sem_rede"), ("hib2_comunidade", f"hib2_{TE}"),
        ("hib2_regional", "hib2_sem_rede"), ("hib2_geo", "hib2_sem_rede"),
        (f"hib2_{BLOCO}", "hib2_sem_rede"), (f"hib2_{POP}", "hib2_sem_rede"), (f"hib2_{COMB}", "hib2_sem_rede"),
        ("hib2_sem_rede", "media3"), (f"hibrido_{TE}", "media3"), ("hibrido_comunidade", "media3"),
        ("media3", "snaive"),
    ]
    pares_ap = [(f"hib2_{TE}", "media3"), (f"hib2_{TE}", "hib2_sem_rede"), ("hib2_comunidade", "hib2_sem_rede"),
                (f"hib2_{SIM}", "hib2_sem_rede")]
    return comp, pares_ap


def redes_da_origem(treino, T_str, gama, n, semente=config.SEMENTE):
    """Realizacoes probabilisticas das redes inferidas numa origem. Devolve nome -> (dirigida, A, peso), e rotulos."""
    cols = list(treino.columns)
    _, P_te = te_pvalores(treino, semente=semente)
    R = correlacao_residuos(treino)
    W_com, rot = rede_comunidade(R, cols, semente=semente)
    # a chave da semente e o tipo da rede (te, sim...), nao o nome com gama: assim a realizacao nao depende de gama
    pesos = {
        "var":   (True, peso_var(coeficientes_var(treino, covariavel_comum=True))),
        "var0":  (True, peso_var(coeficientes_var(treino, covariavel_comum=False))),
        "te":    (True, peso_te(P_te)),
        "sim":   (False, peso_similaridade(R)),
        "comunidade": (False, W_com),
    }
    nome_final = {"te": n["TE"], "sim": n["SIM"]}
    out = {}
    for base, (dirigida, W) in pesos.items():
        A = rede_probabilistica(W, dirigida, T_str, base, gama=gama, semente=semente)
        out[nome_final.get(base, base)] = (dirigida, A, W)
    return out, rot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--familia", choices=["completa", "hib2"], default="completa")
    ap.add_argument("--painel", default=str(config.ARQ_PAINEL))
    ap.add_argument("--origens", default=None, help="lista separada por virgula, ex. 2014-06,2015-06")
    ap.add_argument("--saida", default=str(config.SAIDA))
    ap.add_argument("--gama", type=float, default=config.GAMA_PRINCIPAL, help="controle da densidade das redes")
    args = ap.parse_args()
    fixar_sementes(config.SEMENTE)
    n = nomes(args.gama)
    COMPARACOES, PARES_AP = comparacoes(n)
    SAIDA = Path(args.saida)
    SAIDA.mkdir(parents=True, exist_ok=True)
    origens = args.origens.split(",") if args.origens else config.ORIGENS

    u = carregar_painel(args.painel)
    cols = list(u.columns)
    W_geo, W_reg = matriz_geografica(cols), matriz_regional(cols)
    param = redes_parametricas(cols, carregar_populacao())
    fixas = {nome: W for nome, (_, W) in param.items() if nome in (n["BLOCO"], n["POP"], n["COMB"])}
    fixas["regional"], fixas["geo"] = W_reg, W_geo

    params = None
    if args.familia == "completa":
        tab, params, _ = escolher_lgbm(u)
        tab.to_csv(SAIDA / "grid_lgbm.csv", index=False, encoding="utf-8-sig")
        print("grid LightGBM (validacao) escolhido:", params, flush=True)

    prev, info = [], []
    for T_str in origens:
        T = pd.Timestamp(T_str + "-01")
        redes_inf, rot = redes_da_origem(u.loc[:T], T_str, args.gama, n)
        nmi, ncom = nmi_regioes(rot, cols), int(len(set(rot)))
        A = {nome: Am for nome, (_, Am, _) in redes_inf.items()}
        redes = {nome: matriz_pressao(Am) for nome, Am in A.items()}
        redes.update({nome: matriz_pressao(W) for nome, W in fixas.items()})
        prev += [dict(x, origem=T_str) for x in previsoes_origem(
            u, T, redes, config.HORIZONTES, familia=args.familia, params_ml=params)]
        for nome, (dirigida, Am, _) in redes_inf.items():
            info.append(dict(origem=T_str, rede=nome,
                             nmi_regioes=nmi if nome == "comunidade" else np.nan,
                             n_comunidades=ncom if nome == "comunidade" else np.nan,
                             **estatisticas_rede(Am, W_geo, W_reg)))
        print(f"origem {T_str}: arestas var={int(A['var'].sum())} var0={int(A['var0'].sum())} "
              f"{n['TE']}={int(A[n['TE']].sum())} {n['SIM']}={int(simetrizar(A[n['SIM']]).sum() / 2)} "
              f"comunidade={int(simetrizar(A['comunidade']).sum() / 2)} comunidades={ncom} NMI_regioes={nmi:.2f}",
              flush=True)

    P = enriquecer(pd.DataFrame(prev), u, origens)
    P.to_csv(SAIDA / "previsoes.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(info).to_csv(SAIDA / "redes_por_origem.csv", index=False, encoding="utf-8-sig")

    R = resumir(P)
    snap = R[R.modelo == "snaive"].set_index("h")["MASE"]
    R["razao_vs_snaive"] = [m / snap[h] if h in snap.index else np.nan for m, h in zip(R.MASE, R.h)]
    R.to_csv(SAIDA / "resumo_modelos.csv", index=False, encoding="utf-8-sig")
    por_estrato(P).to_csv(SAIDA / "resumo_por_estrato.csv", index=False, encoding="utf-8-sig")
    comp = comparar(P, COMPARACOES)
    comp.to_csv(SAIDA / "comparacoes_pareadas.csv", index=False, encoding="utf-8-sig")
    comparar_ap(P, PARES_AP).to_csv(SAIDA / "comparacoes_AP.csv", index=False, encoding="utf-8-sig")

    E = por_estado(P)
    E.to_csv(SAIDA / "estados_mase.csv", index=False, encoding="utf-8-sig")
    extremos(E).to_csv(SAIDA / "estados_extremos.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 200)
    print("\nRESUMO (MASE menor e melhor):")
    print(R.pivot(index="modelo", columns="h", values="MASE").round(3).to_string())
    print("\nCOMPARACOES (dif < 0 favorece A):")
    print(comp.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
