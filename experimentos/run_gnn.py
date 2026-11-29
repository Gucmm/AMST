# -*- coding: utf-8 -*-
"""Modelos de grafo-temporais (GConvGRU, DCRNN, EpiGNN, Gmamba) x TODAS as redes do projeto.

Etapa 1 (validacao, origens 2013-06 e 2014-06): para cada (arquitetura, rede), escolhe a configuracao de
config.GRADE_GNN (hidden x lookback) com menor MASE medio. So dados ate 2014-12 entram.
Etapa 2 (teste, 17 origens): cada (arquitetura, rede) roda com a configuracao escolhida. Inclui o controle sem rede
(matriz zero) e as medias de referencia (media de 3 meses e sazonal ingenuo).

Saidas em --saida (padrao resultados/):
  grade_gnn.csv              MASE de validacao por (arquitetura, rede, configuracao) e configuracao escolhida
  resumo_gnn.csv             MASE, AP de surto e razao contra o sazonal ingenuo por modelo e horizonte
  matriz_gnn_mase.csv        MASE por rede (linhas) x arquitetura (colunas), por horizonte (modelos x redes)
  comparacoes_gnn.csv        diferenca de MASE: cada rede contra o sem rede, na mesma arquitetura (IC e DM)
  previsoes_gnn.csv          previsoes brutas
  estados_gnn_mase.csv       MASE por UF

Uso:
  python run_gnn.py                                              # completo
  python run_gnn.py --painel X.csv --origens 2013-06,2014-06 --saida pasta/   # teste pequeno
"""
import argparse
import sys
import warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hepaexp import config
from hepaexp.sementes import fixar_sementes
from hepaexp.dados import carregar_painel, carregar_populacao
from hepaexp.redes import matriz_geografica, matriz_regional, redes_parametricas, estatisticas_rede
from hepaexp.modelos import prever_media3, prever_snaive
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from hepaexp.gnn import tarefa_gnn, iniciar_worker, N_WORKERS, DEVICE
from hepaexp.avaliacao import enriquecer, resumir, comparar
from hepaexp.estados import por_estado
from run_limiares import construir_redes_origem


def redes_todas(u, T_str, cols, fixas, semente):
    """Todas as redes da origem (inferidas, parametricas e controles) + sem rede (matriz zero)."""
    treino = u.loc[:pd.Timestamp(T_str + "-01")]
    redes = construir_redes_origem(treino, cols, fixas, T_str, semente=semente)
    out = {nome: (d["A"] > 0).astype(float) for nome, d in redes.items()}
    out["sem_rede"] = np.zeros((len(cols), len(cols)))
    return out


def executar(tarefas):
    """Roda as tarefas em paralelo (N_WORKERS processos; spawn, necessario com CUDA). Mantem a ordem."""
    print(f"  {len(tarefas)} tarefas, {N_WORKERS} workers, dispositivo {DEVICE}", flush=True)
    with ProcessPoolExecutor(max_workers=N_WORKERS, mp_context=mp.get_context("spawn"),
                             initializer=iniciar_worker) as ex:
        return list(ex.map(tarefa_gnn, tarefas, chunksize=1))


def tarefas_origem(u, T_str, redes, configs):
    return [dict(u=u, origem=T_str, A=redes[rede], arq=arq, rede=rede, cfg=cfg)
            for (arq, rede), cfg in configs.items()]


def linhas_de(u, resultados, horizontes=config.HORIZONTES):
    ufs = list(u.columns)
    linhas = []
    for r in resultados:
        T = pd.Timestamp(r["origem"] + "-01")
        for h in horizontes:
            real = u.shift(-h).loc[T]
            for k, uf in enumerate(ufs):
                linhas.append(dict(origem=r["origem"], h=h, uf=uf, modelo=f"{r['arq']}_{r['rede']}",
                                   real=float(real[uf]), pred=float(r["pred"][h][k])))
    return linhas


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--painel", default=str(config.ARQ_PAINEL))
    ap.add_argument("--origens", default=None)
    ap.add_argument("--saida", default=str(config.SAIDA))
    args = ap.parse_args()
    s_ = config.SEMENTE
    fixar_sementes(s_)
    S = Path(args.saida)
    S.mkdir(parents=True, exist_ok=True)
    origens = args.origens.split(",") if args.origens else config.ORIGENS
    origens_val = [o for o in config.ORIGENS_VALIDACAO] if not args.origens else [o for o in args.origens.split(",")]

    u = carregar_painel(args.painel)
    cols = list(u.columns)
    fixas = {nome: ("parametrica", W) for nome, (_, W) in
             redes_parametricas(cols, carregar_populacao(), semente=s_).items()}
    fixas["regional"] = ("controle", matriz_regional(cols))
    fixas["geo"] = ("controle", matriz_geografica(cols))

    # ---- etapa 1: validacao (so alvos ate 2014-12)
    tarefas = []
    nomes_redes = list(redes_todas(u, origens_val[0], cols, fixas, s_))
    for T_str in origens_val:
        redes = redes_todas(u, T_str, cols, fixas, s_)
        configs = {(arq, rede): cfg for arq in config.ARQUITETURAS_GNN if arq not in config.ARQUITETURAS_PESADAS
                   for rede in redes for cfg in config.GRADE_GNN}
        tarefas += tarefas_origem(u, T_str, redes, configs)
    resultados = executar(tarefas)
    val_rows = [dict(x, cfg=str(r["cfg"])) for r in resultados for x in linhas_de(u, [r])]
    V = enriquecer(pd.DataFrame(val_rows), u, origens_val)
    V["arq"] = V.modelo.str.split("_", n=1).str[0]
    V["rede"] = V.modelo.str.split("_", n=1).str[1]
    G = V.groupby(["arq", "rede", "cfg"]).erro_mase.mean().rename("MASE_validacao").reset_index()
    escolhida = {}
    for (arq, rede), g in G.groupby(["arq", "rede"]):
        melhor = g.sort_values("MASE_validacao").iloc[0]
        escolhida[(arq, rede)] = next(c for c in config.GRADE_GNN if str(c) == melhor.cfg)
    for arq in config.ARQUITETURAS_PESADAS:
        for rede in nomes_redes:
            escolhida[(arq, rede)] = config.CFG_FIXA_PESADA
    G["escolhida"] = [escolhida.get((a, r)) == next(c for c in config.GRADE_GNN if str(c) == k)
                      for a, r, k in zip(G.arq, G.rede, G.cfg)]
    G.to_csv(S / "grade_gnn.csv", index=False, encoding="utf-8-sig")
    print("configuracoes escolhidas (validacao):", len(escolhida), flush=True)

    # ---- etapa 2: teste com a configuracao escolhida
    rows = []
    for T_str in origens:
        T = pd.Timestamp(T_str + "-01")
        redes = redes_todas(u, T_str, cols, fixas, s_)
        rows += linhas_de(u, executar(tarefas_origem(u, T_str, redes, escolhida)))
        for uf_i, uf in enumerate(cols):
            for h in config.HORIZONTES:
                real = float(u.shift(-h).loc[T][uf])
                rows.append(dict(origem=T_str, h=h, uf=uf, modelo="media3",
                                 real=real, pred=float(prever_media3(u, T)[uf])))
                rows.append(dict(origem=T_str, h=h, uf=uf, modelo="snaive",
                                 real=real, pred=float(prever_snaive(u, T, h)[uf])))
        print(f"teste {T_str} feito", flush=True)

    P = enriquecer(pd.DataFrame(rows), u, origens)
    P.to_csv(S / "previsoes_gnn.csv", index=False, encoding="utf-8-sig")

    R = resumir(P)
    snap = R[R.modelo == "snaive"].set_index("h")["MASE"]
    R["razao_vs_snaive"] = [m / snap[h] for m, h in zip(R.MASE, R.h)]
    R.to_csv(S / "resumo_gnn.csv", index=False, encoding="utf-8-sig")

    M = R[R.modelo.str.contains("_")].copy()
    M["arq"] = M.modelo.str.split("_", n=1).str[0]
    M["rede"] = M.modelo.str.split("_", n=1).str[1]
    M.pivot_table(index="rede", columns=["h", "arq"], values="MASE").round(4).to_csv(
        S / "matriz_gnn_mase.csv", encoding="utf-8-sig")

    pares = [(f"{a}_{r}", f"{a}_sem_rede") for a in config.ARQUITETURAS_GNN for r in nomes_redes
             if r != "sem_rede"]
    pares += [(f"{a}_sem_rede", "media3") for a in config.ARQUITETURAS_GNN]
    comparar(P, pares, semente=s_).to_csv(S / "comparacoes_gnn.csv", index=False, encoding="utf-8-sig")

    E = por_estado(P)
    E.to_csv(S / "estados_gnn_mase.csv", index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 220)
    print("\nMASE (h = 3) por rede x arquitetura:")
    print(M[M.h == 3].pivot(index="rede", columns="arq", values="MASE").round(3).to_string())


if __name__ == "__main__":
    main()
