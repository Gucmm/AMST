# -*- coding: utf-8 -*-
"""Painel SINTETICO MINUSCULO, so para checar a execucao de ponta a ponta (Colab, CI, depuracao).

NAO e um experimento: nao tem estrutura de transmissao entre UFs (cada serie e AR(1) com sazonalidade
independente) e os resultados gerados com ele nao devem ser interpretados. O objetivo e testar o codigo.

Uso:  python testes/painel_smoke.py caminho_saida.csv
"""
import sys
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hepaexp.config import UFNOME


def gerar(semente=0, inicio="2007-01", fim="2016-12"):
    rng = np.random.default_rng(semente)
    meses = pd.date_range(inicio, fim, freq="MS")
    T, n = len(meses), len(UFNOME)
    sazo = np.sin(2 * np.pi * (meses.month.values[:, None] + rng.uniform(0, 12, n)) / 12)
    d = np.zeros((T, n))
    for t in range(1, T):
        d[t] = 0.5 * d[t - 1] + rng.normal(0, 0.15, n)
    u = np.log1p(np.exp(0.8 + 0.5 * sazo + d))
    return pd.DataFrame(u, index=meses.strftime("%Y-%m"), columns=list(UFNOME.values()))


if __name__ == "__main__":
    destino = Path(sys.argv[1])
    destino.parent.mkdir(parents=True, exist_ok=True)
    gerar().round(4).rename_axis("mes").to_csv(destino, encoding="utf-8-sig")
    print("painel sintetico minusculo gravado em", destino)
