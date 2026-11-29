# -*- coding: utf-8 -*-
"""Reprodutibilidade: uma semente-mestra (config.SEMENTE) e sementes derivadas, independentes, por componente.

Regras do pacote:
  1. Todo script chama fixar_sementes() no inicio (cobre random e o gerador legado do numpy).
  2. Todo sorteio usa um Generator criado por gerador(*chaves). As chaves (nome do componente, origem, rede...)
     geram uma sequencia de sementes independente por componente, derivada da semente-mestra com
     numpy.random.SeedSequence. Assim, mudar um componente nao muda os sorteios dos outros.
  3. LightGBM roda com deterministic=True e force_col_wise=True (resultado identico entre execucoes).

Limite conhecido: PYTHONHASHSEED so vale se definido antes do interpretador iniciar. O pacote nao usa hash()
de strings para resultados, e run_tudo.py define a variavel para os processos filhos.
"""
import random
import zlib
import numpy as np
from .config import SEMENTE


def fixar_sementes(semente: int = SEMENTE) -> None:
    random.seed(semente)
    np.random.seed(semente)          # so para codigo legado; o pacote usa geradores explicitos


def gerador(*chaves, semente: int = SEMENTE) -> np.random.Generator:
    """Generator reproduzivel e independente por chave. As chaves sao convertidas em inteiros estaveis (crc32),
    de modo que o resultado nao depende de PYTHONHASHSEED nem da ordem em que os componentes rodam."""
    chave = tuple(zlib.crc32(str(c).encode("utf-8")) for c in chaves)
    return np.random.default_rng(np.random.SeedSequence(semente, spawn_key=chave))
