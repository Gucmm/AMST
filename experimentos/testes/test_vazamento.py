# -*- coding: utf-8 -*-
"""Testes do pacote (versao 9). Rodar com:  python testes/test_vazamento.py

Cobre: vazamento temporal (previsoes nao usam dados posteriores a origem), valores conhecidos do BH,
redes inferidas probabilisticas (P = peso ** gama: monotonia e aninhamento em gama), controles positivo e
negativo da TE e do VAR, reprodutibilidade (sementes),
redes parametricas (blocos sem hub, populacional calibrado, combinado por uniao), populacao do Censo 2022,
estatisticas da rede e taxa de acerto por estado. Nao precisa de lightgbm (os testes usam familia='hib2').
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hepaexp.config import REGIOES
from hepaexp.dados import carregar_populacao
from hepaexp.sementes import gerador, fixar_sementes
from hepaexp.redes import (bh_qvalores, te_pvalores, peso_te, peso_similaridade, peso_var, rede_var,
                           probabilidade_de_peso, rede_probabilistica, amostrar_inferida,
                           correlacao_residuos, matriz_geografica, matriz_regional, estatisticas_rede,
                           matriz_pressao, probabilidade_bloco, matriz_bloco, probabilidade_populacional,
                           matriz_populacional, probabilidade_combinada, matriz_combinada, redes_parametricas,
                           rede_comunidade)
from hepaexp.validacao import previsoes_origem
from hepaexp.estados import por_estado, extremos

COLS = ["RO", "AC", "AM", "RR", "PA", "AP", "TO", "MA", "PI", "CE", "RN", "PB", "PE", "AL", "SE", "BA",
        "MG", "ES", "RJ", "SP", "PR", "SC", "RS", "MS", "MT", "GO", "DF"]


def _painel_aleatorio(n=6, T=120, semente=0):
    rng = np.random.default_rng(semente)
    idx = pd.date_range("2008-01", periods=T, freq="MS")
    cols = [f"U{i}" for i in range(n)]
    return pd.DataFrame(np.cumsum(rng.normal(0, 0.2, (T, n)), axis=0) + 2.0, index=idx, columns=cols)


def _acoplado(T=240, forca=0.8, semente=0):
    """A recebe de B com defasagem 1 (B -> A). C e D sao independentes. Sem sazonalidade."""
    rng = np.random.default_rng(semente)
    B = rng.normal(size=T)
    A = np.zeros(T)
    for t in range(1, T):
        A[t] = forca * B[t - 1] + 0.3 * rng.normal()
    C, D = rng.normal(size=T), rng.normal(size=T)
    idx = pd.date_range("2000-01", periods=T, freq="MS")
    return pd.DataFrame({"A": A, "B": B, "C": C, "D": D}, index=idx)


def _pop_ficticia():
    """Populacao fictícia para testes de propriedades (SP grande, RR pequena)."""
    p = {uf: 1.0 + i for i, uf in enumerate(COLS)}
    p["SP"], p["RR"] = 45.0, 0.6
    return pd.Series(p)


def test_bh_valores_conhecidos():
    q = bh_qvalores(np.array([0.01, 0.04, 0.03, 0.005]))
    assert np.allclose(q, [0.02, 0.04, 0.04, 0.02]), q
    print("ok: BH com valores conhecidos")


def test_gama_monotono_e_aninhado():
    """Mesmos pesos e mesma semente: mais gama, menos arestas, e a rede de gama maior esta contida na de gama menor."""
    rng = np.random.default_rng(3)
    P = rng.uniform(size=(10, 10))
    np.fill_diagonal(P, 0.0)
    W = peso_te(P)
    Rs = [rede_probabilistica(W, True, "2016-01", "te", gama=g) for g in (0.5, 1.0, 2.0, 4.0)]
    counts = [int(R.sum()) for R in Rs]
    assert counts == sorted(counts, reverse=True), counts
    for a, b in zip(Rs, Rs[1:]):
        assert np.all(b <= a), "aninhamento: gama maior contido no menor"
    assert all(np.all(np.diag(R) == 0) for R in Rs)
    print("ok: gama monotono (mais gama, menos arestas), aninhado, sem laco", counts)


def test_similaridade_probabilistica_simetrica():
    """Rede nao dirigida: amostra simetrica, sem laco; sem limite de numero (so probabilidade)."""
    R = correlacao_residuos(_painel_aleatorio(n=8, T=60, semente=1))
    for g in (0.5, 2.0):
        A = rede_probabilistica(peso_similaridade(R), False, "2016-01", "sim", gama=g)
        assert np.array_equal(A, A.T) and np.all(np.diag(A) == 0)
    assert int(rede_probabilistica(peso_similaridade(R), False, "2016-01", "sim", gama=0.5).sum()) >= \
        int(rede_probabilistica(peso_similaridade(R), False, "2016-01", "sim", gama=8.0).sum())
    print("ok: similaridade probabilistica, simetrica e sem laco")


def test_te_controle_negativo_poucos_pares_significativos():
    """Series independentes: com BH a 5% quase nenhum par deve ser significativo (falso positivo controlado)."""
    from hepaexp.redes import bh_qvalores as bh
    rng = np.random.default_rng(7)
    u = pd.DataFrame(rng.normal(size=(200, 8)), index=pd.date_range("2000-01", periods=200, freq="MS"),
                     columns=[f"V{i}" for i in range(8)])
    _, P = te_pvalores(u)
    off = ~np.eye(8, dtype=bool)
    n_sig = int((bh(P[off]) < 0.05).sum())
    assert n_sig <= 2, n_sig
    print("ok: TE, controle negativo (series independentes):", n_sig, "pares com q < 0,05")


def test_te_controle_positivo_direcao():
    """A recebe de B (B -> A): a aresta mais forte deve estar na direcao certa e nao na contraria."""
    u = _acoplado()
    _, P = te_pvalores(u)
    W = rede_probabilistica(peso_te(P), True, "2016-01", "te", gama=1.0)
    iA, iB = list(u.columns).index("A"), list(u.columns).index("B")
    assert W[iA, iB] == 1.0 and W[iB, iA] == 0.0, W
    print("ok: TE, controle positivo com direcao correta (B -> A), amostra probabilistica")


def test_var_controle_positivo_direcao():
    """O peso do VAR (|coeficiente|) deve ser maior na direcao verdadeira B -> A do que na contraria."""
    u = _acoplado(T=240)
    W = rede_var(u, covariavel_comum=False)
    iA, iB = list(u.columns).index("A"), list(u.columns).index("B")
    assert W[iA, iB] > 0 and W[iA, iB] > W[iB, iA], W
    assert 0.0 <= W.min() and W.max() <= 1.0
    print("ok: VAR, controle positivo (peso de B -> A maior que o de A -> B)")


def test_vazamento_previsoes():
    """Mudar os valores DEPOIS da origem T nao pode alterar nenhuma previsao em T."""
    u = _painel_aleatorio(n=6, T=120, semente=2)
    T = pd.Timestamp("2016-01-01")
    cols = list(u.columns)
    W = matriz_geografica(cols)
    Pm = matriz_pressao(W)
    futuro = u.loc[T + pd.DateOffset(months=1):].copy()
    u_alt = u.copy()
    u_alt.loc[futuro.index] = futuro.values * 0 + 5.0
    kw = dict(familia="hib2", base_hib="media3c", janela_hib=36)
    p1 = previsoes_origem(u, T, {"geo": Pm}, (1, 3, 6), **kw)
    p2 = previsoes_origem(u_alt, T, {"geo": Pm}, (1, 3, 6), **kw)
    a = pd.DataFrame(p1).pred.values
    b = pd.DataFrame(p2).pred.values
    assert np.allclose(a, b), np.abs(a - b).max()
    print("ok: previsoes em T nao dependem de dados posteriores a T")


def test_blocos_sem_hub_e_monotonos():
    """Sem hub: SP nao e ligada a todos. p = 0 zera a rede; p_in = 1 liga todo par de regiao ou fronteira;
    p_out = 0 nao cria aresta fora de regiao e fronteira; mais p, mais arestas (acoplamento monotono)."""
    reg = {uf: r for r, ufs in REGIOES.items() for uf in ufs}
    G = matriz_geografica(COLS) > 0
    h = COLS.index("SP")
    assert int(matriz_bloco(COLS, 0.0, 0.0).sum()) == 0
    W1 = matriz_bloco(COLS, 1.0, 0.0)
    for i in range(27):
        for j in range(27):
            if i != j and (reg[COLS[i]] == reg[COLS[j]] or G[i, j]):
                assert W1[i, j] == 1.0, "p_in = 1: todo par de regiao ou fronteira tem link"
            if W1[i, j]:
                assert reg[COLS[i]] == reg[COLS[j]] or G[i, j], "p_out = 0: so regiao ou fronteira"
    assert int(matriz_bloco(COLS, 0.4, 0.10)[h].sum()) < 26, "SP nao deve estar ligada a todos"
    assert np.array_equal(matriz_bloco(COLS, 0.4, 0.10), matriz_bloco(COLS, 0.4, 0.10)), "fixa pela semente"
    assert np.all(matriz_bloco(COLS, 0.5, 0.10) >= matriz_bloco(COLS, 0.3, 0.10)), "monotono em p_in"
    print("ok: blocos sem hub (fixos, monotonos, p_out = 0 respeita regiao e fronteira)")


def test_bloco_dois_sorteios_quando_regiao_e_fronteira():
    """Par de mesma regiao E fronteira: probabilidade 1 - (1 - p_in)^2 (dois sorteios, basta um)."""
    reg = {uf: r for r, ufs in REGIOES.items() for uf in ufs}
    G = matriz_geografica(COLS) > 0
    Q = probabilidade_bloco(COLS, 0.3, 0.10)
    par = next((i, j) for i in range(27) for j in range(27)
               if i != j and reg[COLS[i]] == reg[COLS[j]] and G[i, j])
    assert abs(Q[par] - (1 - 0.7 ** 2)) < 1e-12, Q[par]
    print("ok: bloco, par de regiao e fronteira tem p = 1 - (1 - p_in)^2")


def test_populacional_c_controla_probabilidade():
    """p_ij = min(1, c s_i s_j): sem calibracao para um numero de arestas. c maior, p maior; mais populoso, mais p."""
    pop = _pop_ficticia()
    Q4 = probabilidade_populacional(COLS, 4.0, pop)
    Q8 = probabilidade_populacional(COLS, 8.0, pop)
    assert np.all(Q8 >= Q4 - 1e-12), "monotono em c"
    assert np.all(Q8 <= 1.0) and np.allclose(Q8, Q8.T)
    assert Q8[COLS.index("SP"), COLS.index("MG")] >= Q8[COLS.index("RR"), COLS.index("AP")], "SP-MG > RR-AP"
    s_ = pop / pop.max()
    i, j = COLS.index("SP"), COLS.index("MG")
    assert abs(Q8[i, j] - min(1.0, 8.0 * s_["SP"] * s_["MG"])) < 1e-12
    print("ok: populacional, p = min(1, c s_i s_j): monotono em c, mais populosos mais provaveis")


def test_combinado_e_uniao_dos_dois():
    pop = _pop_ficticia()
    Qp = probabilidade_populacional(COLS, 4.0, pop)
    Qb = probabilidade_bloco(COLS, 0.3, 0.10)
    Qc = probabilidade_combinada(COLS, 4.0, 0.3, 0.10, pop)
    assert np.allclose(Qc, 1 - (1 - Qp) * (1 - Qb)) and np.all(Qc >= np.maximum(Qp, Qb) - 1e-12)
    print("ok: combinado = 1 - (1 - p_pop)(1 - p_bloco) (noisy-OR)")


def test_redes_parametricas_fixas():
    pop = carregar_populacao()
    A = redes_parametricas(COLS, pop)
    B = redes_parametricas(COLS, pop)
    assert set(A) == set(B) and all(np.array_equal(A[k][1], B[k][1]) for k in A)
    assert all(np.array_equal(W, W.T) for _, W in A.values())
    print("ok: redes parametricas fixas (mesmas arestas em duas chamadas)")


def test_reprodutibilidade():
    """Mesma chave, mesma semente: mesmos sorteios; chaves diferentes: sorteios diferentes; independe da ordem."""
    a = gerador("rede", "2016-01", "te").random(5)
    b = gerador("rede", "2016-01", "te").random(5)
    c = gerador("rede", "2016-07", "te").random(5)
    d = gerador("rede", "2016-01", "sim").random(5)
    assert np.array_equal(a, b) and not np.array_equal(a, c) and not np.array_equal(a, d)
    P = np.full((8, 8), 0.5); np.fill_diagonal(P, 0.0)
    r1 = rede_probabilistica(P, False, "2016-01", "sim", gama=1.0)
    fixar_sementes(123); fixar_sementes(42)
    r2 = rede_probabilistica(P, False, "2016-01", "sim", gama=1.0)
    assert np.array_equal(r1, r2), "mesma origem e rede: mesma realizacao"
    r3 = rede_probabilistica(P, False, "2016-07", "sim", gama=1.0)
    assert not np.array_equal(r1, r3), "origens diferentes: realizacoes diferentes"
    print("ok: reprodutibilidade (chaves estaveis, independentes por componente)")


def test_normalizacao_por_no_sem_vazamento_e_invertivel():
    """Media e desvio por UF usam so dados ate T; normalizar e desnormalizar devolvem a serie original."""
    from hepaexp.normalizacao import parametros_no, normalizar, desnormalizar_serie
    u = _painel_aleatorio(n=6, T=120, semente=5)
    T = pd.Timestamp("2016-01-01")
    mu, sd = parametros_no(u, T)
    u_alt = u.copy()
    u_alt.loc[T + pd.DateOffset(months=1):] = 999.0          # futuro muito diferente
    mu2, sd2 = parametros_no(u_alt, T)
    assert np.allclose(mu, mu2) and np.allclose(sd, sd2), "parametros dependem do futuro"
    un = normalizar(u, mu, sd)
    back = desnormalizar_serie(un[list(u.columns)].loc[T].values, list(u.columns), mu, sd)
    assert np.allclose(back, u.loc[T].values), "inversao falhou"
    print("ok: normalizacao por no usa so dados ate T e e invertivel")


def test_populacao_censo_2022():
    pop = carregar_populacao()
    assert len(pop) == 27 and int(pop.sum()) == 203080756, int(pop.sum())
    assert int(pop["SP"]) == 44411238
    print("ok: populacao 2022 (27 UFs; soma = 203.080.756 do Censo 2022)")


def test_estatisticas_rede_geo_e_regional():
    Wg = matriz_geografica(COLS)
    Wr = matriz_regional(COLS)
    s = estatisticas_rede(Wg, Wg, Wr)
    assert s["frac_arestas_geo"] == 1.0 and s["reciprocidade"] == 1.0 and abs(s["jaccard_geo"] - 1.0) < 1e-12
    assert int(Wg.sum()) > 0
    print("ok: estatisticas da rede geografica (fracao em fronteira = 1, reciprocidade = 1)")


def test_comunidade_pesos_so_dentro():
    R = correlacao_residuos(_painel_aleatorio(n=8, T=80, semente=4))
    W, rot = rede_comunidade(R, list(range(8)))
    mesma = rot[:, None] == rot[None, :]
    assert np.all(W[~mesma] == 0), "peso fora da comunidade deve ser zero"
    print("ok: comunidade, pesos so dentro da comunidade")


def test_taxa_acerto_por_estado():
    rows = []
    for o in ("2015-06", "2015-12"):
        for h in (1,):
            for uf, e_m, e_r in (("SP", 0.5, 1.0), ("AM", 2.0, 1.0)):
                rows.append(dict(origem=o, h=h, uf=uf, modelo="media3", erro_mase=e_r))
                rows.append(dict(origem=o, h=h, uf=uf, modelo="modelo_x", erro_mase=e_m))
    P = pd.DataFrame(rows)
    E = por_estado(P, ref="media3")
    sp = E[(E.modelo == "modelo_x") & (E.uf == "SP")].iloc[0]
    am = E[(E.modelo == "modelo_x") & (E.uf == "AM")].iloc[0]
    assert sp.taxa_acerto_vs_ref == 1.0 and am.taxa_acerto_vs_ref == 0.0
    assert am.rank_erro == 1 and sp.rank_erro == 2
    X = extremos(E, k=1)
    assert X.iloc[0].UFs_mais_erram.startswith("AM")
    print("ok: taxa de acerto por UF e ranking de erro")


def test_visualizacao_dados():
    """Erro acumulado, ranking de estados e centroides: valores conhecidos em um caso pequeno."""
    from hepaexp.visualizacao import erro_acumulado_por_uf, ranking_estados, estados_destaque, serie_erro_global
    rows = []
    for o in ("2015-06", "2015-12"):
        for uf, e_a, e_b in (("SP", 2.0, 0.5), ("AM", 0.5, 0.5), ("RO", 1.0, 3.0)):
            for mod, e in (("A", e_a), ("B", e_b)):
                rows.append(dict(origem=o, h=3, uf=uf, modelo=mod, erro_mase=e, alvo=pd.Timestamp(o + "-01")))
    P = pd.DataFrame(rows)
    acc = erro_acumulado_por_uf(P, 3)
    assert acc.loc["SP", "A"] == 4.0 and acc.loc["AM", "B"] == 1.0
    R = ranking_estados(P, 3)
    assert R.index[0] == "RO" or R.index[0] == "SP"
    pior, melhor = estados_destaque(P, 3)
    assert melhor == "AM" and pior in ("SP", "RO")
    medio, acum = serie_erro_global(P, 3)
    assert np.allclose(acum.iloc[-1].values, medio.sum().values)
    from hepaexp.visualizacao import centroides_uf
    c = centroides_uf()
    assert len(c) == 27 and -75 < c["AM"][0] < -55
    print("ok: erro acumulado, ranking de estados e centroides")


def main():
    testes = [v for k, v in globals().items() if k.startswith("test_") and callable(v)]
    for t in testes:
        t()
    print(f"\n{len(testes)} testes passaram.")


if __name__ == "__main__":
    main()
