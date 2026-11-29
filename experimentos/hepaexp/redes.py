# -*- coding: utf-8 -*-
"""Redes entre UFs (versao 9). Cada funcao usa SO a janela de treino que recebe.

Redes inferidas (dependem de dados ate T), com limiar fixo testado em grade (alfa para a TE, tau para a similaridade).
  rede_var                      VAR esparso (lasso por equacao, CV temporal), direcionado, com covariavel opcional.
  te_pvalores                   transfer entropy direcionada (q = 3) e p-valor qui-quadrado de cada par.
  rede_te_limiar                arestas dirigidas com q-valor BH < alfa (limiar fixo, grade).
  rede_similaridade_limiar      arestas simetricas com correlacao de residuos >= tau (limiar fixo, grade).
  rede_comunidade               Louvain sobre correlacoes positivas de residuos; peso = correlacao dentro da comunidade.

Redes parametricas (nao usam incidencia; sorteio com semente fixa, mesma semente para todas):
  probabilidade_bloco / matriz_bloco                 mesma regiao OU fronteira: p_in; demais pares: p_out. SP nao e hub.
  probabilidade_populacional / matriz_populacional   p_ij = min(1, c s_i s_j), s = populacao / max; c pelo alvo.
  probabilidade_combinada / matriz_combinada         uniao (noisy-OR): 1 - (1 - p_pop)(1 - p_bloco).

Controles fixos: matriz_geografica (fronteira terrestre) e matriz_regional (mesma regiao do IBGE).
A similaridade de residuos e controle de agrupamento, nao rede de interacao.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV
from sklearn.model_selection import TimeSeriesSplit
from scipy.stats import chi2
import networkx as nx
from sklearn.metrics import normalized_mutual_info_score
from .config import (VIZ_SIGLA, REGIOES, PERIODO_SAZONAL, SEMENTE, RESOLUCAO_COMUNIDADE, PERM_B,
                     BLOCO_P_IN, BLOCO_P_OUT, POP_C, COMB_P_IN, COMB_P_OUT, COMB_C, GAMA_PRINCIPAL)
from .sementes import gerador


# ---------------------------------------------------------------- controles fixos

def _regiao_e_fronteira(colunas):
    reg = {uf: r for r, ufs in REGIOES.items() for uf in ufs}
    rot = np.array([reg.get(c, "?") for c in colunas])
    mesma = rot[:, None] == rot[None, :]
    geo = matriz_geografica(colunas) > 0
    return mesma, geo


def matriz_geografica(colunas) -> np.ndarray:
    idx = {c: i for i, c in enumerate(colunas)}
    W = np.zeros((len(colunas), len(colunas)))
    for u, vs in VIZ_SIGLA.items():
        for v in vs:
            if u in idx and v in idx:
                W[idx[u], idx[v]] = W[idx[v], idx[u]] = 1.0
    return W


def matriz_regional(colunas) -> np.ndarray:
    """Rede de blocos: aresta entre UFs da mesma regiao do IBGE (sem laco proprio)."""
    mesma, _ = _regiao_e_fronteira(colunas)
    W = mesma.astype(float)
    np.fill_diagonal(W, 0.0)
    return W


# ---------------------------------------------------------------- transformacoes (so treino)

def _residuos(u_treino: pd.DataFrame, transformacao: str) -> pd.DataFrame:
    if transformacao == "sazonal_tendencia":
        # tendencia = media movel centrada de 13 meses; sazonalidade = media por mes do componente sem tendencia
        tend = u_treino.rolling(PERIODO_SAZONAL + 1, center=True).mean()
        sem_tend = u_treino - tend
        sazonal = sem_tend.groupby(sem_tend.index.month).transform("mean")
        return (sem_tend - sazonal).dropna()
    if transformacao == "sazonal_mes":
        # causal: remove so o perfil mensal de cada UF (calculado no treino); mantem o choque comum
        return u_treino - u_treino.groupby(u_treino.index.month).transform("mean")
    if transformacao == "sazonal_mes_comum":
        # causal: so o perfil mensal (calculado no treino) e removido, depois a media entre UFs de cada mes
        r = u_treino - u_treino.groupby(u_treino.index.month).transform("mean")
        return r.sub(r.mean(axis=1), axis=0)
    raise ValueError(transformacao)


# ---------------------------------------------------------------- VAR esparso (direcionado)

def _projecao_ortogonal(X, M):
    beta, *_ = np.linalg.lstsq(M, X, rcond=None)
    return X - M @ beta


def _preparar_var(u_treino, transformacao, defasagens, covariavel_comum):
    """Matrizes residualizadas (Frisch-Waugh) para o VAR: Yr (T', n), Zr (T', n*L)."""
    V = _residuos(u_treino, transformacao).values
    T, n = V.shape
    L = defasagens
    Y = V[L:]
    Z = np.hstack([V[L - l: T - l] for l in range(1, L + 1)])
    Mcols = [np.ones(T - L)]
    if covariavel_comum:
        cm = V.mean(axis=1)
        for l in range(1, L + 1):
            Mcols.append(cm[L - l: T - l])
    M = np.column_stack(Mcols)
    return _projecao_ortogonal(Y, M), _projecao_ortogonal(Z, M), n, L


def coeficientes_var(u_treino: pd.DataFrame, transformacao="sazonal_tendencia", defasagens=1,
                     covariavel_comum=True, cv=4) -> np.ndarray:
    """B[i, j] = maior |coeficiente| de z_j defasado na equacao de z_i (lasso com CV temporal)."""
    Yr, Zr, n, L = _preparar_var(u_treino, transformacao, defasagens, covariavel_comum)
    if Yr.shape[0] <= cv + 5:
        raise ValueError("serie curta demais para o VAR")
    tscv = TimeSeriesSplit(n_splits=cv)
    B = np.zeros((n, n))
    for i in range(n):
        m = LassoCV(cv=tscv, fit_intercept=False, max_iter=5000)
        m.fit(Zr, Yr[:, i])
        B[i] = np.abs(m.coef_.reshape(L, n)).max(axis=0)
    np.fill_diagonal(B, 0.0)
    return B


# ---------------------------------------------------------------- transfer entropy (direcionada)

def _discretizar(x: np.ndarray, q: int) -> np.ndarray:
    """Quantis iguais (q classes), por serie. Ordinal, sem suposicao de distribuicao."""
    cortes = np.quantile(x, np.linspace(0, 1, q + 1)[1:-1])
    return np.searchsorted(cortes, x, side="right").astype(np.int64)


def te_discreta(x: np.ndarray, y: np.ndarray, q: int = 3) -> float:
    """TE(y -> x) com historia de 1 passo, em nats, para series ja discretizadas em q classes."""
    xf, xp, yp = x[1:], x[:-1], y[:-1]
    idx = (xf * q + xp) * q + yp
    c = np.bincount(idx, minlength=q ** 3).reshape(q, q, q).astype(float)   # [xf, xp, yp]
    N = c.sum()
    c_xp_yp = c.sum(axis=0)
    c_xf_xp = c.sum(axis=2)
    c_xp = c.sum(axis=(0, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        num = c * c_xp[None, :, None]
        den = c_xp_yp[None, :, :] * c_xf_xp[:, :, None]
        termos = np.where(c > 0, (c / N) * np.log(num / den), 0.0)
    return float(termos.sum())


def te_pvalores(u_treino: pd.DataFrame, transformacao="sazonal_mes_comum", q=3, B=PERM_B, semente=SEMENTE):
    """E[i, j] = TE(j -> i) e P[i, j] = p-valor por PERMUTACAO (deslocamento circular da fonte j).

    Nulo: a fonte j nao traz informacao sobre o alvo i alem da propria dinamica. Para cada fonte j, B
    deslocamentos circulares com atraso aleatorio entre 12 e T - 12 meses (preservam a autocorrelacao da fonte
    e quebram o alinhamento com o alvo). P = (1 + #{nulos >= observado}) / (B + 1); o minimo possivel e 1/(B+1).
    Os mesmos deslocamentos valem para todos os alvos, o que torna a comparacao pareada entre alvos.
    """
    R = _residuos(u_treino, transformacao).values
    T, n = R.shape
    D = np.column_stack([_discretizar(R[:, j], q) for j in range(n)])
    rng = gerador("te_permutacao", semente=semente)
    deslocs = rng.integers(12, T - 12, size=B)
    E = np.zeros((n, n))
    P = np.ones((n, n))
    for j in range(n):
        fontes = [np.roll(D[:, j], d) for d in deslocs]
        for i in range(n):
            if i == j:
                continue
            obs = te_discreta(D[:, i], D[:, j], q)
            nulos = np.array([te_discreta(D[:, i], f, q) for f in fontes])
            E[i, j] = obs
            P[i, j] = (1 + np.sum(nulos >= obs)) / (B + 1)
    return E, P


# ---------------------------------------------------------------- similaridade por correlacao de residuos

def correlacao_residuos(u_treino: pd.DataFrame) -> np.ndarray:
    """Correlacao de Pearson entre os RESIDUOS sazonais das UFs (perfil mensal de cada UF removido, sem
    fator comum). Mantem o choque nacional, que aparece como correlacao entre residuos. Diagonal = 1.
    Series sem variancia recebem correlacao 0."""
    R = _residuos(u_treino, "sazonal_mes").values
    C = np.nan_to_num(np.corrcoef(R.T), nan=0.0)
    return (C + C.T) / 2                      # simetria exata (erro de ponto flutuante)


def rede_comunidade(R: np.ndarray, cols, semente=SEMENTE, resolucao=RESOLUCAO_COMUNIDADE):
    """Modelo de comunidades: Louvain sobre as correlacoes POSITIVAS de residuos. Dentro de cada comunidade,
    cada par recebe como peso sua correlacao (valor do link); entre comunidades o peso e zero.

    Devolve (W ponderada simetrica, rotulos das comunidades). Sem dados posteriores a T: R vem do treino.
    """
    n = R.shape[0]
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for i in range(n):
        for j in range(i + 1, n):
            if R[i, j] > 0:
                G.add_edge(i, j, weight=float(R[i, j]))
    comunidades = nx.community.louvain_communities(G, weight="weight", resolution=resolucao, seed=semente)
    rot = np.zeros(n, dtype=int)
    for k, c in enumerate(comunidades):
        for i in c:
            rot[i] = k
    mesma = rot[:, None] == rot[None, :]
    W = np.where(mesma & (R > 0), R, 0.0)
    np.fill_diagonal(W, 0.0)
    return W, rot


def nmi_regioes(rotulos, cols) -> float:
    """Concordancia (NMI) entre as comunidades e as cinco regioes do IBGE."""
    reg = {uf: r for r, ufs in REGIOES.items() for uf in ufs}
    y = [reg.get(c, "?") for c in cols]
    return float(normalized_mutual_info_score(y, rotulos))


# ---------------------------------------------------------------- redes parametricas (sem incidencia)

def probabilidade_bloco(colunas, p_in, p_out) -> np.ndarray:
    """P(aresta) por par. Mesma regiao OU fronteira: p_in. As duas coisas: 1 - (1 - p_in)^2 (dois sorteios
    independentes, basta um dar certo). Demais pares: p_out. SP nao tem papel especial."""
    mesma, geo = _regiao_e_fronteira(colunas)
    Q = np.where(mesma & geo, 1 - (1 - p_in) ** 2, np.where(mesma | geo, p_in, p_out)).astype(float)
    np.fill_diagonal(Q, 0.0)
    return Q


def amostrar_rede(Q: np.ndarray, semente=SEMENTE) -> np.ndarray:
    """Uma realizacao: aresta (i, j) se U_ij < Q_ij, com U simetrico e fixo pela semente. Com a mesma semente,
    probabilidade maior gera rede que contem a de probabilidade menor (acoplamento monotono)."""
    n = Q.shape[0]
    rng = np.random.default_rng(semente)
    U = np.triu(rng.random((n, n)), 1)
    U = U + U.T
    A = (U < Q) & ~np.eye(n, dtype=bool)
    return A.astype(float)


def matriz_bloco(colunas, p_in, p_out, semente=SEMENTE) -> np.ndarray:
    return amostrar_rede(probabilidade_bloco(colunas, p_in, p_out), semente)


def nome_bloco(p_in):
    return f"bloco_in{p_in:.1f}"


# ---------------------------------------------------------------- correcao de multiplicidade

def bh_qvalores(p: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg (q-valores monotonicos). p 1D."""
    p = np.asarray(p, float)
    m = len(p)
    ordem = np.argsort(p)
    q = p[ordem] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m)
    out[ordem] = np.minimum(q, 1.0)
    return out


# ---------------------------------------------------------------- utilidades e descricao da rede

def simetrizar(W: np.ndarray) -> np.ndarray:
    """Aresta nao direcionada se houver qualquer direcao."""
    return np.maximum(W, W.T)


def jaccard(A: np.ndarray, B: np.ndarray) -> float:
    """Jaccard das arestas NAO direcionadas (triangulo superior)."""
    a = np.triu(simetrizar(A), 1) > 0
    b = np.triu(simetrizar(B), 1) > 0
    uniao_ = (a | b).sum()
    return float((a & b).sum() / uniao_) if uniao_ else np.nan


def estatisticas_rede(W: np.ndarray, W_geo: np.ndarray, W_reg: np.ndarray) -> dict:
    """Descreve a rede sem comparar com nenhuma outra: tamanho, reciprocidade e sobreposicao com a geografia.

    frac_arestas_geo: fracao das arestas que sao fronteira terrestre. densidade_geo e a fracao de pares que sao
    fronteira; se frac_arestas_geo > densidade_geo, a rede tem mais fronteira do que o acaso.
    """
    n = W.shape[0]
    off = ~np.eye(n, dtype=bool)
    A = W > 0
    dirigidas = int(A[off].sum())
    und = np.triu(np.maximum(A, A.T), 1)
    m = int(und.sum())
    geo = np.triu(simetrizar(W_geo) > 0, 1)
    reg = np.triu(W_reg > 0, 1)
    pares = n * (n - 1) / 2
    pesos = W[off & (W != 0)]
    return dict(arestas_dirigidas=dirigidas, arestas_nao_dirigidas=m,
                peso_medio=float(pesos.mean()) if pesos.size else np.nan,
                densidade_dirigida=dirigidas / (n * (n - 1)),
                reciprocidade=(int((A & A.T)[off].sum()) / dirigidas) if dirigidas else np.nan,
                frac_arestas_geo=(int((und & geo).sum()) / m) if m else np.nan,
                densidade_geo=float(geo.sum() / pares),
                frac_arestas_mesma_regiao=(int((und & reg).sum()) / m) if m else np.nan,
                jaccard_geo=jaccard(W, W_geo))


def matriz_pressao(W: np.ndarray) -> np.ndarray:
    """P_ij = W_ij / sum_j W_ij. Nos sem vizinhos ficam com linha zero (o modelo usa o proprio no)."""
    s = W.sum(axis=1, keepdims=True)
    return np.divide(W, s, out=np.zeros_like(W), where=s > 0)


# ---------------------------------------------------------------- pesos e probabilidade (redes inferidas)
#
# Cada rede inferida tem um PESO w_ij em [0, 1] por par (por aresta dirigida, na TE e no VAR). A probabilidade de
# aresta e  P_ij = w_ij ** gama. O parametro gama (config.GAMA_PRINCIPAL, grade config.GAMAS) controla a inclinacao:
#   gama = 1 usa o peso direto; gama maior reduz a probabilidade dos pares de peso intermediario.
# Nao ha limite no numero de arestas: a contagem e consequencia da amostragem, nao uma escolha.
#
# Pesos:
#   TE         w = 1 - q-valor BH do p-valor por permutacao (dirigido j -> i)
#   similar.   w = max(correlacao dos residuos, 0)           (simetrico)
#   VAR        w = |coeficiente| / maior |coeficiente|       (dirigido j -> i)
#   comunidade w = correlacao dos residuos, so dentro da comunidade (simetrico)

def peso_te(P: np.ndarray) -> np.ndarray:
    """Peso da aresta dirigida j -> i: 1 - q-valor de Benjamini-Hochberg do p-valor por permutacao.

    Usa o q-valor (e nao o p-valor cru) porque sob a hipotese nula os p-valores sao uniformes: com 1 - p, cerca de
    metade dos pares teria peso medio 0,5 e a rede seria densa por construcao. Com 1 - q, pares sem evidencia
    ficam com peso proximo de zero, e gama controla a densidade a partir de evidencia corrigida para multiplicidade.
    """
    off = ~np.eye(P.shape[0], dtype=bool)
    Q = np.ones_like(P, dtype=float)
    Q[off] = bh_qvalores(P[off])
    W = np.clip(1.0 - Q, 0.0, 1.0)
    np.fill_diagonal(W, 0.0)
    return W


def peso_similaridade(R: np.ndarray) -> np.ndarray:
    W = np.clip(R, 0.0, 1.0).copy()
    np.fill_diagonal(W, 0.0)
    return W


def peso_var(B: np.ndarray) -> np.ndarray:
    m = B.max()
    return B / m if m > 0 else np.zeros_like(B)


def rede_var(u_treino: pd.DataFrame, covariavel_comum=True, transformacao="sazonal_tendencia") -> np.ndarray:
    """Pesos do VAR (dirigido): |coeficiente| normalizado. Sem limiar: o lasso zera coeficientes e o peso e zero."""
    return peso_var(coeficientes_var(u_treino, transformacao=transformacao, covariavel_comum=covariavel_comum))


def probabilidade_de_peso(W: np.ndarray, gama: float = GAMA_PRINCIPAL) -> np.ndarray:
    if gama <= 0:
        raise ValueError("gama deve ser positivo")
    P = np.clip(W, 0.0, 1.0) ** gama
    np.fill_diagonal(P, 0.0)
    return P


def amostrar_inferida(P: np.ndarray, dirigida: bool, rng: np.random.Generator) -> np.ndarray:
    """Uma realizacao Bernoulli. Dirigida: cada par ordenado tem seu sorteio. Nao dirigida: um sorteio por par."""
    n = P.shape[0]
    if dirigida:
        A = rng.random((n, n)) < P
    else:
        U = np.triu(rng.random((n, n)), 1)
        U = U + U.T
        A = U < P
    np.fill_diagonal(A, False)
    return A.astype(float)


def rede_probabilistica(W: np.ndarray, dirigida: bool, origem: str, nome: str,
                        gama: float = GAMA_PRINCIPAL, semente: int = SEMENTE) -> np.ndarray:
    """Realizacao da rede inferida na origem `origem`. A semente vem de (semente, origem, nome), sem depender
    de gama: com a mesma semente, gama maior gera rede contida na de gama menor (acoplamento monotono)."""
    rng = gerador("rede_inferida", origem, nome, semente=semente)
    return amostrar_inferida(probabilidade_de_peso(W, gama), dirigida, rng)


def nome_inferida(tipo: str, gama: float) -> str:
    return f"{tipo}_g{gama:g}"


# ---------------------------------------------------------------- redes parametricas (sem incidencia)

def probabilidade_populacional(colunas, c: float, populacao: pd.Series) -> np.ndarray:
    """p_ij = min(1, c * s_i * s_j), com s = populacao / maior populacao. `c` e o parametro de controle:
    nao ha calibracao para um numero de arestas."""
    if c <= 0:
        raise ValueError("c deve ser positivo")
    pop = np.asarray(populacao.reindex(list(colunas)), dtype=float)
    if np.isnan(pop).any():
        raise ValueError("populacao ausente para alguma UF")
    s = pop / pop.max()
    Q = np.minimum(1.0, c * np.outer(s, s))
    np.fill_diagonal(Q, 0.0)
    return Q


def probabilidade_combinada(colunas, c_pop: float, p_in: float, p_out: float, populacao) -> np.ndarray:
    """Uniao (noisy-OR) dos dois mecanismos independentes: 1 - (1 - p_pop)(1 - p_bloco)."""
    Qp = probabilidade_populacional(colunas, c_pop, populacao)
    Qb = probabilidade_bloco(colunas, p_in, p_out)
    Q = 1 - (1 - Qp) * (1 - Qb)
    np.fill_diagonal(Q, 0.0)
    return Q


def matriz_populacional(colunas, c, populacao, semente=SEMENTE) -> np.ndarray:
    return amostrar_rede(probabilidade_populacional(colunas, c, populacao), semente)


def matriz_combinada(colunas, c_pop, p_in, p_out, populacao, semente=SEMENTE) -> np.ndarray:
    return amostrar_rede(probabilidade_combinada(colunas, c_pop, p_in, p_out, populacao), semente)


def nome_pop(c) -> str:
    return f"pop_c{c:g}"


def nome_comb(p_in) -> str:
    return f"comb_in{p_in:.1f}"


def redes_parametricas(colunas, populacao, semente=SEMENTE) -> dict:
    """nome -> (tipo, W) para todas as redes parametricas do pacote. Nao dependem de incidencia."""
    out = {}
    for p in BLOCO_P_IN:
        out[nome_bloco(p)] = ("bloco", matriz_bloco(colunas, p, BLOCO_P_OUT, semente))
    for c in POP_C:
        out[nome_pop(c)] = ("populacional", matriz_populacional(colunas, c, populacao, semente))
    for p in COMB_P_IN:
        out[nome_comb(p)] = ("combinada", matriz_combinada(colunas, COMB_C, p, COMB_P_OUT, populacao, semente))
    return out
