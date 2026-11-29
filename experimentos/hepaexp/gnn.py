# -*- coding: utf-8 -*-
"""Modelos espaco-temporais em PyTorch puro (matriz de adjacencia densa; 27 UFs). Versoes SIMPLIFICADAS.

Arquiteturas (cada uma com a ideia central da referencia, nao a implementacao original):
  gconvgru  GRU em que as portas usam convolucao de grafo Chebyshev (K = 2, Laplaciano simetrico normalizado).
  dcrnn     GRU com convolucao de difusao: potencias (k = 0, 1, 2) das caminhadas aleatorias direta e reversa.
  epignn    Codificador temporal linear + 2 camadas de propagacao com grafo misto: alpha * grafo dado +
            (1 - alpha) * grafo aprendido por embeddings (alpha aprendido), com conexao residual.
  gmamba    Recorrencia seletiva por no (portas dependentes da entrada, estilo SSM/Mamba) seguida de mistura
            pelo grafo no estado final.

Entrada: janela de `lookback` meses de u normalizado por no (media e desvio so ate a origem T). Saida: previsao de
h = 1, 3, 6 meses. Treino: uma vez por origem, em todos os alvos com t + 6 <= T, perda MSE, Adam, carga cheia.
Sem dados posteriores a T: a janela de previsao termina em T e a normalizacao usa so o que esta ate T.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from .config import HORIZONTES, SEMENTE, ARQUITETURAS_GNN, GNN_EPOCAS, GNN_LR
from .normalizacao import parametros_no, normalizar, desnormalizar_serie

import os

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_WORKERS = int(os.environ.get("GNN_WORKERS", "2" if torch.cuda.is_available() else str(os.cpu_count() or 1)))


def iniciar_worker():
    """Inicializador dos processos paralelos: 1 thread de CPU por processo (a GPU faz o trabalho pesado)."""
    torch.set_num_threads(1)


def operadores(A: np.ndarray) -> dict:
    """Operadores do grafo a partir de uma rede binaria (n x n). Inclui laços proprios."""
    n = A.shape[0]
    B = ((np.asarray(A) > 0).astype(float))
    np.fill_diagonal(B, 1.0)
    Pf = B / B.sum(axis=1, keepdims=True)              # caminhada direta
    Pb = (B / B.sum(axis=0, keepdims=True)).T           # caminhada reversa
    d = B.sum(axis=1)
    S = B / np.sqrt(np.outer(d, d))                     # Laplaciano simetrico normalizado (sem o sinal)
    t = lambda M: torch.tensor(M, dtype=torch.float32)
    I = np.eye(n)
    return dict(I=t(I), Pf=t(Pf), Pf2=t(Pf @ Pf), Pb=t(Pb), Pb2=t(Pb @ Pb), S=t(S))


class GConv(nn.Module):
    """Concatena op_i @ Z para cada operador e aplica UMA camada linear: sum_i W_i (op_i Z) + b (mais rapido)."""
    def __init__(self, fin, fout, nops):
        super().__init__()
        self.lin = nn.Linear(fin * nops, fout)

    def forward(self, Z, ops):
        return self.lin(torch.cat([op @ Z for op in ops], dim=-1))


class CelulaGRU(nn.Module):
    """Portas z e r juntas (uma convolucao com 2*hid saidas) e candidato c."""
    def __init__(self, fin, hid, nops):
        super().__init__()
        self.hid = hid
        self.zr = GConv(fin + hid, 2 * hid, nops)
        self.c = GConv(fin + hid, hid, nops)

    def forward(self, x, h, ops):
        zr = torch.sigmoid(self.zr(torch.cat([x, h], dim=-1), ops))
        z, r = zr[..., :self.hid], zr[..., self.hid:]
        c = torch.tanh(self.c(torch.cat([x, r * h], dim=-1), ops))
        return z * h + (1 - z) * c


class GRUGrafo(nn.Module):
    """gconvgru (ops = [I, S]) ou dcrnn (ops = [I, Pf, Pf2, Pb, Pb2])."""
    def __init__(self, hid, nh, kind):
        super().__init__()
        self.kind = kind
        nops = 2 if kind == "gconvgru" else 5
        self.cel = CelulaGRU(1, hid, nops)
        self.head = nn.Linear(hid, nh)

    def ops_de(self, O):
        return [O["I"], O["S"]] if self.kind == "gconvgru" else [O["I"], O["Pf"], O["Pf2"], O["Pb"], O["Pb2"]]

    def forward(self, X, O):
        ops = self.ops_de(O)
        h = X.new_zeros(X.shape[0], X.shape[1], self.head.in_features)
        for t in range(X.shape[2]):
            h = self.cel(X[:, :, t:t + 1], h, ops)
        return self.head(h)


class EpiGNN(nn.Module):
    def __init__(self, hid, nh, lookback, n):
        super().__init__()
        self.enc = nn.Linear(lookback, hid)
        self.emb = nn.Parameter(torch.randn(n, 8) * 0.1)
        self.alpha = nn.Parameter(torch.tensor(0.0))            # sigmoid(alpha) = peso do grafo dado
        self.g1, self.g2 = nn.Linear(hid, hid), nn.Linear(hid, hid)
        self.head = nn.Linear(hid, nh)

    def forward(self, X, O):
        a = torch.sigmoid(self.alpha)
        Al = torch.softmax(torch.relu(self.emb @ self.emb.T), dim=1)
        M = a * O["S"] + (1 - a) * Al
        h0 = torch.relu(self.enc(X[:, :, :]))
        h1 = torch.relu(M @ self.g1(h0))
        h2 = M @ self.g2(h1) + h0
        return self.head(h2)


class GmambaSimp(nn.Module):
    def __init__(self, hid, nh):
        super().__init__()
        self.gate_in = nn.Linear(1, hid)
        self.gate_h = nn.Linear(hid, hid, bias=False)
        self.cand = nn.Linear(1, hid)
        self.mix_self = nn.Linear(hid, hid)
        self.mix_grafo = nn.Linear(hid, hid)
        self.head = nn.Linear(hid, nh)

    def forward(self, X, O):
        B, N, L = X.shape
        h = X.new_zeros(B, N, self.mix_self.in_features)
        for t in range(L):
            x = X[:, :, t:t + 1]
            g = torch.sigmoid(self.gate_in(x) + self.gate_h(h))      # seletividade: depende da entrada e do estado
            h = g * h + (1 - g) * torch.tanh(self.cand(x))
        out = torch.relu(self.mix_self(h) + self.mix_grafo(O["S"] @ h))
        return self.head(out)


def construir(arch, hidden, lookback, n, nh):
    if arch in ("gconvgru", "dcrnn"):
        return GRUGrafo(hidden, nh, arch)
    if arch == "epignn":
        return EpiGNN(hidden, nh, lookback, n)
    if arch == "gmamba":
        return GmambaSimp(hidden, nh)
    raise ValueError(arch)


def _janelas(arr: np.ndarray, L: int, horizontes):
    """arr (T, n) normalizado. Treino: t com t + max(h) <= ultimo indice. Devolve X (S,n,L), Y (S,n,len(h))."""
    T, n = arr.shape
    hmax = max(horizontes)
    ts = range(L - 1, T - hmax)
    X = np.stack([arr[t - L + 1:t + 1].T for t in ts])
    Y = np.stack([np.stack([arr[t + h] for h in horizontes], axis=1) for t in ts])
    return torch.tensor(X, dtype=torch.float32), torch.tensor(Y, dtype=torch.float32)


def prever_origem(u: pd.DataFrame, T, A: np.ndarray, arch: str, hidden: int, lookback: int,
                  horizontes=HORIZONTES, semente=SEMENTE, epocas=GNN_EPOCAS, lr=GNN_LR) -> dict:
    """Treina `arch` com a rede A (binaria) usando so dados ate T e devolve h -> previsao (escala original, por UF)."""
    mu, sd = parametros_no(u, T)
    un = normalizar(u.loc[:T], mu, sd)
    arr = un.values
    X, Y = _janelas(arr, lookback, horizontes)
    Xte = torch.tensor(arr[-lookback:].T[None], dtype=torch.float32)     # janela que termina em T
    O = {k: v.to(DEVICE) for k, v in operadores(A).items()}
    X, Y, Xte = X.to(DEVICE), Y.to(DEVICE), Xte.to(DEVICE)
    torch.manual_seed(semente)
    modelo = construir(arch, hidden, lookback, arr.shape[1], len(horizontes)).to(DEVICE)
    opt = torch.optim.Adam(modelo.parameters(), lr=lr)
    for _ in range(epocas):
        opt.zero_grad()
        loss = ((modelo(X, O) - Y) ** 2).mean()
        loss.backward()
        opt.step()
    modelo.eval()
    with torch.no_grad():
        P = modelo(Xte, O)[0].cpu().numpy()                               # (n, nh)
    ufs = list(u.columns)
    return {h: desnormalizar_serie(P[:, k], ufs, mu, sd) for k, h in enumerate(horizontes)}


def tarefa_gnn(t: dict) -> dict:
    """Uma tarefa (arquitetura, rede, configuracao, origem). Funcao de nivel de modulo para o processo paralelo."""
    T = pd.Timestamp(t["origem"] + "-01")
    pred = prever_origem(t["u"], T, t["A"], t["arq"], t["cfg"]["hidden"], t["cfg"]["lookback"],
                         HORIZONTES, SEMENTE)
    return dict(arq=t["arq"], rede=t["rede"], cfg=t["cfg"], origem=t["origem"], pred=pred)
