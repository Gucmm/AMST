# -*- coding: utf-8 -*-
"""Roda as etapas do projeto em ordem: testes -> protocolo principal -> varredura de gama -> densidade.

Uso:
    python run_tudo.py                 # protocolo completo (lento; use a Colab)
    python run_tudo.py --smoke         # painel SINTETICO MINUSCULO, so para checar a execucao (minutos)

No modo --smoke a saida vai para resultados_smoke/ e os numeros NAO devem ser interpretados.
Uma etapa que falha nao interrompe as demais; o status fica em status_etapas.csv.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parent
PY = sys.executable


def rodar(nome, comando, log):
    t0 = time.time()
    # PYTHONHASHSEED fixo: reprodutibilidade dos processos filhos (ver hepaexp/sementes.py)
    ambiente = dict(os.environ, PYTHONHASHSEED="0")
    print(f"[{time.strftime('%H:%M:%S')}] {nome}: {' '.join(comando)}", flush=True)
    r = subprocess.run(comando, cwd=RAIZ, capture_output=True, text=True, encoding="utf-8", env=ambiente)
    seg = time.time() - t0
    with open(log, "a", encoding="utf-8") as f:
        f.write(f"\n===== {nome} | codigo {r.returncode} | {seg:.0f}s =====\n")
        f.write(r.stdout[-20000:])
        f.write("\n--- stderr ---\n")
        f.write(r.stderr[-5000:])
    print(f"    -> codigo {r.returncode} em {seg:.0f}s", flush=True)
    if r.returncode != 0:
        print(r.stderr[-2000:], flush=True)
    return dict(etapa=nome, codigo=r.returncode, segundos=round(seg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="painel sintetico minusculo (so execucao)")
    args = ap.parse_args()

    if args.smoke:
        saida = RAIZ / "resultados_smoke"
        painel = saida / "painel_smoke.csv"
        origens = "2013-06,2014-06"
    else:
        saida = RAIZ / "resultados"
        painel = RAIZ / "dados" / "log_incidencia_uf_mensal.csv"
        origens = None
    saida.mkdir(parents=True, exist_ok=True)
    log = saida / "log_pipeline.txt"
    log.write_text("", encoding="utf-8")

    status = []
    if args.smoke:
        status.append(rodar("painel_smoke", [PY, "testes/painel_smoke.py", str(painel)], log))
    status.append(rodar("testes", [PY, "testes/test_vazamento.py"], log))
    extra_p = ["--painel", str(painel), "--saida", str(saida)] + (["--origens", origens] if origens else [])
    status.append(rodar("principal", [PY, "run_experimentos.py"] + extra_p, log))
    status.append(rodar("gama", [PY, "run_limiares.py"] + extra_p, log))
    status.append(rodar("gnn", [PY, "run_gnn.py"] + extra_p, log))
    if not args.smoke:   # usa o painel real: fora do modo --smoke
        status.append(rodar("densidade", [PY, "verificar_densidade.py"], log))
    pd.DataFrame(status).to_csv(saida / "status_etapas.csv", index=False, encoding="utf-8-sig")
    print("\nstatus:")
    print(pd.DataFrame(status).to_string(index=False))


if __name__ == "__main__":
    main()
