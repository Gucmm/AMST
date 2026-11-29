# -*- coding: utf-8 -*-
"""Baselines estatisticos e modelos de ML (LightGBM). Todos recebem so informacao ate o origem T."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from .config import SEMENTE, RIDGE_ALPHA

LOCAIS = ["lag1", "lag2", "lag3", "lag6", "lag12", "media3", "media12", "mes_sin", "mes_cos",
          "pos_vacina", "pandemia", "sazonal_uf"]
REDE = ["vizinhos_lag1", "pressao", "grau"]


def prever_snaive(u: pd.DataFrame, T, h: int) -> pd.Series:
    """Sazonal ingenuo: u_{T+h} ~ u_{T+h-12}. Requer h <= 12."""
    return u.loc[T + pd.DateOffset(months=h - 12)]


def prever_media3(u: pd.DataFrame, T) -> pd.Series:
    return u.loc[:T].iloc[-3:].mean()


def ajustar_lgbm(X: pd.DataFrame, y: np.ndarray, semente=SEMENTE, params=None):
    import lightgbm as lgb   # importacao tardia (dependencia opcional)
    base = dict(n_estimators=300, learning_rate=0.05, num_leaves=8, min_child_samples=20,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=semente, verbose=-1,
                deterministic=True, force_col_wise=True)
    if params:
        base.update(params)
    m = lgb.LGBMRegressor(**base)
    m.fit(X, y)
    return m


def prever_ml(tr: pd.DataFrame, te: pd.DataFrame, colunas, alvo: str, base: str | None = None,
              semente=SEMENTE, params=None) -> np.ndarray:
    """Se base for None, prediz `alvo` diretamente. Senao, prediz (alvo - base) e soma de volta.

    O modelo hibrido usa base = pressao (mecanismo de propagacao); o residuo e aprendido pelo ML.
    """
    if base is None:
        m = ajustar_lgbm(tr[colunas], tr[alvo].values, semente, params)
        return m.predict(te[colunas])
    m = ajustar_lgbm(tr[colunas], (tr[alvo] - tr[base]).values, semente, params)
    return te[base].values + m.predict(te[colunas])


def _ridge(tr, te, colunas, alvo, base, alpha):
    y = (tr[alvo] - tr[base]).values if base else tr[alvo].values
    m = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(tr[colunas], y)
    p = m.predict(te[colunas])
    return te[base].values + p if base else p


GRADE_ALPHA = (0.1, 1.0, 10.0, 100.0)


def prever_ridge_tunado(tr, te, colunas, alvo, base, T, h, grade=GRADE_ALPHA):
    """Ridge com alpha escolhido por validacao temporal INTERNA: so usa linhas cujo alvo esta ate T.

    Validacao interna: treina com alvos ate T-12 e valida nos 12 meses seguintes (dentro de T).
    Depois refaz o ajuste com todo o treino e o alpha escolhido. Nao toca em dados posteriores a T.
    """
    ini = T - pd.DateOffset(months=12 + h)
    fim = T - pd.DateOffset(months=h)
    itr = tr[tr["t"] <= ini]
    iva = tr[(tr["t"] > ini) & (tr["t"] <= fim)]
    if len(itr) < 100 or len(iva) < 20:
        alpha = RIDGE_ALPHA
    else:
        erros = {a: float(np.mean(np.abs(iva[alvo].values - _ridge(itr, iva, colunas, alvo, base, a))))
                 for a in grade}
        alpha = min(erros, key=erros.get)
    return _ridge(tr, te, colunas, alvo, base, alpha)
