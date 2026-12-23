"""Reanálise complementar, parte 1.

Cobre a incerteza e a validação cruzada (a parte temporal está
em `reanalise_complementar_temporal.py`):

- IC por bootstrap das AUC-ROC/AUC-PR e teste de DeLong para a diferença
  entre Random Forest e XGBoost na divisão única de teste;
- validação cruzada aleatória (estratificada por UF+classe) com e sem os
  atributos ano e população;
- validação cruzada agrupada por município (StratifiedGroupKFold), com e
  sem os mesmos atributos.

Usa os hiperparâmetros dos modelos já salvos em `models/` (ajustados no
treino da divisão única) e escreve `reports/reanalise_complementar_parte1.md` e
`.json`. Não altera o datamart nem os modelos.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import polars as pl
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from tcc_datasus.train import (
    encode_features,
    load_datamart,
    split_train_test,
    stratified_kfold_splits,
    train_random_forest,
    train_xgboost,
)

DATAMART_DIR = Path("data/datamart")
REPORTS_DIR = Path("reports")
SEMENTE = 42
N_BOOT = 2000

VARIANTES = {
    "completo": [],
    "sem ano": ["ano"],
    "sem população": ["populacao"],
    "sem ano e população": ["ano", "populacao"],
}


# ---------------------------------------------------------------- DeLong
def _midrank(x: np.ndarray) -> np.ndarray:
    ordem = np.argsort(x)
    z = x[ordem]
    n = len(x)
    t = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        t[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[ordem] = t
    return out


def delong_test(y: np.ndarray, s1: np.ndarray, s2: np.ndarray) -> dict:
    """Teste de DeLong (Sun e Xu, 2014) para a diferença entre duas AUC-ROC pareadas."""
    pos, neg = s1[y == 1], s1[y == 0]
    m, n = len(pos), len(neg)
    aucs, v01, v10 = [], [], []
    for s in (s1, s2):
        p, q = s[y == 1], s[y == 0]
        tz = _midrank(np.concatenate([p, q]))
        tx, ty = _midrank(p), _midrank(q)
        aucs.append(tz[:m].sum() / (m * n) - (m + 1) / (2 * n))
        v01.append((tz[:m] - tx) / n)
        v10.append(1 - (tz[m:] - ty) / m)
    s01, s10 = np.cov(np.vstack(v01)), np.cov(np.vstack(v10))
    cov = s01 / m + s10 / n
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return {"auc_1": aucs[0], "auc_2": aucs[1], "diff": aucs[0] - aucs[1], "z": z, "p": 2 * stats.norm.sf(abs(z))}


def bootstrap(y: np.ndarray, scores: dict[str, np.ndarray], n_boot: int = N_BOOT) -> dict:
    rng = np.random.default_rng(SEMENTE)
    nomes = list(scores)
    roc = {k: [] for k in nomes}
    pr = {k: [] for k in nomes}
    dif_roc, dif_pr = [], []
    n = len(y)
    while len(dif_roc) < n_boot:
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if yb.sum() == 0:
            continue
        for k in nomes:
            roc[k].append(roc_auc_score(yb, scores[k][idx]))
            pr[k].append(average_precision_score(yb, scores[k][idx]))
        dif_roc.append(roc[nomes[0]][-1] - roc[nomes[1]][-1])
        dif_pr.append(pr[nomes[0]][-1] - pr[nomes[1]][-1])
    ic = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]  # noqa: E731
    return {
        "roc": {k: ic(roc[k]) for k in nomes},
        "pr": {k: ic(pr[k]) for k in nomes},
        "dif_roc": ic(dif_roc),
        "dif_pr": ic(dif_pr),
    }


# ----------------------------------------------------------------- CV
def _tira(X: pl.DataFrame, cols: list[str]) -> pl.DataFrame:
    return X.drop([c for c in cols if c in X.columns])


def cv_aleatoria(dm: pl.DataFrame, params: dict, treinar, retirar: list[str]) -> list[float]:
    aucs = []
    for X_tr, X_te, y_tr, y_te in stratified_kfold_splits(dm):
        m = treinar(_tira(X_tr, retirar), y_tr, **params)
        aucs.append(roc_auc_score(y_te.to_numpy(), m.predict_proba(_tira(X_te, retirar).to_numpy())[:, 1]))
    return aucs


def cv_agrupada(dm: pl.DataFrame, params: dict, treinar, retirar: list[str]) -> tuple[list[float], list[int]]:
    X = encode_features(dm)
    y = dm["risco"].to_numpy()
    grupos = dm["municipio"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMENTE)
    aucs, npos = [], []
    for tr, te in sgkf.split(X.to_numpy(), y, grupos):
        Xtr, Xte = _tira(X[tr], retirar), _tira(X[te], retirar)
        m = treinar(Xtr, pl.Series("risco", y[tr]), **params)
        aucs.append(roc_auc_score(y[te], m.predict_proba(Xte.to_numpy())[:, 1]))
        npos.append(int(y[te].sum()))
    return aucs, npos


def main() -> None:
    dm = load_datamart(DATAMART_DIR)
    _, X_test, _, y_test = split_train_test(dm)
    y = y_test.to_numpy()
    rf = joblib.load("models/random_forest.joblib")
    xgb = joblib.load("models/xgboost.joblib")
    s_rf = rf.predict_proba(X_test.to_numpy())[:, 1]
    s_xgb = xgb.predict_proba(X_test.to_numpy())[:, 1]
    out: dict = {}

    print(f"AUC-ROC teste: RF={roc_auc_score(y, s_rf):.4f} XGB={roc_auc_score(y, s_xgb):.4f} (n={len(y)}, pos={y.sum()})")
    out["divisao_unica"] = {
        "n": int(len(y)),
        "positivos": int(y.sum()),
        "auc_roc": {"Random Forest": roc_auc_score(y, s_rf), "XGBoost": roc_auc_score(y, s_xgb)},
        "auc_pr": {
            "Random Forest": average_precision_score(y, s_rf),
            "XGBoost": average_precision_score(y, s_xgb),
        },
        "bootstrap": bootstrap(y, {"Random Forest": s_rf, "XGBoost": s_xgb}),
        "delong": delong_test(y, s_rf, s_xgb),
    }
    print(json.dumps(out["divisao_unica"], indent=1, default=float))

    rf_params = {k: v for k, v in rf.get_params().items()}
    xgb_params = {k: v for k, v in xgb.get_params().items()}
    # scale_pos_weight / class_weight vêm dos próprios parâmetros salvos
    modelos = {"Random Forest": (rf_params, train_random_forest), "XGBoost": (xgb_params, train_xgboost)}

    out["cv_aleatoria"], out["cv_agrupada"] = {}, {}
    for nome, (params, treinar) in modelos.items():
        for var, retirar in VARIANTES.items():
            a = cv_aleatoria(dm, params, treinar, retirar)
            g, npos = cv_agrupada(dm, params, treinar, retirar)
            out["cv_aleatoria"][f"{nome}|{var}"] = a
            out["cv_agrupada"][f"{nome}|{var}"] = {"auc": g, "positivos_por_dobra": npos}
            print(f"{nome:14s} {var:20s} aleatória {np.mean(a):.4f}±{np.std(a, ddof=1):.4f}  "
                  f"agrupada {np.mean(g):.4f}±{np.std(g, ddof=1):.4f}  pos/dobra={npos}")

    (REPORTS_DIR / "reanalise_complementar_parte1.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
