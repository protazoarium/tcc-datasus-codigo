"""Reanálise complementar, parte 2: validação temporal.

Refaz a validação temporal por origem deslizante (treino em ano <= t, teste
em t+1) de modo que, em CADA origem, os hiperparâmetros sejam buscados só
com os anos de treino daquela origem (os pesos de classe já eram recalculados
a cada treino). A versão anterior reaproveitava os hiperparâmetros da busca
em grade feita sobre 80% da base inteira, o que deixa informação de anos
futuros vazar para a escolha dos hiperparâmetros.

Busca interna: mesma grade de `train.DEFAULT_PARAM_GRID_*`, AUC-ROC como
métrica, validação cruzada estratificada por UF+classe em 5 dobras sobre os
anos de treino. Quando o treino é pequeno demais para isso (origens iniciais,
com poucos positivos) o número de dobras cai para o de positivos, com
estratificação só pela classe; com menos de 2 positivos usam-se os
hiperparâmetros padrão. A regra é a mesma para todas as origens e fica
registrada em `modo_busca` no JSON.

Saídas: `reports/predicoes_validacao_temporal.csv` (todas as previsões),
`reports/hiperparametros_validacao_temporal.json`.
"""

import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from xgboost import XGBClassifier

from tcc_datasus.train import (
    DEFAULT_PARAM_GRID_RF,
    DEFAULT_PARAM_GRID_XGB,
    RANDOM_STATE_PADRAO,
    RegraCasosAnoAnterior,
    load_datamart,
    temporal_splits,
    train_random_forest,
    train_xgboost,
)

DATAMART_DIR = Path("data/datamart")
REPORTS_DIR = Path("reports")


def _cv_interno(X: pl.DataFrame, y: pl.Series):
    """Devolve (folds, modo) para a busca interna, ou (None, 'padrao')."""
    y_np = y.to_numpy()
    n_pos = int(y_np.sum())
    chave = (X["UF_COD"].cast(pl.Utf8) + "_" + y.cast(pl.Utf8)).to_numpy()
    _, contagens = np.unique(chave, return_counts=True)
    if contagens.min() >= 5:
        skf, modo = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE_PADRAO), "uf+classe, 5 dobras"
        return list(skf.split(X.to_numpy(), chave)), modo
    if n_pos >= 5:
        skf, modo = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE_PADRAO), "classe, 5 dobras"
        return list(skf.split(X.to_numpy(), y_np)), modo
    if n_pos >= 2:
        skf, modo = StratifiedKFold(n_pos, shuffle=True, random_state=RANDOM_STATE_PADRAO), f"classe, {n_pos} dobras"
        return list(skf.split(X.to_numpy(), y_np)), modo
    return None, "padrao"


def ajustar(nome: str, X: pl.DataFrame, y: pl.Series):
    cv, modo = _cv_interno(X, y)
    if cv is None:
        modelo = train_random_forest(X, y) if nome == "Random Forest" else train_xgboost(X, y)
        return modelo, modo, {}
    if nome == "Random Forest":
        base = RandomForestClassifier(random_state=RANDOM_STATE_PADRAO, class_weight="balanced")
        grade = DEFAULT_PARAM_GRID_RF
    else:
        spw = float((y == 0).sum() / max((y == 1).sum(), 1))
        base = XGBClassifier(random_state=RANDOM_STATE_PADRAO, tree_method="hist", scale_pos_weight=spw)
        grade = DEFAULT_PARAM_GRID_XGB
    busca = GridSearchCV(base, grade, scoring="roc_auc", cv=cv, n_jobs=4)
    busca.fit(X.to_numpy(), y.to_numpy())
    return busca.best_estimator_, modo, busca.best_params_


def main() -> None:
    dm = load_datamart(DATAMART_DIR)
    linhas, hiper = [], []
    for remover_ano in (False, True):
        variante = "sem ano" if remover_ano else "com ano"
        for X_tr, X_te, y_tr, y_te, ano in temporal_splits(dm, remover_ano=remover_ano):
            municipios = dm.filter(pl.col("ano") == ano)["municipio"].to_list()
            for nome in ("Random Forest", "XGBoost"):
                modelo, modo, params = ajustar(nome, X_tr, y_tr)
                score = modelo.predict_proba(X_te.to_numpy())[:, 1]
                hiper.append({"variante": variante, "modelo": nome, "ano_teste": ano, "modo_busca": modo, "params": params})
                for m, y, s in zip(municipios, y_te.to_list(), score):
                    linhas.append((variante, nome, ano, m, y, float(s)))
                print(f"{variante} {nome} {ano}: {modo} {params}", flush=True)
            if not remover_ano:  # a regra não depende de "ano"
                regra = RegraCasosAnoAnterior().fit(X_tr.to_numpy(), y_tr.to_numpy())
                score = regra.predict_proba(X_te)[:, 1] if hasattr(regra, "predict_proba") else None
                for m, y, s in zip(municipios, y_te.to_list(), score):
                    linhas.append(("regra", "Casos do ano anterior", ano, m, y, float(s)))
    pl.DataFrame(
        linhas, schema=["variante", "modelo", "ano_teste", "municipio", "y", "score"], orient="row"
    ).write_csv(REPORTS_DIR / "predicoes_validacao_temporal.csv")
    (REPORTS_DIR / "hiperparametros_validacao_temporal.json").write_text(
        json.dumps(hiper, indent=1, default=str), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
