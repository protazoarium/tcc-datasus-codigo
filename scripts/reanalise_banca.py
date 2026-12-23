"""Reanálises: perfil dos casos, AUC dentro do ano e análises de sensibilidade.

Só lê o datamart, os registros processados, os modelos e as previsões já salvas.
Escreve `reports/reanalise_banca_<parte>.json`. Partes (argumento da linha de comando):

- perfil:   série por ano/UF e perfil dos casos antes e depois de 2007;
- base:     AUC dentro do ano na CV aleatória, regra e regressões logísticas em
            CV e na validação temporal, bootstrap por blocos, sensibilidade@k,
            teto da precisão@k, períodos;
- cenarios: população sem anos futuros, sem 2007-2009, 2000-2006 com critério de
            fase aguda e série só a partir de 2007;
- grade:    grades de hiperparâmetros ampliadas.
"""

import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import polars as pl
from scipy.stats import wilcoxon
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

sys.path.insert(0, str(Path(__file__).parent))
from reanalise_complementar_agregar import prec_at_k  # noqa: E402
from reanalise_complementar_temporal import _cv_interno, ajustar  # noqa: E402

from tcc_datasus.features import _idade_em_anos  # noqa: E402
from tcc_datasus.train import (  # noqa: E402
    DEFAULT_PARAM_GRID_RF,
    DEFAULT_PARAM_GRID_XGB,
    encode_features,
    load_datamart,
    split_train_test,
    train_logistic_regression,
    train_random_forest,
    train_xgboost,
)

REPORTS = Path("reports")
SEMENTE = 42
JOBS = int(os.environ.get("JOBS", "4"))
KS = (10, 20, 50)
ANOS_POP_AUSENTE = {2007: 2006, 2010: 2009, 2022: 2021, 2023: 2021}
GRADE_RF = {"n_estimators": [200, 500, 1000], "max_depth": [None, 3, 5, 10], "min_samples_leaf": [1, 2, 4]}
GRADE_XGB = {
    "n_estimators": [25, 50, 100, 300],
    "max_depth": [1, 2, 3, 5],
    "learning_rate": [0.01, 0.02, 0.05, 0.1, 0.3],
}


def salvar(parte: str, out: dict) -> None:
    (REPORTS / f"reanalise_banca_{parte}.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")


# ------------------------------------------------------------ registros
def casos_confirmados() -> pl.DataFrame:
    cols = ["uf", "ano", "ID_MUNICIP", "NU_IDADE_N", "CLASSI_FIN", "CRITERIO", "CON_PROVAV", "EXAME",
            "XENODIAG", "FEBRE", "CHAGOMA", "DT_SIN_PRI", "DT_NOTIFIC"]  # fmt: skip
    partes = []
    for f in sorted(Path("data/processed").glob("uf=*/ano=*/*.parquet")):
        d = pl.read_parquet(f).with_columns(_idade_em_anos("NU_IDADE_N").alias("idade"))
        partes.append(d.select([pl.col(c).cast(pl.Utf8) for c in cols if c in d.columns] + [pl.col("idade").cast(pl.Int64)]))
    d = pl.concat(partes, how="diagonal").with_columns(pl.col("ano").cast(pl.Int64))
    sim = lambda c: (pl.col(c) == "1").fill_null(False)  # noqa: E731
    dias = (pl.col("DT_NOTIFIC").str.to_date(strict=False) - pl.col("DT_SIN_PRI").str.to_date(strict=False)).dt.total_days()
    return d.filter(pl.col("CLASSI_FIN") == "1").with_columns(
        pl.col("ID_MUNICIP").str.slice(0, 6).alias("mun6"),
        dias.alias("dias"),
        (sim("FEBRE") & sim("EXAME")).alias("febre_e_direto"),
        ((sim("FEBRE") | sim("CHAGOMA") | sim("EXAME") | sim("XENODIAG")) & (dias <= 120).fill_null(False)).alias("compativel"),
    )


def perfil() -> None:
    c = casos_confirmados()
    out: dict = {"serie": {}, "perfil": {}}
    for (ano, uf), g in c.group_by(["ano", "uf"]):
        out["serie"][f"{ano}|{uf}"] = {"casos": g.height, "municipios": g["mun6"].n_unique()}
    for nome, g in (("2000-2006", c.filter(pl.col("ano") <= 2006)), ("2007-2025", c.filter(pl.col("ano") >= 2007))):
        mun = lambda h: h.unique(["ano", "mun6"]).height  # noqa: E731
        fd, cp = g.filter(pl.col("febre_e_direto")), g.filter(pl.col("compativel"))
        out["perfil"][nome] = {
            "casos": g.height, "municipios_ano": mun(g), "idade_40+": int((g["idade"] >= 40).sum()),
            "idade_mediana": g["idade"].median(), "idade_nula": g["idade"].null_count(),
            "dias>120": int((g["dias"] > 120).sum()), "dias>365": int((g["dias"] > 365).sum()),
            "exame_direto_pos": int((g["EXAME"] == "1").sum()), "febre": int((g["FEBRE"] == "1").sum()),
            "febre_e_direto": fd.height, "febre_e_direto_uf": dict(fd.group_by("uf").len().rows()),
            "febre_e_direto_mun": mun(fd), "compativel": cp.height, "compativel_mun": mun(cp),
            "compativel_uf": dict(cp.group_by("uf").len().rows()),
        }  # fmt: skip
    print(json.dumps(out, indent=1, default=float))
    salvar("perfil", out)


# -------------------------------------------------------------- modelos
def logit_onehot(X: pl.DataFrame, y: pl.Series, colunas: list[str] | None = None):
    """Regressão logística com UF em variáveis indicadoras (a original usa o código 1/2/3)."""
    cols = colunas or X.columns
    X = X.cast(pl.Float64)
    num = [i for i, c in enumerate(X.columns) if c in cols and c != "UF_COD"]
    uf = [X.columns.index("UF_COD")]
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="constant", fill_value=0), StandardScaler()), num),
        ("uf", OneHotEncoder(handle_unknown="ignore"), uf),
    ])
    m = make_pipeline(pre, LogisticRegression(class_weight="balanced", random_state=SEMENTE, max_iter=1000))
    return m.fit(X.to_numpy(), y.to_numpy())


def pontuar_simples(X_tr, y_tr, X_te) -> dict[str, np.ndarray]:
    X_tr, X_te = X_tr.cast(pl.Float64), X_te.cast(pl.Float64)  # treino todo nulo x teste inteiro (2001)
    te = X_te.to_numpy()
    return {
        "Regra": np.nan_to_num(X_te["casos_lag_1"].to_numpy().astype(float), nan=0.0),
        "RL todas": train_logistic_regression(X_tr, y_tr).predict_proba(te)[:, 1],
        "RL ano+UF": train_logistic_regression(X_tr, y_tr, colunas=["ano", "UF_COD"]).predict_proba(te)[:, 1],
        "RL todas (one-hot)": logit_onehot(X_tr, y_tr).predict_proba(te)[:, 1],
        "RL ano+UF (one-hot)": logit_onehot(X_tr, y_tr, ["ano", "UF_COD"]).predict_proba(te)[:, 1],
    }


def params_salvos():
    rf, xgb = joblib.load("models/random_forest.joblib"), joblib.load("models/xgboost.joblib")
    return rf.get_params(), xgb.get_params()


def por_ano(ano, y, s) -> dict[int, dict]:
    r = {}
    for a in np.unique(ano):
        i = ano == a
        if 0 < y[i].sum() < i.sum():
            r[int(a)] = {
                "pos": int(y[i].sum()), "auc": roc_auc_score(y[i], s[i]), "ap": average_precision_score(y[i], s[i]),
                **{f"p@{k}": prec_at_k(y[i], s[i], k) for k in KS},
            }  # fmt: skip
            r[int(a)].update({f"r@{k}": r[int(a)][f"p@{k}"] * k / r[int(a)]["pos"] for k in KS})
    return r


def resumo_anos(pa: dict, anos=None) -> dict:
    v = [pa[a] for a in sorted(pa) if anos is None or a in anos]
    if not v:
        return {}
    out = {"n_anos": len(v)}
    for m in v[0]:
        x = np.array([d[m] for d in v], float)
        out[m] = x.mean()
        if m == "auc":
            out["auc_dp"] = x.std(ddof=1) if len(x) > 1 else None
    tot = sum(d["pos"] for d in v)
    for k in KS:
        out[f"r@{k}_total"] = sum(d[f"p@{k}"] * k for d in v) / tot
        out[f"teto_p@{k}"] = float(np.mean([min(d["pos"], k) / k for d in v]))
    return out


def cv_aleatoria(dm: pl.DataFrame) -> dict:
    X, y = encode_features(dm), dm["risco"].to_numpy()
    chave = (dm["uf"] + "_" + dm["risco"].cast(pl.Utf8)).to_numpy()
    ano, prf, pxg = dm["ano"].to_numpy(), *params_salvos()
    pxg = {k: v for k, v in pxg.items() if k != "scale_pos_weight"}
    oof: dict = {}
    dobras: dict = {}
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEMENTE).split(X.to_numpy(), chave):
        ytr = pl.Series("risco", y[tr])
        s = pontuar_simples(X[tr], ytr, X[te])
        s["Random Forest"] = train_random_forest(X[tr], ytr, **prf).predict_proba(X[te].to_numpy())[:, 1]
        s["XGBoost"] = train_xgboost(X[tr], ytr, **pxg).predict_proba(X[te].to_numpy())[:, 1]
        taxa = {a: y[tr][ano[tr] == a].mean() for a in np.unique(ano)}
        s["Só taxa do ano"] = np.array([taxa[a] for a in ano[te]])
        for k, v in s.items():
            oof.setdefault(k, np.zeros(len(y)))[te] = v
            dobras.setdefault(k, []).append((roc_auc_score(y[te], v), average_precision_score(y[te], v),
                                             resumo_anos(por_ano(ano[te], y[te], v))["auc"]))
    out = {}
    for k, v in oof.items():
        d = np.array(dobras[k])
        out[k] = {"auc": d[:, 0].mean(), "auc_dp": d[:, 0].std(ddof=1), "ap": d[:, 1].mean(), "ap_dp": d[:, 1].std(ddof=1),
                  "dentro_ano_dobras": d[:, 2].mean(), "dentro_ano": resumo_anos(por_ano(ano, y, v)),
                  "dentro_ano_15": resumo_anos(por_ano(ano, y, v), set(range(2001, 2026))),
                  "por_ano": por_ano(ano, y, v)}  # fmt: skip
        print(f"  CV {k:22s} agregada {out[k]['auc']:.4f}±{out[k]['auc_dp']:.4f} AP {out[k]['ap']:.4f} dentro do ano "
              f"{out[k]['dentro_ano_15']['auc']:.4f}±{out[k]['dentro_ano_15']['auc_dp'] or 0:.4f}", flush=True)
    return out


def ajustar_grade(nome, X, y, grades):
    grades = grades or {"Random Forest": DEFAULT_PARAM_GRID_RF, "XGBoost": DEFAULT_PARAM_GRID_XGB}
    cv, _ = _cv_interno(X, y)
    if cv is None:
        return ajustar(nome, X, y)[0], None
    if nome == "Random Forest":
        base = RandomForestClassifier(random_state=SEMENTE, class_weight="balanced")
    else:
        base = XGBClassifier(random_state=SEMENTE, tree_method="hist", n_jobs=1,
                             scale_pos_weight=float((y == 0).sum() / (y == 1).sum()))  # fmt: skip
    b = GridSearchCV(base, grades[nome], scoring="roc_auc", cv=cv, n_jobs=JOBS).fit(X.to_numpy(), y.to_numpy())
    return b.best_estimator_, b.best_params_


def temporal(dm: pl.DataFrame, modelos=("Random Forest", "XGBoost"), grades=None) -> tuple[dict, dict, dict]:
    """Origem deslizante; devolve previsões concatenadas por modelo e hiperparâmetros."""
    acc: dict = {}
    base = {"ano": [], "y": [], "mun": []}
    hiper: dict = {}
    for a in range(int(dm["ano"].min()) + 1, 2026):
        tr, te = dm.filter(pl.col("ano") < a), dm.filter(pl.col("ano") == a)
        if te["risco"].sum() == 0 or tr["risco"].sum() == 0:
            continue
        Xtr, Xte, ytr = encode_features(tr), encode_features(te), tr["risco"]
        s = pontuar_simples(Xtr, ytr, Xte)
        for nome in modelos:
            m, p = ajustar_grade(nome, Xtr, ytr, grades)
            hiper[f"{nome}|{a}"] = p
            s[nome] = m.predict_proba(Xte.to_numpy())[:, 1]
        for k, v in s.items():
            acc.setdefault(k, []).append(v)
        base["ano"].append(te["ano"].to_numpy()); base["y"].append(te["risco"].to_numpy()); base["mun"].append(te["municipio"].to_numpy())  # noqa: E702
        print("   temporal", a, flush=True)
    return {k: np.concatenate(v) for k, v in acc.items()}, {k: np.concatenate(v) for k, v in base.items()}, hiper


def bootstrap_blocos(y, s, bloco, n=2000) -> list[float]:
    rng = np.random.default_rng(SEMENTE)
    idx = {b: np.flatnonzero(bloco == b) for b in np.unique(bloco)}
    ids = np.array(list(idx))
    v = []
    while len(v) < n:
        i = np.concatenate([idx[b] for b in rng.choice(ids, len(ids))])
        if y[i].sum() > 0:
            v.append(roc_auc_score(y[i], s[i]))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def resumo_temporal(s: dict, b: dict, blocos=False) -> dict:
    out = {}
    pas = {k: por_ano(b["ano"], b["y"], v) for k, v in s.items()}
    for k, v in s.items():
        pa = pas[k]
        dif = np.array([pa[a]["auc"] - pas["Regra"][a]["auc"] for a in pa])
        out[k] = {
            "media": resumo_anos(pa), "2001-2006": resumo_anos(pa, set(range(2001, 2007))),
            "2010-2025": resumo_anos(pa, set(range(2010, 2026))),
            "agregada": roc_auc_score(b["y"], v), "ap_agregada": average_precision_score(b["y"], v),
            "vence_regra": int((dif > 0).sum()), "dif_regra": dif.mean(),
            "wilcoxon_regra": float(wilcoxon(dif).pvalue) if np.any(dif) and len(dif) > 1 else None,
            "por_ano": pa,
        }  # fmt: skip
        if blocos:
            out[k]["ic_municipio"] = bootstrap_blocos(b["y"], v, b["mun"])
            out[k]["ic_ano"] = bootstrap_blocos(b["y"], v, b["ano"])
        m = out[k]["media"]
        print(f"  TEMP {k:22s} média {m['auc']:.4f}±{m['auc_dp'] or 0:.4f} agregada {out[k]['agregada']:.4f} APagg "
              f"{out[k]['ap_agregada']:.4f} P@10 {m['p@10']:.3f} teto {m['teto_p@10']:.2f} R@10tot {m['r@10_total']:.3f} "
              f"p={out[k]['wilcoxon_regra']}", flush=True)
    return out


def base() -> None:
    dm = load_datamart(Path("data/datamart")).sort(["ano", "municipio"])
    out: dict = {}
    # CV com as mesmas dobras do pipeline exige a ordem original do datamart
    orig = load_datamart(Path("data/datamart"))
    out["cv"] = cv_aleatoria(orig)
    ano, y = orig["ano"].to_numpy(), orig["risco"].to_numpy()
    out["auc_ate_2006"] = roc_auc_score(y, (ano <= 2006).astype(int))
    tx = {a: y[ano == a].mean() for a in np.unique(ano)}
    out["auc_taxa_ano_na_base"] = roc_auc_score(y, np.array([tx[a] for a in ano]))
    # temporal: modelos já salvos + referências simples
    s, b, _ = temporal(dm, modelos=())
    pred = pl.read_csv(REPORTS / "predicoes_validacao_temporal.csv", schema_overrides={"municipio": pl.Utf8})
    chave = pl.DataFrame({"ano_teste": b["ano"], "municipio": b["mun"].astype(str)}).with_columns(pl.col("ano_teste").cast(pl.Int64))
    for nome in ("Random Forest", "XGBoost"):
        p = pred.filter((pl.col("variante") == "com ano") & (pl.col("modelo") == nome)).select("ano_teste", "municipio", "score")
        v = chave.join(p, on=["ano_teste", "municipio"], how="left", maintain_order="left")["score"].to_numpy()
        assert not np.isnan(v).any()
        s[nome] = v
    out["temporal"] = resumo_temporal(s, b, blocos=True)
    pa = {k: out["temporal"][k]["por_ano"] for k in s}
    for a_, b_ in (("Random Forest", "RL todas"), ("XGBoost", "RL todas"), ("Random Forest", "RL todas (one-hot)"),
                   ("XGBoost", "RL todas (one-hot)")):  # fmt: skip
        d = np.array([pa[a_][x]["auc"] - pa[b_][x]["auc"] for x in pa[a_]])
        out.setdefault("wilcoxon_rl", {})[f"{a_} x {b_}"] = {"dif": d.mean(), "vence": int((d > 0).sum()), "p": float(wilcoxon(d).pvalue)}
    # divisão única: bootstrap por município e pontos da ROC com nº inteiro de acertos
    Xtr, Xte, ytr, yte = split_train_test(orig)
    from sklearn.model_selection import train_test_split

    mun = train_test_split(orig["municipio"].to_numpy(), test_size=0.2, random_state=SEMENTE,
                           stratify=(orig["uf"] + "_" + orig["risco"].cast(pl.Utf8)).to_numpy())[1]  # fmt: skip
    yt = yte.to_numpy()
    out["unica"] = {}
    m_rf, m_xgb = joblib.load("models/random_forest.joblib"), joblib.load("models/xgboost.joblib")
    sc = {"Random Forest": m_rf.predict_proba(Xte.to_numpy())[:, 1], "XGBoost": m_xgb.predict_proba(Xte.to_numpy())[:, 1],
          **pontuar_simples(Xtr, ytr, Xte)}  # fmt: skip
    for k, v in sc.items():
        fpr, tpr, _ = roc_curve(yt, v, drop_intermediate=False)
        out["unica"][k] = {
            "auc": roc_auc_score(yt, v), "ap": average_precision_score(yt, v), "ic_municipio": bootstrap_blocos(yt, v, mun),
            "tpr_em_fpr": {q: int(round(tpr[fpr <= q].max() * yt.sum())) for q in (0.01, 0.05, 0.1, 0.2, 0.3)},
        }  # fmt: skip
        print(" única", k, out["unica"][k], flush=True)
    salvar("base", out)


# ------------------------------------------------------------- cenários
def recalcular(dm: pl.DataFrame) -> pl.DataFrame:
    return dm.sort(["municipio", "ano"]).with_columns(
        (pl.col("casos") >= 1).cast(pl.Int8).alias("risco"),
        pl.col("casos").shift(1).over("municipio").alias("casos_lag_1"),
        pl.col("casos").shift(2).over("municipio").alias("casos_lag_2"),
    )


def montar_cenarios() -> dict[str, pl.DataFrame]:
    dm = load_datamart(Path("data/datamart"))
    pop = dm.select("municipio", "ano", "populacao")
    fonte = pl.DataFrame({"ano": list(ANOS_POP_AUSENTE), "origem": list(ANOS_POP_AUSENTE.values())}).with_columns(
        pl.col("ano").cast(dm.schema["ano"]), pl.col("origem").cast(dm.schema["ano"]))
    sub = fonte.join(pop, left_on="origem", right_on="ano").select("municipio", "ano", pl.col("populacao").alias("pop2"))
    pop_ok = dm.join(sub, on=["municipio", "ano"], how="left", maintain_order="left").with_columns(
        pl.coalesce("pop2", "populacao").alias("populacao")).drop("pop2")
    comp = casos_confirmados().filter((pl.col("ano") <= 2006) & pl.col("compativel")).group_by("mun6", "ano").len(name="c2")
    comp = comp.with_columns(pl.col("ano").cast(dm.schema["ano"]))
    crit = pop_ok.with_columns(pl.col("municipio").cast(pl.Utf8).str.slice(0, 6).alias("mun6")).join(
        comp, on=["mun6", "ano"], how="left", maintain_order="left").with_columns(
        pl.when(pl.col("ano") <= 2006).then(pl.col("c2").fill_null(0)).otherwise(pl.col("casos")).cast(pl.Int64).alias("casos")
    ).drop("mun6", "c2")
    return {
        "população sem anos futuros": pop_ok,
        "sem 2007-2009": pop_ok.filter(~pl.col("ano").is_between(2007, 2009)),
        "critério de fase aguda em 2000-2006": recalcular(crit),
        "somente 2007-2025": recalcular(pop_ok.filter(pl.col("ano") >= 2007)),
    }


def cenarios() -> None:
    alvo = int(sys.argv[2])  # um cenário por processo, para rodar em paralelo
    for nome, dm in list(montar_cenarios().items())[alvo:alvo + 1]:
        print(f"## {nome}: {dm.height} município-anos, {dm['risco'].sum()} positivos", flush=True)
        cv = cv_aleatoria(dm)
        s, b, _ = temporal(dm.sort(["ano", "municipio"]))
        out = {"nome": nome, "n": dm.height, "positivos": int(dm["risco"].sum()), "cv": cv, "temporal": resumo_temporal(s, b)}
        salvar(f"cenario{alvo}", out)


def grade() -> None:
    """Uso: grade <rf|xgb>. Um modelo por processo, para rodar em paralelo."""
    nome = {"rf": "Random Forest", "xgb": "XGBoost"}[sys.argv[2]]
    dm = load_datamart(Path("data/datamart"))
    grades = {"Random Forest": GRADE_RF, "XGBoost": GRADE_XGB}
    X_tr, X_te, y_tr, y_te = split_train_test(dm)
    X, y = encode_features(dm), dm["risco"].to_numpy()
    chave = (dm["uf"] + "_" + dm["risco"].cast(pl.Utf8)).to_numpy()
    m, p = ajustar_grade(nome, X_tr, y_tr, grades)
    out: dict = {"params": p, "auc_unica": roc_auc_score(y_te.to_numpy(), m.predict_proba(X_te.to_numpy())[:, 1])}
    treinar = train_random_forest if nome == "Random Forest" else train_xgboost
    a = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEMENTE).split(X.to_numpy(), chave):
        mm = treinar(X[tr], pl.Series("risco", y[tr]), **p)
        a.append(roc_auc_score(y[te], mm.predict_proba(X[te].to_numpy())[:, 1]))
    out["cv"] = [np.mean(a), np.std(a, ddof=1)]
    print(nome, out, flush=True)
    s, b, h = temporal(dm.sort(["ano", "municipio"]), modelos=(nome,), grades=grades)
    out["temporal"], out["hiper"] = resumo_temporal({k: s[k] for k in ("Regra", nome)}, b), h
    salvar(f"grade_{sys.argv[2]}", out)


if __name__ == "__main__":
    {"perfil": perfil, "base": base, "cenarios": cenarios, "grade": grade}[sys.argv[1]]()
