"""Agrega as previsões da validação temporal (ver `reanalise_complementar_temporal.py`).

Calcula, por modelo/variante: AUC-ROC e AUC-PR por ano (média ± desvio), AUC-ROC e
AUC-PR agregadas sobre todas as previsões concatenadas, precisão@k por ano
(média), nº de positivos por ano e IC por bootstrap (reamostrando os
município-anos) da AUC-ROC agregada. Empates em precisão@k são tratados pelo
valor esperado (fração proporcional do grupo empatado no limiar).
Escreve `reports/validacao_temporal_agregada.json` e `.md`, e a figura 6.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
from sklearn.metrics import average_precision_score, roc_auc_score

REPORTS = Path("reports")
KS = (10, 20, 50)


def prec_at_k(y: np.ndarray, s: np.ndarray, k: int) -> float:
    ordem = np.argsort(-s, kind="stable")
    y, s = y[ordem], s[ordem]
    k = min(k, len(y))
    limiar = s[k - 1]
    acima = s > limiar
    empatados = s == limiar
    pos = y[acima].sum()
    vagas = k - acima.sum()
    pos += y[empatados].sum() * vagas / empatados.sum()
    return float(pos / k)


def main() -> None:
    df = pl.read_csv(REPORTS / "predicoes_validacao_temporal.csv")
    out: dict = {}
    rng = np.random.default_rng(42)
    for (variante, modelo), g in df.group_by(["variante", "modelo"], maintain_order=True):
        por_ano = {}
        for ano, ga in g.group_by("ano_teste", maintain_order=True):
            y, s = ga["y"].to_numpy(), ga["score"].to_numpy()
            por_ano[int(ano[0])] = {
                "positivos": int(y.sum()),
                "auc_roc": roc_auc_score(y, s),
                "auc_pr": average_precision_score(y, s),
                **{f"p@{k}": prec_at_k(y, s, k) for k in KS},
            }
        y, s = g["y"].to_numpy(), g["score"].to_numpy()
        boot = []
        n = len(y)
        for _ in range(1000):
            i = rng.integers(0, n, n)
            if y[i].sum() > 0:
                boot.append(roc_auc_score(y[i], s[i]))
        anos = sorted(por_ano)
        a = np.array([por_ano[x]["auc_roc"] for x in anos])
        p = np.array([por_ano[x]["auc_pr"] for x in anos])
        out[f"{modelo}|{variante}"] = {
            "n_anos": len(anos),
            "auc_roc_media": a.mean(),
            "auc_roc_dp": a.std(ddof=1),
            "auc_roc_mediana": float(np.median(a)),
            "auc_pr_media": p.mean(),
            "auc_pr_dp": p.std(ddof=1),
            "auc_roc_agregada": roc_auc_score(y, s),
            "auc_roc_agregada_ic": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "auc_pr_agregada": average_precision_score(y, s),
            "prevalencia_agregada": float(y.mean()),
            **{f"p@{k}_media": float(np.mean([por_ano[x][f"p@{k}"] for x in anos])) for k in KS},
            "por_ano": por_ano,
        }
    (REPORTS / "validacao_temporal_agregada.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")

    linhas = ["# Validação temporal com ajuste de hiperparâmetros por origem", ""]
    for chave, v in out.items():
        linhas += [
            f"## {chave}",
            "",
            f"{v['n_anos']} anos de teste. AUC-ROC média {v['auc_roc_media']:.4f} ± {v['auc_roc_dp']:.4f} "
            f"(mediana {v['auc_roc_mediana']:.4f}); AUC-ROC agregada {v['auc_roc_agregada']:.4f} "
            f"[IC95% {v['auc_roc_agregada_ic'][0]:.4f}-{v['auc_roc_agregada_ic'][1]:.4f}]; "
            f"AUC-PR média {v['auc_pr_media']:.4f}, agregada {v['auc_pr_agregada']:.4f} "
            f"(prevalência {v['prevalencia_agregada']:.4f}); "
            + "; ".join(f"precisão@{k} média {v[f'p@{k}_media']:.3f}" for k in KS)
            + ".",
            "",
            "| Ano | Positivos | AUC-ROC | AUC-PR | P@10 | P@20 | P@50 |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for ano, r in v["por_ano"].items():
            linhas.append(
                f"| {ano} | {r['positivos']} | {r['auc_roc']:.4f} | {r['auc_pr']:.4f} | "
                f"{r['p@10']:.2f} | {r['p@20']:.2f} | {r['p@50']:.2f} |"
            )
        linhas.append("")
    (REPORTS / "validacao_temporal_agregada.md").write_text("\n".join(linhas), encoding="utf-8")
    print("\n".join(linhas[:0]))
    for k, v in out.items():
        print(
            f"{k:42s} mediaROC={v['auc_roc_media']:.4f}±{v['auc_roc_dp']:.4f} agregadaROC={v['auc_roc_agregada']:.4f} "
            f"IC={v['auc_roc_agregada_ic'][0]:.3f}-{v['auc_roc_agregada_ic'][1]:.3f} PRmed={v['auc_pr_media']:.4f} "
            f"PRagg={v['auc_pr_agregada']:.4f} P@10={v['p@10_media']:.3f} P@20={v['p@20_media']:.3f} P@50={v['p@50_media']:.3f}"
        )


if __name__ == "__main__":
    main()
