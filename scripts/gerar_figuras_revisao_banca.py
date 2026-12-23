"""Figuras da revisão da banca: série por ano e UF, CV com a regra nas mesmas dobras, três etapas e calibração.

Lê reports/reanalise_banca_{perfil,base}.json e reports/metricas_complementares.md. Uso: python3 <script> <pasta de saída>.
"""
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

R = Path(__file__).resolve().parents[1] / "reports"
SAIDA = Path(sys.argv[1]) if len(sys.argv) > 1 else R
SAIDA.mkdir(parents=True, exist_ok=True)
RF, XGB, REGRA, CINZA = "#2a78d6", "#eb6834", "#d62f3f", "#8a8984"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True, "font.size": 10,
})
v = lambda x, n=2: f"{x:.{n}f}".replace(".", ",")
perfil = json.loads((R / "reanalise_banca_perfil.json").read_text())
base = json.loads((R / "reanalise_banca_base.json").read_text())

# 1. Série por ano e UF
anos = list(range(2000, 2026))
cores = {"PE": "#1f4e79", "PB": "#eda100", "AL": "#1baf7a"}
nomes = {"PE": "Pernambuco", "PB": "Paraíba", "AL": "Alagoas"}
fig, eixos = plt.subplots(2, 1, figsize=(9.5, 6), dpi=200, sharex=True)
for ax, campo, rotulo in zip(eixos, ("casos", "municipios"), ("Casos confirmados", "Municípios com caso")):
    pe = np.zeros(26)
    ax.axvspan(6.5, 9.5, color="#ececea", zorder=0)
    for uf, cor in cores.items():
        h = np.array([perfil["serie"].get(f"{a}|{uf}", {}).get(campo, 0) for a in anos])
        ax.bar(range(26), h, bottom=pe, color=cor, label=nomes[uf], width=0.75, edgecolor="white", linewidth=0.6)
        pe += h
    for i, t in enumerate(pe):
        ax.text(i, t + pe.max() * 0.015, int(t), ha="center", va="bottom", fontsize=8.5)
    ax.set_ylabel(rotulo)
    ax.set_ylim(0, pe.max() * 1.12)
    ax.yaxis.grid(True, color="#ddd")
    ax.text(8, pe.max() * 0.5, "nenhuma\nnotificação\n(troca do\nsistema)", ha="center", va="center", fontsize=8.5, color="#52514e")
eixos[0].legend(frameon=False, loc="upper right")
eixos[1].set_xticks(range(26))
eixos[1].set_xticklabels(anos, rotation=60)
eixos[1].set_xlabel("Ano")
fig.tight_layout()
fig.savefig(SAIDA / "figura_serie_ano_uf.png")
plt.close(fig)

# 2. CV com a regra nas mesmas cinco dobras
cv = base["cv"]
fig, ax = plt.subplots(figsize=(5.6, 3.8), dpi=250)
# Valores publicados do Random Forest e do XGBoost (reports/validacao_cruzada.md)
barras = [("Random Forest", 0.9102, 0.0187, RF), ("XGBoost", 0.9090, 0.0164, XGB),
          ("Regressão logística\n(todas as features)", cv["RL todas"]["auc"], cv["RL todas"]["auc_dp"], "#6b7f94"),
          ("Regra do\nano anterior", cv["Regra"]["auc"], cv["Regra"]["auc_dp"], REGRA)]
for i, (n, m, d, c) in enumerate(barras):
    ax.bar(i, m, width=0.6, color=c, yerr=d, capsize=5, error_kw={"elinewidth": 1})
    ax.text(i, m + d + 0.015, f"{v(m, 4)}\n± {v(d, 4)}", ha="center", va="bottom", fontsize=8.5)
ax.axhline(0.5, color="#777", ls=":", lw=1)
ax.set_xticks(range(4))
ax.set_xticklabels([b[0] for b in barras], fontsize=9)
ax.set_ylim(0, 1.12)
ax.set_yticks(np.arange(0, 1.01, 0.2))
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: v(x, 1)))
ax.set_ylabel("AUC-ROC média (5 dobras)")
ax.yaxis.grid(True, color="#ddd")
fig.tight_layout()
fig.savefig(SAIDA / "figura_auc_cv.png")
plt.close(fig)

# 3. Três etapas: desenho de validação e nível de comparação
fig, ax = plt.subplots(figsize=(8.2, 4), dpi=200)
grupos = ["CV aleatória\n(anos misturados)", "Temporal agregada\n(anos misturados)", "CV aleatória\n(dentro de cada ano)", "Temporal\n(dentro de cada ano)"]
t = base["temporal"]
series = [("Random Forest", RF, [0.9102, 0.8032, cv["Random Forest"]["dentro_ano_15"]["auc"], 0.6633]),
          ("XGBoost", XGB, [0.9090, 0.7684, cv["XGBoost"]["dentro_ano_15"]["auc"], 0.6471]),
          ("Regressão logística", "#6b7f94", [cv["RL todas"]["auc"], t["RL todas"]["agregada"], cv["RL todas"]["dentro_ano_15"]["auc"], t["RL todas"]["media"]["auc"]]),
          ("Regra do ano anterior", REGRA, [cv["Regra"]["auc"], t["Regra"]["agregada"], cv["Regra"]["dentro_ano_15"]["auc"], t["Regra"]["media"]["auc"]])]
for j, (n, c, ys) in enumerate(series):
    xs = np.arange(4) + (j - 1.5) * 0.2
    ax.bar(xs, ys, width=0.18, color=c, label=n)
    for x, y in zip(xs, ys):
        ax.text(x, y + 0.012, v(y), ha="center", fontsize=8.5)
ax.axhline(0.5, color="#777", ls=":", lw=1)
ax.axvline(1.5, color="#bbb", lw=1)
ax.set_xticks(range(4))
ax.set_xticklabels(grupos)
ax.set_ylim(0, 1.14)
ax.set_yticks(np.arange(0, 1.01, 0.2))
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: v(x, 1)))
ax.set_ylabel("AUC-ROC")
ax.legend(frameon=False, ncol=4, loc="upper center", fontsize=9)
fig.tight_layout()
fig.savefig(SAIDA / "figura_tres_etapas.png")
plt.close(fig)

# 4. Calibração por decil (divisão única)
txt = (R / "metricas_complementares.md").read_text()
fig, ax = plt.subplots(figsize=(5.6, 3.8), dpi=250)
ax.plot([0, 1], [0, 1], ls="--", color=CINZA, lw=1.2, label="Calibração perfeita")
for nome, cor, marca in (("Random Forest", RF, "o"), ("XGBoost", XGB, "s")):
    bloco = txt.split(f"## {nome}")[1].split("Curva de calibração:")[1].split("## ")[0]
    pts = np.array([[float(a), float(b)] for a, b in re.findall(r"^([\d.e-]+),([\d.e-]+)$", bloco, re.M)])
    assert len(pts) == 10
    ax.plot(pts[:, 0], pts[:, 1], "-" + marca, color=cor, ms=5, label=nome)
ax.set_xlabel("Escore médio previsto (por decil)")
ax.set_ylabel("Proporção observada de positivos")
for e in (ax.xaxis, ax.yaxis):
    e.set_major_formatter(plt.FuncFormatter(lambda x, _: v(x, 1)))
ax.set_xlim(0, 1)
ax.set_ylim(-0.02, 1)
ax.yaxis.grid(True, color="#ddd")
ax.legend(frameon=False, loc="upper left")
fig.tight_layout()
fig.savefig(SAIDA / "figura_calibracao.png")
