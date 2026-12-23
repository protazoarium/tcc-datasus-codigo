"""Efeito da busca de hiperparâmetros na AUC-ROC (validação cruzada).

Valores de reports/comparacao_ajuste_hiperparametros.md. Legenda fora da área das barras
(a anterior sobrepunha as barras e escondia a chave de "Padrão").
Uso: uv run --with matplotlib python scripts/gerar_figura_hiperparametros.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

AZUL_RF, AZUL_CLARO = "#2a78d6", "#a9c9ee"
CINZA_EIXO, CINZA_TEXTO, TINTA, SUPERFICIE = "#c9c8c3", "#52514e", "#0b0b0b", "#fcfcfb"
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "Liberation Serif", "DejaVu Serif"]
plt.rcParams["text.color"] = TINTA

modelos = ["Random Forest", "XGBoost"]
padrao, padrao_dp = [0.8153, 0.8888], [0.0406, 0.0172]
ajust, ajust_dp = [0.9102, 0.9090], [0.0187, 0.0164]
virg = lambda v: f"{v:.4f}".replace(".", ",")

fig, ax = plt.subplots(figsize=(5.5, 3.7), dpi=300)
fig.patch.set_facecolor(SUPERFICIE)
ax.set_facecolor(SUPERFICIE)
x, w = np.arange(2), 0.32
kw = dict(capsize=4, error_kw={"elinewidth": 1, "ecolor": TINTA}, zorder=3, width=w)
b1 = ax.bar(x - w / 2 - 0.02, padrao, yerr=padrao_dp, color=AZUL_CLARO, edgecolor=AZUL_RF, linewidth=0.8, **kw)
b2 = ax.bar(x + w / 2 + 0.02, ajust, yerr=ajust_dp, color=AZUL_RF, **kw)
for bars, ms, ds in ((b1, padrao, padrao_dp), (b2, ajust, ajust_dp)):
    for b, m, d in zip(bars, ms, ds):
        ax.text(b.get_x() + b.get_width() / 2, m + d + 0.012, virg(m), ha="center", va="bottom", fontsize=8.3)
ax.set_xticks(x)
ax.set_xticklabels(modelos, fontsize=10)
ax.set_ylabel("AUC-ROC média (5 dobras)", fontsize=9.5, color=CINZA_TEXTO)
ax.set_ylim(0, 1.08)
ax.set_yticks(np.arange(0, 1.01, 0.2))
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.2f}".replace(".", ",")))
ax.grid(axis="y", color=CINZA_EIXO, linewidth=0.7, zorder=0)
ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(CINZA_EIXO)
ax.tick_params(axis="y", labelsize=8.5, colors=CINZA_TEXTO, length=0)
ax.tick_params(axis="x", length=0)
fig.legend(handles=[Patch(facecolor=AZUL_CLARO, edgecolor=AZUL_RF, label="Padrão"),
                    Patch(facecolor=AZUL_RF, label="Ajustado (busca em grade)")],
           loc="lower center", ncol=2, frameon=False, fontsize=8.8, bbox_to_anchor=(0.54, 0.0))
fig.subplots_adjust(left=0.13, right=0.98, top=0.97, bottom=0.2)
saida = Path(__file__).resolve().parents[1] / "reports" / "figura_hiperparametros.png"
fig.savefig(saida, dpi=300, facecolor=SUPERFICIE)
print(saida)
