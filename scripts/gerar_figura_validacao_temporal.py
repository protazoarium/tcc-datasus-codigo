"""Figura 6: AUC-ROC por ano de teste (validação temporal, ajuste por origem) vs. regra do ano anterior e CV aleatória."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

o = json.loads(Path("reports/validacao_temporal_agregada.json").read_text())
rf, xg, rg = (o[k]["por_ano"] for k in ("Random Forest|com ano", "XGBoost|com ano", "Casos do ano anterior|regra"))
anos = [int(a) for a in rf]
x = range(len(anos))  # eixo categórico: só os anos de teste válidos
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"]})
fig, ax = plt.subplots(figsize=(10, 5.6), dpi=200, facecolor="#fdfcfa")
ax.set_facecolor("#fdfcfa")
ax.plot(x, [rf[str(a)]["auc_roc"] for a in anos], "-o", color="#2b7bdc", lw=2.2, ms=6, label="Random Forest (temporal)")
ax.plot(x, [xg[str(a)]["auc_roc"] for a in anos], "-o", color="#ee6c33", lw=2.2, ms=6, label="XGBoost (temporal)")
ax.plot(x, [rg[str(a)]["auc_roc"] for a in anos], "--s", color="#d62f3f", lw=1.8, ms=5, label="Regra: casos do ano anterior (temporal)")
ax.axhline(0.91, color="#555", ls=":", lw=2)
ax.text(0, 0.925, "CV aleatória (média ≈ 0,91)", style="italic", color="#555")
ax.axhline(0.5, color="#bbb", lw=1)
ax.set_xticks(list(x))
ax.set_xticklabels([f"{a}\n(n={rf[str(a)]['positivos']})" for a in anos], fontsize=8)
ax.set_xlabel("Ano de teste (n = município-anos de risco no ano)")
ax.set_ylabel("AUC-ROC (treino em anos ≤ t, teste em t+1)")
ax.set_ylim(0, 1.02)
ax.yaxis.grid(True, color="#ddd")
ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(loc="lower left", frameon=False)
fig.tight_layout()
fig.savefig("reports/figura_validacao_temporal.png")
