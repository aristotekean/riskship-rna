"""Build the figures of papers/riskship_ml.tex.

Run from any directory with the project environment (``uv run python
papers/build_ml_figures.py``). The four-model comparison chart is drawn from
the aggregated metrics published in README.md ("Protocolo experimental y
resultados (RNA)", "Programación genética (GP)", "Sistema neuro-difuso
(ANFIS)" and "Aprendizaje automático clásico (ML)"); the other figures are
the ones the executed notebook notebooks/ml_shipment_loss.ipynb exports to
informe/figuras/ml/, copied here. No model is trained and no data record is
read.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

PAPER = Path(__file__).resolve().parent
NOTEBOOK_FIGURES = PAPER.parent / "informe" / "figuras" / "ml"
FIGURES = PAPER / "figuras"
NAVY = "#032F49"
TEAL = "#0C5979"
GOLD = "#B98100"
GREEN = "#2E7D32"

# Test-set mean and sample standard deviation over five seeds (42-46), same
# temporal holdout for the four models. Sources: README.md tables.
METRICS = ["PR-AUC", "ROC-AUC", "Recall@20 %"]
MODELS = {
    "ML (conjunto)": {"mean": [0.7789, 0.8406, 0.5300], "std": [0.0008, 0.0007, 0.0006], "color": GREEN},
    "ANFIS": {"mean": [0.7529, 0.8231, 0.5030], "std": [0.0012, 0.0008, 0.0023], "color": TEAL},
    "RNA": {"mean": [0.7496, 0.8241, 0.5060], "std": [0.0020, 0.0020, 0.0024], "color": NAVY},
    "GP": {"mean": [0.6393, 0.7734, 0.4450], "std": [0.0338, 0.0186, 0.0199], "color": GOLD},
}


def comparison():
    x = np.arange(len(METRICS))
    width = 0.2
    offsets = (np.arange(len(MODELS)) - (len(MODELS) - 1) / 2) * width
    fig, ax = plt.subplots(figsize=(7.1, 2.9), constrained_layout=True)
    for offset, (name, spec) in zip(offsets, MODELS.items()):
        bars = ax.bar(x + offset, spec["mean"], width, yerr=spec["std"], capsize=3,
                      color=spec["color"], label=name, error_kw={"ecolor": "#333333", "linewidth": 1})
        for bar, mean, std in zip(bars, spec["mean"], spec["std"]):
            ax.text(bar.get_x() + bar.get_width() / 2, mean + std + 0.012, f"{mean:.3f}".replace(".", ","),
                    ha="center", va="bottom", fontsize=7, color="#333333")
    ax.set_xticks(x, METRICS)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Valor en el mes de prueba")
    ax.grid(axis="y", color="#D9E3E9", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, ncol=4, loc="upper right", fontsize=8.5)
    fig.savefig(FIGURES / "ml_comparacion_cuatro_modelos.png", dpi=300)
    plt.close(fig)


def copy_notebook_figures():
    for name in ["ml_pr_auc_por_modelo.png", "ml_curva_ganancia.png"]:
        source = NOTEBOOK_FIGURES / name
        if not source.exists():
            raise FileNotFoundError(f"{source} missing: run the ML notebook first")
        Image.open(source).save(FIGURES / name, optimize=True)


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans"})
    comparison()
    copy_notebook_figures()
    print("Built the comparison chart and copied two notebook figures.")
