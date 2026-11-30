import matplotlib.pyplot as plt

models = [
    "Mass-only",
    "Library cosine",
    "E401 DreaMS",
    "E402 Fingerprint",
    "E403 Blend",
]

mrr = [
    0.8237,
    0.8970,
    0.8635,
    0.4981,
    0.8848,
]

fig, ax = plt.subplots(figsize=(10, 6))

bars = ax.bar(models, mrr)

ax.set_ylabel("MRR@25")
ax.set_title("Praveen — DreaMS Experiment Comparison")
ax.set_ylim(0, 1.0)

for bar, value in zip(bars, mrr):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        value + 0.015,
        f"{value:.4f}",
        ha="center",
        va="bottom",
        fontsize=10,
    )

plt.xticks(rotation=15)
plt.tight_layout()

out = "members/Praveen-sud/figure.png"

plt.savefig(
    out,
    dpi=200,
    bbox_inches="tight",
)

print("Saved:", out)