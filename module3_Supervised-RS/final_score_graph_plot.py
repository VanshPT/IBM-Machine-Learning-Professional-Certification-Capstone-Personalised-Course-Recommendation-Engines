import matplotlib.pyplot as plt

rmse_scores = {
    "KNN CF": 0.947,
    "NMF CF": 2.998,
    "Neural Embedding CF": 0.172,
}

models = list(rmse_scores.keys())
values = list(rmse_scores.values())

plt.figure(figsize=(8, 4))
bars = plt.bar(models, values)

# add value labels on top
for b, v in zip(bars, values):
    plt.text(
        b.get_x() + b.get_width() / 2,
        v + 0.02,
        f"{v:.3f}",
        ha="center",
        va="bottom",
        fontsize=9,
    )

plt.ylabel("RMSE (lower is better)")
plt.title("RMSE comparison of collaborative-filtering models")
plt.ylim(0, max(values) + 0.5)
plt.grid(axis="y", alpha=0.2)
plt.show()
