import matplotlib.pyplot as plt

epochs = [10, 25, 50, 100, 200, 500]
knn = [0.6687, 0.7034, 0.7264, 0.7140, 0.7503, 0.8753]
probe = [0.7315, 0.7593, 0.7700, 0.7751, 0.7957, 0.8887]

plt.figure(figsize=(7, 4.5))
plt.plot(epochs, knn, marker="o", label="k-NN - enseignant")
plt.plot(epochs, probe, marker="o", label="Sonde linéaire - enseignant")

plt.scatter([30], [0.7800], marker="x", s=90, label="Notre SimCLR 30 - k-NN")
plt.scatter([30], [0.8110], marker="x", s=90, label="Notre SimCLR 30 - sonde")

plt.xscale("log")
plt.xlabel("Nombre d'époques")
plt.ylabel("Précision")
plt.title("Évolution des représentations SimCLR")
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.savefig("figures/ex2_simclr_budget.png", dpi=180)
