
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tensorboard.backend.event_processing.event_accumulator import (
    EventAccumulator
)

log_dir = "runs/tp5_captioning"
output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

ea = EventAccumulator(
    log_dir,
    size_guidance={"scalars": 0}
)
ea.Reload()

print("Tags disponibles :", ea.Tags()["scalars"])


def get_series(tag):
    events = ea.Scalars(tag)
    x = [event.step for event in events]
    y = [event.value for event in events]
    return x, y


# =====================================
# FIGURE 1 : TRAIN LOSS / VAL LOSS
# =====================================

epochs_train, train_losses = get_series("Loss/Train")
epochs_val, val_losses = get_series("Loss/Validation")

plt.figure(figsize=(9, 5))

plt.plot(
    epochs_train, train_losses,
    marker="o", label="Train Loss"
)

plt.plot(
    epochs_val, val_losses,
    marker="s", label="Validation Loss"
)

plt.xlabel("Époque")
plt.ylabel("Cross-Entropy Loss")
plt.title("TP5 - Évolution des pertes")
plt.xticks(range(1, 16))
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    output_dir / "tp5_losses.png",
    dpi=200
)
plt.close()


# =====================================
# FIGURE 2 : LEARNING RATE
# =====================================

epochs_lr, lr_values = get_series("LR/Used")

plt.figure(figsize=(9, 5))

plt.step(
    epochs_lr, lr_values,
    where="post", marker="o"
)

plt.yscale("log")
plt.xlabel("Époque")
plt.ylabel("Learning Rate")
plt.title("TP5 - StepLR (step_size=5, gamma=0.1)")
plt.xticks(range(1, 16))
plt.grid(True, alpha=0.3)
plt.tight_layout()

plt.savefig(
    output_dir / "tp5_learning_rate.png",
    dpi=200
)
plt.close()


# =====================================
# RÉSUMÉ
# =====================================

best_idx = min(
    range(len(val_losses)),
    key=lambda i: val_losses[i]
)

print("\nMeilleure époque :", epochs_val[best_idx])
print("Meilleure Validation Loss :", val_losses[best_idx])
print("Dernière Train Loss :", train_losses[-1])
print("Dernière Validation Loss :", val_losses[-1])

print("\nFigures générées :")
print("outputs/tp5_losses.png")
print("outputs/tp5_learning_rate.png")
