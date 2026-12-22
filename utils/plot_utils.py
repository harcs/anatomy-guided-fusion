"""Training and evaluation plots."""
from pathlib import Path


def save_validation_plot(history, fold_idx, evaluation_name, output_dir, model_name):
    """Save loss and macro classification metrics for one fold."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{model_name}_fold_{fold_idx}.png"
    epochs = history["epoch"]

    figure, (loss_axis, metric_axis) = plt.subplots(1, 2, figsize=(12, 5))
    loss_axis.plot(epochs, history["train_loss"], marker="o", label="Train loss")
    loss_axis.plot(epochs, history["eval_loss"], marker="o", label=f"{evaluation_name} loss")
    loss_axis.set(title=f"Fold {fold_idx} loss", xlabel="Epoch", ylabel="Composite BCE loss")
    loss_axis.grid(alpha=0.3)
    loss_axis.legend()

    for metric_name in ("precision", "recall", "f1", "auroc", "auprc"):
        metric_axis.plot(epochs, history[metric_name], marker="o", label=metric_name.title())
    metric_axis.set(
        title=f"Fold {fold_idx} {evaluation_name.lower()} performance",
        xlabel="Epoch",
        ylabel="Macro score",
        ylim=(0.0, 1.0),
    )
    metric_axis.grid(alpha=0.3)
    metric_axis.legend()
    figure.suptitle(f"{model_name} – {evaluation_name} performance per epoch")
    figure.tight_layout()
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved {evaluation_name.lower()} performance plot to {output_path}")
