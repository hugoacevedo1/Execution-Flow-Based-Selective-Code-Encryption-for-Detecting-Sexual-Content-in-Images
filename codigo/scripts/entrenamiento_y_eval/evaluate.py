import os
import json

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    hamming_loss,
    roc_auc_score,
)
import tensorflow as tf
import tensorflow_hub as hub

from dataset import ContentDataset
from model   import IMG_SIZES

# CONFIGURACIÓN
IMG_DIR     = "train"
CSV_PATH    = "train/_classes.csv"
RESULTS_DIR = "results"
BATCH_SIZE  = 32
THRESHOLD   = 0.5               # umbral para binarizar probabilidades
CLASSES     = ["naked", "normal", "porn", "sexual"]
MODEL_NAMES = ["efficientnet_lite3", "efficientnet_lite4", "mobilenetv3"]


os.makedirs(RESULTS_DIR, exist_ok=True)
all_metrics = {}


# EVALUACIÓN POR MODELO
for model_name in MODEL_NAMES:
    print(f"  Evaluando: {model_name}")
    print(f"--------------------------------------------------------")
    ckpt_path = os.path.join(RESULTS_DIR, f"{model_name}_best.keras")
    if not os.path.exists(ckpt_path):
        print(f"Checkpoint no encontrado en {ckpt_path}. Saltando.")
        continue

    # Dataset de validación
    ds     = ContentDataset(IMG_DIR, CSV_PATH, model_name, val_split=0.2)
    val_ds = ds.get_val(BATCH_SIZE)
    y_true = ds.get_val_labels()   # (N, 4)

    #Predicciones
    model  = tf.keras.models.load_model(
        ckpt_path,
        custom_objects={"KerasLayer": hub.KerasLayer}
    )
    y_prob = model.predict(val_ds, verbose=1)   # (N, 4) probabilidades

    # Alinear longitudes
    n      = min(len(y_true), len(y_prob))
    y_true = y_true[:n]
    y_prob = y_prob[:n]
    y_pred = (y_prob >= THRESHOLD).astype(int)

    #Métricas multilabel
    hamming    = hamming_loss(y_true, y_pred)
    f1_macro   = f1_score(y_true, y_pred, average="macro",  zero_division=0)
    f1_micro   = f1_score(y_true, y_pred, average="micro",  zero_division=0)
    f1_per_cls = f1_score(y_true, y_pred, average=None,     zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_prob, average="macro")
    except ValueError:
        auc = float("nan")
    exact_match = np.mean(np.all(y_pred == y_true, axis=1))

    all_metrics[model_name] = {
        "hamming_loss":    round(float(hamming),      4),
        "f1_macro":        round(float(f1_macro),     4),
        "f1_micro":        round(float(f1_micro),     4),
        "roc_auc_macro":   round(float(auc),          4),
        "exact_match_acc": round(float(exact_match),  4),
        "f1_per_class": {cls: round(float(f), 4)
                         for cls, f in zip(CLASSES, f1_per_cls)},
    }

    print(f"  Hamming Loss    : {hamming:.4f}   (0 = perfecto)")
    print(f"  F1 Macro        : {f1_macro:.4f}")
    print(f"  F1 Micro        : {f1_micro:.4f}")
    print(f"  ROC-AUC Macro   : {auc:.4f}")
    print(f"  Exact Match Acc : {exact_match:.4f}  (todas las etiquetas correctas)")
    print()
    print(classification_report(y_true, y_pred,
                                 target_names=CLASSES, zero_division=0))

    #Curvas de entrenamiento
    hist_path = os.path.join(RESULTS_DIR, f"{model_name}_history.json")
    if os.path.exists(hist_path):
        with open(hist_path) as f:
            hist = json.load(f)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        fig.suptitle(f"{model_name} — Curvas de Entrenamiento", fontsize=13,
                     fontweight="bold")

        axes[0].plot(hist["accuracy"],     label="Train Acc",  linewidth=2)
        axes[0].plot(hist["val_accuracy"], label="Val Acc",    linewidth=2, linestyle="--")
        axes[0].set_title("Accuracy (Binary)")
        axes[0].set_xlabel("Época"); axes[0].set_ylabel("Accuracy")
        axes[0].legend(); axes[0].grid(True, alpha=0.3)

        axes[1].plot(hist["loss"],     label="Train Loss", linewidth=2)
        axes[1].plot(hist["val_loss"], label="Val Loss",   linewidth=2, linestyle="--")
        axes[1].set_title("Binary Crossentropy Loss")
        axes[1].set_xlabel("Época"); axes[1].set_ylabel("Loss")
        axes[1].legend(); axes[1].grid(True, alpha=0.3)

        plt.tight_layout()
        curve_path = os.path.join(RESULTS_DIR, f"{model_name}_curves.png")
        plt.savefig(curve_path, dpi=130, bbox_inches="tight")
        plt.close()
        print(f"  Curvas guardadas en {curve_path}")

    # Matrices de Confusión (2×2 grid, una por clase)
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    fig.suptitle(f"{model_name} — Matrices de Confusión por Clase",
                 fontsize=14, fontweight="bold", y=0.98)

    for idx, cls in enumerate(CLASSES):
        row, col = divmod(idx, 2)
        ax = axes[row][col]

        # labels=[0,1] fuerza la forma 2×2 aunque solo exista una clase en val
        cm = confusion_matrix(y_true[:, idx], y_pred[:, idx], labels=[0, 1])

        im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
        ax.set_title(f"Clase: {cls}", fontsize=12, fontweight="bold", pad=8)
        ax.set_xlabel("Predicho", fontsize=10)
        ax.set_ylabel("Real",     fontsize=10)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Neg (0)", "Pos (1)"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Neg (0)", "Pos (1)"])
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        # Etiquetas de los cuadrantes con TN / FP / FN / TP
        labels_cm = [["TN", "FP"], ["FN", "TP"]]
        thresh    = cm.max() / 2.0
        for r in range(2):
            for c in range(2):
                color = "white" if cm[r, c] > thresh else "black"
                ax.text(c, r,
                        f"{labels_cm[r][c]}\n{cm[r, c]}",
                        ha="center", va="center",
                        color=color, fontsize=12, fontweight="bold")

    plt.tight_layout()
    cm_path = os.path.join(RESULTS_DIR, f"{model_name}_confusion_matrices.png")
    plt.savefig(cm_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Matrices de confusión guardadas en {cm_path}")



# TABLA Y GRÁFICA COMPARATIVA FINAL

if not all_metrics:
    print("\n[!] No hay métricas para comparar. Ejecuta train.py primero.")
else:
    # Tabla comparativa por consola
    flat = {m: {k: v for k, v in vals.items() if k != "f1_per_class"}
            for m, vals in all_metrics.items()}
    df_comp = pd.DataFrame(flat).T
    print("\n" + "="*60)
    print("TABLA COMPARATIVA FINAL")
    print("="*60)
    print(df_comp.to_string())

    # JSON final
    with open(os.path.join(RESULTS_DIR, "metrics.json"), "w") as f:
        json.dump(all_metrics, f, indent=2)

    print("\nEvaluación completada.")