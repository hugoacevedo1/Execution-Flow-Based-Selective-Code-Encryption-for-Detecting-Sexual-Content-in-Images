

import os
import json
import time

import tensorflow as tf

from dataset import ContentDataset
from model   import build_model

# CONFIGURACIÓN 
IMG_DIR     = "train" # carpeta con las imágenes
CSV_PATH    = "train/_classes.csv"
RESULTS_DIR = "results" #carpeta para guardar resultados

EPOCHS      = 20
BATCH_SIZE  = 32
MODEL_NAMES = ["efficientnet_lite3", "efficientnet_lite4", "mobilenetv3"]


os.makedirs(RESULTS_DIR, exist_ok=True)
summary = {}

for model_name in MODEL_NAMES:
    print(f"\n{'='*60}")
    print(f"  Entrenando: {model_name}")
    print(f"{'='*60}")

    # Dataset
    ds       = ContentDataset(IMG_DIR, CSV_PATH, model_name, val_split=0.2)
    train_ds = ds.get_train(BATCH_SIZE)
    val_ds   = ds.get_val(BATCH_SIZE)

    # Modelo
    model = build_model(model_name, trainable_base=False)
    model.summary()

    # Callbacks
    ckpt_path = os.path.join(RESULTS_DIR, f"{model_name}_best.keras")

    callbacks = [
        # Guarda el mejor modelo según val_accuracy
        tf.keras.callbacks.ModelCheckpoint(
            ckpt_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        # Para si no mejora val_accuracy en 5 épocas consecutivas, evita sobreajsute
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        # Reduce LR si val_loss se estanca
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
        # guarda logs
        tf.keras.callbacks.CSVLogger(
            os.path.join(RESULTS_DIR, f"{model_name}_log.csv")
        ),
    ]

    # Entrenamiento
    t0 = time.time()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
    )
    elapsed = time.time() - t0

    # Guardar historia de entrenamiento
    hist_path = os.path.join(RESULTS_DIR, f"{model_name}_history.json")
    with open(hist_path, "w") as f:
        json.dump(
            {k: [float(v) for v in vals] for k, vals in history.history.items()},
            f, indent=2,
        )

    best_val_acc = max(history.history["val_accuracy"])
    best_val_auc = max(history.history["val_auc"])
    summary[model_name] = {
        "best_val_accuracy": round(best_val_acc, 4),
        "best_val_auc":      round(best_val_auc, 4),
        "train_time_sec":    round(elapsed, 1),
        "epochs_run":        len(history.history["loss"]),
    }
    print(f"\n[{model_name}] Mejor val_accuracy={best_val_acc:.4f}  AUC={best_val_auc:.4f}  "
          f"Tiempo={elapsed:.0f}s")

# Guardar resumen global
summary_path = os.path.join(RESULTS_DIR, "summary.json")
with open(summary_path, "w") as f:
    json.dump(summary, f, indent=2)

print(f"\nEntrenamiento completado. Resumen en {summary_path}")
print("\nResumen:")
for m, v in summary.items():
    print(f"  {m:<25} acc={v['best_val_accuracy']}  auc={v['best_val_auc']}  "
          f"t={v['train_time_sec']}s  epochs={v['epochs_run']}")