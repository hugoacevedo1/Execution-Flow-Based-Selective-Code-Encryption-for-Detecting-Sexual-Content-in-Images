
import sys
sys.stdout.reconfigure(encoding="utf-8")

import os
import json
import time
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
from PIL import Image
import pandas as pd

#CONFIGURACION
MODEL_NAME  = "efficientnet_lite3"          # modelo ganador
CKPT_PATH   = f"results/{MODEL_NAME}_best.keras"
OUTPUT_DIR  = "results/tflite"
IMG_DIR     = "train"
CSV_PATH    = "train/_classes.csv"
IMG_SIZE    = (280, 280)                    # tam entrada de EfficientNet-Lite3
NUM_CALIB   = 100                           # imagenes para calibracion int8

os.makedirs(OUTPUT_DIR, exist_ok=True) #crea directorio para guardar los modelos
metadata = {}


# 1. CARGAR MODELO KERAS

print(f"  Cargando modelo: {CKPT_PATH}")
print(f"-------------------------------------------------------------")

model = tf.keras.models.load_model(
    CKPT_PATH,
    custom_objects={"KerasLayer": hub.KerasLayer}
)
model.summary()

# Verificar input/output 
print(f"\nInput shape : {model.input_shape}")
print(f"Output shape: {model.output_shape}")


#guardar y medir tamaño de cada version
def save_tflite(tflite_model: bytes, filename: str) -> dict:
    path = os.path.join(OUTPUT_DIR, filename)
    with open(path, "wb") as f:
        f.write(tflite_model)
    size_kb = os.path.getsize(path) / 1024
    print(f"  Guardado: {path}  ({size_kb:.1f} KB)")
    return {"path": path, "size_kb": round(size_kb, 1)}

#testea inferencia en una imagen dummy y devuelve la latencia 
def test_tflite(tflite_path: str, img_size: tuple) -> float:
   
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()

    input_details  = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # Imagen dummy
    dummy = np.random.rand(1, *img_size, 3).astype(np.float32)

    # Warmup
    interpreter.set_tensor(input_details[0]["index"], dummy)
    interpreter.invoke()

    # Medir latencia (10 runs)
    t0 = time.time()
    for _ in range(10):
        interpreter.set_tensor(input_details[0]["index"], dummy)
        interpreter.invoke()
    latency_ms = (time.time() - t0) / 10 * 1000

    output = interpreter.get_tensor(output_details[0]["index"])
    print(f"  Output de prueba: {output[0].round(3)}  (latencia: {latency_ms:.1f} ms)")
    return round(latency_ms, 2)


# CONVERSION FLOAT32 

print("Convirtiendo -> FLOAT32")


converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_f32 = converter.convert()

fname_f32 = f"{MODEL_NAME}_float32.tflite"
info = save_tflite(tflite_f32, fname_f32)
latency = test_tflite(os.path.join(OUTPUT_DIR, fname_f32), IMG_SIZE)
metadata["float32"] = {**info, "latency_ms": latency, "quantization": "none"}


#Conversion FLOAT16
print("Convirtiendo -> FLOAT16")
print(f"-------------------------------------------------------------")

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.target_spec.supported_types = [tf.float16]
tflite_f16 = converter.convert()

fname_f16 = f"{MODEL_NAME}_float16.tflite"
info = save_tflite(tflite_f16, fname_f16)
latency = test_tflite(os.path.join(OUTPUT_DIR, fname_f16), IMG_SIZE)
metadata["float16"] = {**info, "latency_ms": latency, "quantization": "float16"}


# CONVERSION INT8
print("Convirtiendo -> INT8 (con calibracion)")
print(f"-------------------------------------------------------------")

# Cargar imagenes de calibracion desde el dataset
df = pd.read_csv(CSV_PATH).dropna()
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
calib_paths = [
    os.path.join(IMG_DIR, f)
    for f in df["filename"].iloc[:NUM_CALIB]
]

def representative_dataset():
   #calibra cuantizacion int8
    for path in calib_paths:
        try:
            img = Image.open(path).convert("RGB").resize(IMG_SIZE, Image.BILINEAR)
            arr = np.array(img, dtype=np.float32) / 255.0
            yield [arr[np.newaxis, ...]]   # shape (1, alto, ancho, 3)
        except Exception as e:
            print(f"Imagen omitida en calibracion ({path}): {e}")

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations         = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset
# Forzar input/output a float32 para compatibilidad con Android
converter.target_spec.supported_ops = [
    tf.lite.OpsSet.TFLITE_BUILTINS_INT8,
    tf.lite.OpsSet.TFLITE_BUILTINS,     # fallback para ops no cuantizables
]
converter.inference_input_type  = tf.float32  # mantener float32 en IO
converter.inference_output_type = tf.float32  # para facilitar integracion Android

tflite_int8 = converter.convert()

fname_int8 = f"{MODEL_NAME}_int8.tflite"
info = save_tflite(tflite_int8, fname_int8)
latency = test_tflite(os.path.join(OUTPUT_DIR, fname_int8), IMG_SIZE)
metadata["int8"] = {**info, "latency_ms": latency, "quantization": "int8"}


# RESUMEN FINAL
print("  RESUMEN DE CONVERSION")
print(f"-------------------------------------------------------------")
print(f"  {'Version':<12} {'Tamano':>10}   {'Latencia':>12}")
print(f"-------------------------------------------------------------")
for version, info in metadata.items():
    print(f"  {version:<12} {info['size_kb']:>8.1f} KB   {info['latency_ms']:>8.1f} ms")

# Guardar metadata
meta_path = os.path.join(OUTPUT_DIR, "metadata.json")
with open(meta_path, "w") as f:
    json.dump(metadata, f, indent=2)
print(f"\nMetadata guardada en {meta_path}")
print(f"\nArchivos TFLite en: {OUTPUT_DIR}/")

#compara keras vs tflite 

print("  Verificacion: Keras vs TFLite float16")
print(f"-------------------------------------------------------------")
CLASSES = ["naked", "normal", "porn", "sexual"]

# Imagen de prueba real
test_img_path = calib_paths[0]
img = Image.open(test_img_path).convert("RGB").resize(IMG_SIZE, Image.BILINEAR)
img_arr = np.array(img, dtype=np.float32) / 255.0

# Prediccion Keras
keras_pred = model.predict(img_arr[np.newaxis, ...])[0]

# Prediccion TFLite float16
interp = tf.lite.Interpreter(
    model_path=os.path.join(OUTPUT_DIR, fname_f16)
)
interp.allocate_tensors()
interp.set_tensor(interp.get_input_details()[0]["index"],
                  img_arr[np.newaxis, ...])
interp.invoke()
tflite_pred = interp.get_tensor(interp.get_output_details()[0]["index"])[0]

print(f"\n  Imagen de prueba: {os.path.basename(test_img_path)}")
print(f"\n  {'Clase':<10} {'Keras':>8} {'TFLite':>8} {'Diff':>8}")
print(f"-------------------------------------------------------------")
for cls, kp, tp in zip(CLASSES, keras_pred, tflite_pred):
    diff = abs(float(kp) - float(tp))
    print(f"  {cls:<10} {float(kp):>8.4f} {float(tp):>8.4f} {diff:>8.4f}")

max_diff = max(abs(float(k) - float(t))
               for k, t in zip(keras_pred, tflite_pred))
print(f"\n  Diferencia maxima: {max_diff:.6f}")
if max_diff < 0.01:
    print("Conversion correcta (diff < 0.01)")
else:
    print("Diferencia notable")