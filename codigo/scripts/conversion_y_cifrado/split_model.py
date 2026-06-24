
import sys
sys.stdout.reconfigure(encoding="utf-8")

import os
import argparse
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub


def parse_args():
    parser = argparse.ArgumentParser(
        description="Divide un modelo Keras en backbone + clasificador TFLite"
    )
    parser.add_argument("model_path", help="Ruta al modelo .keras entrenado")
    parser.add_argument("output_dir", help="Directorio donde guardar los .tflite")
    return parser.parse_args()

#busca la capa donde sale el output del backbone
def find_cut_layer(model):
   
    for layer in model.layers:
        # Buscar por nombre conocido
        if layer.name == "base_model":
            return layer.name
        # Buscar hub.KerasLayer por tipo
        if isinstance(layer, hub.KerasLayer):
            return layer.name

    # Buscar la capa que coincida con la salida del backbone
    for layer in model.layers:
        out_shape = layer.output_shape
        if isinstance(out_shape, tuple) and len(out_shape) == 2 and out_shape[1] == 1280:
            return layer.name

    return None


def list_layers(model):
    print("\n  LISTADO COMPLETO DE CAPAS:")
    print(f"  {'#':<4} {'Nombre':<30} {'Tipo':<25} {'Output Shape'}")
    print(f"  {'-'*90}")
    for i, layer in enumerate(model.layers):
        out_shape = getattr(layer, 'output_shape', 'N/A')
        print(f"  {i:<4} {layer.name:<30} {layer.__class__.__name__:<25} {out_shape}")


def build_backbone(model, cut_layer_name):
    cut_layer = model.get_layer(cut_layer_name)
    backbone = tf.keras.Model(
        inputs=model.input,
        outputs=cut_layer.output,
        name="backbone"
    )
    return backbone


def build_classifier(model, cut_layer_name):

    cut_layer = model.get_layer(cut_layer_name)
    feature_dim = cut_layer.output_shape[-1]  

    # Nueva entrada con la dimension del feature vector
    classifier_input = tf.keras.Input(shape=(feature_dim,), name="features_input")

    # Reconstruir la cadena de capas post-backbone
    x = classifier_input
    found_cut = False
    for layer in model.layers:
        if layer.name == cut_layer_name:
            found_cut = True
            continue
        if not found_cut:
            continue
        # Aplicar cada capa posterior al corte
        x = layer(x)

    classifier = tf.keras.Model(
        inputs=classifier_input,
        outputs=x,
        name="clasificador"
    )
    return classifier


def convert_to_tflite_f16(keras_model, output_path):
    converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    tflite_bytes = converter.convert()

    with open(output_path, "wb") as f:
        f.write(tflite_bytes)

    return tflite_bytes


def get_tflite_io_shapes(tflite_path):
    interpreter = tf.lite.Interpreter(model_path=tflite_path)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    return (
        input_details[0]["shape"].tolist(),
        input_details[0]["dtype"],
        output_details[0]["shape"].tolist(),
        output_details[0]["dtype"],
    )


def verify_pipeline(backbone_path, classifier_path):
    # Backbone
    interp_bb = tf.lite.Interpreter(model_path=backbone_path)
    interp_bb.allocate_tensors()
    inp_bb = interp_bb.get_input_details()
    out_bb = interp_bb.get_output_details()

    dummy_img = np.random.rand(1, 280, 280, 3).astype(np.float32)
    interp_bb.set_tensor(inp_bb[0]["index"], dummy_img)
    interp_bb.invoke()
    features = interp_bb.get_tensor(out_bb[0]["index"])

    # Clasificador
    interp_cls = tf.lite.Interpreter(model_path=classifier_path)
    interp_cls.allocate_tensors()
    inp_cls = interp_cls.get_input_details()
    out_cls = interp_cls.get_output_details()

    interp_cls.set_tensor(inp_cls[0]["index"], features)
    interp_cls.invoke()
    probs = interp_cls.get_tensor(out_cls[0]["index"])

    return features, probs


def main():
    args = parse_args()

    if not os.path.isfile(args.model_path):
        print(f"ERROR: No se encuentra el modelo: {args.model_path}")
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)

    # Cargar modelo 
    print(f"  Cargando modelo: {args.model_path}")
    print(f"-------------------------------------------------------------")

    model = tf.keras.models.load_model(
        args.model_path,
        custom_objects={"KerasLayer": hub.KerasLayer}
    )

    print(f"  Input shape : {model.input_shape}")
    print(f"  Output shape: {model.output_shape}")

    # Encontrar capa de corte 
    cut_layer_name = find_cut_layer(model)

    if cut_layer_name is None:
        print("\n  ERROR: No se encontro la capa de corte automaticamente.")
        list_layers(model)
        sys.exit(1)

    cut_layer = model.get_layer(cut_layer_name)
    print(f"\n  Capa de corte encontrada: '{cut_layer_name}'")
    print(f"  Tipo: {cut_layer.__class__.__name__}")
    print(f"Output shape: {cut_layer.output_shape}")

    # Mostrar todas las capas para referencia
    list_layers(model)

    #Construir submodelos
    
    print("  Construyendo submodelos")
    print(f"-------------------------------------------------------------")

    backbone = build_backbone(model, cut_layer_name)
    print(f"\n  BACKBONE:")
    print(f"    Input:  {backbone.input_shape}")
    print(f"    Output: {backbone.output_shape}")

    classifier = build_classifier(model, cut_layer_name)
    print(f"\n  CLASIFICADOR:")
    print(f"    Input:  {classifier.input_shape}")
    print(f"    Output: {classifier.output_shape}")

    #Exportar a TFLite con float16
    print(f"\n{'='*60}")
    print("  Exportando a TFLite (float16)")
    print(f"{'='*60}")

    backbone_path = os.path.join(args.output_dir, "backbone.tflite")
    classifier_path = os.path.join(args.output_dir, "clasificador.tflite")

    print("\n  Convirtiendo backbone...")
    convert_to_tflite_f16(backbone, backbone_path)

    print("  Convirtiendo clasificador...")
    convert_to_tflite_f16(classifier, classifier_path)

    #Verificar shapes de los TFLite
    
    print("  Shapes de los modelos TFLite")
    print(f"-------------------------------------------------------------")

    bb_in_shape, bb_in_dtype, bb_out_shape, bb_out_dtype = get_tflite_io_shapes(backbone_path)
    cl_in_shape, cl_in_dtype, cl_out_shape, cl_out_dtype = get_tflite_io_shapes(classifier_path)

    print(f"\n  BACKBONE (backbone.tflite):")
    print(f"    Entrada: {bb_in_shape}  dtype={bb_in_dtype}")
    print(f"    Salida:  {bb_out_shape}  dtype={bb_out_dtype}")

    print(f"\n  CLASIFICADOR (clasificador.tflite):")
    print(f"    Entrada: {cl_in_shape}  dtype={cl_in_dtype}")
    print(f"    Salida:  {cl_out_shape}  dtype={cl_out_dtype}")

    # Verificar compatibilidad
    compatible = bb_out_shape == cl_in_shape
    print(f"\n  Compatibilidad backbone salida <-> clasificador entrada: ", end="")
    if compatible:
        print("OK")
    else:
        print(f"FALLO ({bb_out_shape} != {cl_in_shape})")

    # Tamano de ficheros
   
    print("  Tamano de ficheros")
    print(f"-------------------------------------------------------------")


    bb_size_kb = os.path.getsize(backbone_path) / 1024
    cl_size_kb = os.path.getsize(classifier_path) / 1024
    total_kb = bb_size_kb + cl_size_kb

    print(f"\n  backbone.tflite:     {bb_size_kb:>10.1f} KB")
    print(f"  clasificador.tflite: {cl_size_kb:>10.1f} KB")
    print(f"  {'─'*35}")
    print(f"  Total:               {total_kb:>10.1f} KB")

    # Verificacion end-to-end
    print(f"\n{'='*60}")
    print("  Verificacion end-to-end (imagen dummy)")
    print(f"{'='*60}")

    features, probs = verify_pipeline(backbone_path, classifier_path)

    classes = ["naked", "normal", "porn", "sexual"]
    print(f"\n  Features shape: {features.shape}  (esperado: (1, 1280))")
    print(f"  Output shape:   {probs.shape}  (esperado: (1, 4))")
    print(f"\n  Probabilidades de prueba:")
    for cls, p in zip(classes, probs[0]):
        print(f"    {cls:<10} {float(p):.4f}")

    # Comparar con modelo completo
    print(f"\n  Comparando con modelo completo...")
    dummy_img = np.random.rand(1, 280, 280, 3).astype(np.float32)

    # Modelo completo TFLite (convertir en memoria para comparar)
    converter_full = tf.lite.TFLiteConverter.from_keras_model(model)
    converter_full.optimizations = [tf.lite.Optimize.DEFAULT]
    converter_full.target_spec.supported_types = [tf.float16]
    full_tflite = converter_full.convert()
    full_path = os.path.join(args.output_dir, "_full_temp.tflite")
    with open(full_path, "wb") as f:
        f.write(full_tflite)

    # Inferencia modelo completo
    interp_full = tf.lite.Interpreter(model_path=full_path)
    interp_full.allocate_tensors()
    interp_full.set_tensor(interp_full.get_input_details()[0]["index"], dummy_img)
    interp_full.invoke()
    full_probs = interp_full.get_tensor(interp_full.get_output_details()[0]["index"])

    # Inferencia pipeline split
    interp_bb = tf.lite.Interpreter(model_path=backbone_path)
    interp_bb.allocate_tensors()
    interp_bb.set_tensor(interp_bb.get_input_details()[0]["index"], dummy_img)
    interp_bb.invoke()
    split_features = interp_bb.get_tensor(interp_bb.get_output_details()[0]["index"])

    interp_cls = tf.lite.Interpreter(model_path=classifier_path)
    interp_cls.allocate_tensors()
    interp_cls.set_tensor(interp_cls.get_input_details()[0]["index"], split_features)
    interp_cls.invoke()
    split_probs = interp_cls.get_tensor(interp_cls.get_output_details()[0]["index"])

    print(f"\n  {'Clase':<10} {'Completo':>10} {'Split':>10} {'Diff':>10}")
    print(f"  {'-'*42}")
    for cls, fp, sp in zip(classes, full_probs[0], split_probs[0]):
        diff = abs(float(fp) - float(sp))
        print(f"  {cls:<10} {float(fp):>10.4f} {float(sp):>10.4f} {diff:>10.6f}")

    max_diff = max(abs(float(f) - float(s))
                   for f, s in zip(full_probs[0], split_probs[0]))
    print(f"\n  Diferencia maxima: {max_diff:.6f}")
    if max_diff < 0.01:
        print("  OK Los submodelos producen resultados equivalentes al modelo completo")
    else:
        print("  !! Diferencia notable, revisar la separacion")

    # Limpiar temporal
    os.remove(full_path)

    print("  COMPLETADO")
    print(f"-------------------------------------------------------------")

    print(f"  Ficheros generados en: {args.output_dir}/")
    print(f"    - backbone.tflite     ({bb_size_kb:.1f} KB)")
    print(f"    - clasificador.tflite ({cl_size_kb:.1f} KB)")
    print()


if __name__ == "__main__":
    main()
