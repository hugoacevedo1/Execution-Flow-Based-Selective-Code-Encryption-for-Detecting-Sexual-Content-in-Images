import tensorflow as tf
import tensorflow_hub as hub

CLASSES     = ["naked", "normal", "porn", "sexual"]
NUM_CLASSES = len(CLASSES)

#las url de los modelos las cojo de internet
HUB_URLS = {
    "efficientnet_lite3": "https://tfhub.dev/tensorflow/efficientnet/lite3/feature-vector/2",
    "efficientnet_lite4": "https://tfhub.dev/tensorflow/efficientnet/lite4/feature-vector/2",
    "mobilenetv3":        "https://tfhub.dev/google/imagenet/mobilenet_v3_large_100_224/feature_vector/5",
}

IMG_SIZES = {
    "efficientnet_lite3": (280, 280),
    "efficientnet_lite4": (300, 300),
    "mobilenetv3":        (224, 224),
}


def build_model(model_name: str, trainable_base: bool = False) -> tf.keras.Model:
   
    if model_name not in HUB_URLS:
        raise ValueError(f"model_name debe ser uno de: {list(HUB_URLS.keys())}")

    img_size = IMG_SIZES[model_name]
    url      = HUB_URLS[model_name]

    inputs = tf.keras.Input(shape=(*img_size, 3), name="input_image")

    # Base pre-entrenada desde TF Hub
    base = hub.KerasLayer(url, trainable=trainable_base, name="base_model")
    x    = base(inputs, training=False)   # training=False lo congela

    # Cabeza de clasificación multilabel
    x = tf.keras.layers.Dropout(0.3, name="dropout")(x)
    x = tf.keras.layers.Dense(128, activation="relu", name="dense_128")(x)
    outputs = tf.keras.layers.Dense(
        NUM_CLASSES, activation="sigmoid", name="predictions"
    )(x)

    model = tf.keras.Model(inputs, outputs, name=model_name)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",          # correcto para multilabel
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.AUC(name="auc", multi_label=True),
        ],
    )
    return model