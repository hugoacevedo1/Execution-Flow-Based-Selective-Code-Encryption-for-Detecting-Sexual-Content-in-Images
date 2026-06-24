import os
import numpy as np
import pandas as pd
from PIL import Image
import tensorflow as tf

# Orden de clases
CLASSES = ['naked', 'normal', 'porn', 'sexual']

# Tamaño de entrada de cada modelo
IMG_SIZES = {
    'efficientnet_lite3': (280, 280),
    'efficientnet_lite4': (300, 300),
    'mobilenetv3':        (224, 224),
}


class ContentDataset:
 
    def __init__(self, img_dir: str, csv_path: str,
                 model_name: str, val_split: float = 0.2, seed: int = 42):
        self.img_dir    = img_dir
        self.model_name = model_name
        self.img_size   = IMG_SIZES[model_name]

        df = pd.read_csv(csv_path)
        df = df.dropna(subset=['filename'] + CLASSES)
        df[CLASSES] = df[CLASSES].astype(int)

        # Shuffle reproducible y split train / val
        df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
        split = int(len(df) * (1 - val_split))
        self.train_df = df.iloc[:split].reset_index(drop=True)
        self.val_df   = df.iloc[split:].reset_index(drop=True)

        print(f"[{model_name}] Train: {len(self.train_df)} | Val: {len(self.val_df)}")

   
    def _load_image(self, path: str, img_size: tuple) -> np.ndarray:
        img = Image.open(path).convert("RGB")
        img = img.resize(img_size, Image.BILINEAR)
        return np.array(img, dtype=np.float32) / 255.0


    def _df_to_dataset(self, df: pd.DataFrame,
                       batch_size: int = 32,
                       shuffle: bool = False) -> tf.data.Dataset:
        paths  = [os.path.join(self.img_dir, f) for f in df["filename"]]
        labels = df[CLASSES].values.astype(np.float32)
        size   = self.img_size

        def generator():
            for p, lbl in zip(paths, labels):
                try:
                    img = self._load_image(p, size)
                    yield img, lbl
                except Exception as e:
                    print(f"  [!] Imagen omitida ({p}): {e}")

        ds = tf.data.Dataset.from_generator(
            generator,
            output_signature=(
                tf.TensorSpec(shape=(*size, 3), dtype=tf.float32),
                tf.TensorSpec(shape=(len(CLASSES),), dtype=tf.float32),
            )
        )
        if shuffle:
            ds = ds.shuffle(buffer_size=512, seed=42)
        return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    def get_train(self, batch_size: int = 32) -> tf.data.Dataset:
        return self._df_to_dataset(self.train_df, batch_size, shuffle=True)

    def get_val(self, batch_size: int = 32) -> tf.data.Dataset:
        return self._df_to_dataset(self.val_df, batch_size, shuffle=False)

    def get_val_labels(self) -> np.ndarray:
        return self.val_df[CLASSES].values.astype(np.float32)