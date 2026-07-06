import os
import json
import numpy as np
import tensorflow as tf
from pathlib import Path
from get_gpt2_weights import download_and_load_gpt2


def convert_weights_tf_numpy(models, checkpoint_dir):
    for model_size in models:
        # download gpt model weights
        model_dir = checkpoint_dir / "gpt2" / model_size
        try:
            download_and_load_gpt2(model_size, checkpoint_dir / "gpt2")
        except FileNotFoundError as e:
            print(e)
            return

        tf_ckpt_path = tf.train.latest_checkpoint(str(model_dir))
        if tf_ckpt_path is None:
            raise FileNotFoundError(
                f"TensorFlow checkpoint not found in {model_dir}. "
                f"Run the download step first."
            )

        with open(model_dir / "hparams.json", "r", encoding="utf-8") as file:
            settings = json.load(file)

        raw = {}
        for name, _ in tf.train.list_variables(tf_ckpt_path):
            arr = np.squeeze(tf.train.load_variable(tf_ckpt_path, name))
            raw[name] = arr

        npz_path = model_dir / "model.ckpt.npz"
        np.savez(npz_path, **raw)
        print(f"Done: {npz_path}")


if __name__ == "__main__":
    models = ["355M"]
    CHECKPOINTS_DIR = Path("checkpoints")
    CHECKPOINTS_DIR.mkdir(exist_ok=True)
    convert_weights_tf_numpy(models, CHECKPOINTS_DIR)
