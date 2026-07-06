# convert_weights.py
import os
import json
import numpy as np
import tensorflow as tf

for model_size in ["124M", "355M"]:  # add "355M" etc if needed
    model_dir = f"gpt2/{model_size}"
    tf_ckpt_path = tf.train.latest_checkpoint(model_dir)
    settings = json.load(open(os.path.join(model_dir, "hparams.json")))

    raw = {}
    for name, _ in tf.train.list_variables(tf_ckpt_path):
        arr = np.squeeze(tf.train.load_variable(tf_ckpt_path, name))
        raw[name] = arr

    npz_path = os.path.join(model_dir, "model.ckpt.npz")
    np.savez(npz_path, **raw)
    print(f"Done: {npz_path}")
