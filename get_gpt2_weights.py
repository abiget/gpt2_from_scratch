import os
import json
import numpy as np
import requests
from tqdm import tqdm


def download_and_load_gpt2(model_size, models_dir):
    allowed_sizes = ("124M", "355M", "774M", "1558M")
    if model_size not in allowed_sizes:
        raise ValueError(f"Model size not in {allowed_sizes}")

    model_dir = os.path.join(models_dir, model_size)
    base_url = "https://openaipublic.blob.core.windows.net/gpt-2/models"
    backup_base_url = "https://f001.backblazeb2.com/file/LLMs-from-scratch/gpt2"
    filenames = [
        "checkpoint",
        "encoder.json",
        "hparams.json",
        "model.ckpt.data-00000-of-00001",
        "model.ckpt.index",
        "model.ckpt.meta",
        "vocab.bpe",
    ]

    os.makedirs(model_dir, exist_ok=True)
    for filename in filenames:
        file_url = os.path.join(base_url, model_size, filename)
        backup_url = os.path.join(backup_base_url, model_size, filename)
        file_path = os.path.join(model_dir, filename)
        download_file(file_url, file_path, backup_url)


def load_numpy_weights(model_size, models_dir):
    model_dir = os.path.join(models_dir, model_size)
    if not os.path.exists(model_dir):
        raise FileNotFoundError(
            f"Model directory not found: {model_dir}\n"
            f"Run download_and_load_gpt2 first to download the model."
        )
    with open(os.path.join(model_dir, "hparams.json"), "r", encoding="utf-8") as file:
        settings = json.load(file)

    npz_path = os.path.join(model_dir, "model.ckpt.npz")
    if not os.path.exists(npz_path):
        raise FileNotFoundError(
            f"Weight cache not found: {npz_path}\n"
            f"Run convert_weights.py first to generate it."
        )

    print(f"Loading weights from {npz_path} ...")
    raw = dict(np.load(npz_path, allow_pickle=False))
    params = _arrays_to_params(raw, settings)
    return settings, params


def _arrays_to_params(raw, settings):
    params = {"blocks": [{} for _ in range(settings["n_layer"])]}
    for name, variable_array in raw.items():
        variable_array = np.squeeze(variable_array)
        variable_name_parts = name.split("/")[1:]
        target_dict = params
        if variable_name_parts[0].startswith("h"):
            layer_number = int(variable_name_parts[0][1:])
            target_dict = params["blocks"][layer_number]
        for key in variable_name_parts[1:-1]:
            target_dict = target_dict.setdefault(key, {})
        target_dict[variable_name_parts[-1]] = variable_array
    return params


def download_file(url, destination, backup_url=None):
    def _attempt_download(download_url):
        response = requests.get(download_url, stream=True, timeout=60)
        response.raise_for_status()
        file_size = int(response.headers.get("Content-Length", 0))
        if os.path.exists(destination):
            if file_size and file_size == os.path.getsize(destination):
                print(f"File already exists and is up-to-date: {destination}")
                return True
        block_size = 1024
        with tqdm(
            total=file_size,
            unit="iB",
            unit_scale=True,
            desc=os.path.basename(download_url),
        ) as pb:
            with open(destination, "wb") as f:
                for chunk in response.iter_content(chunk_size=block_size):
                    if chunk:
                        f.write(chunk)
                        pb.update(len(chunk))
        return True

    try:
        if _attempt_download(url):
            return
    except requests.exceptions.RequestException:
        if backup_url:
            print(f"Primary failed. Trying backup: {backup_url}")
            try:
                if _attempt_download(backup_url):
                    return
            except requests.exceptions.RequestException:
                pass
        print(f"Failed to download {url}")
    except Exception as e:
        print(f"Unexpected error: {e}")
