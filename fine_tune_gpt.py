import re
import time
import torch
import tiktoken
from pathlib import Path

from functools import partial
from torch.utils.data import DataLoader
from data_loader import custom_collate_fn, InstructionDataset
from gpt2.gpt_model import GPTModel
from loss_function import calc_loss_loader
from train import train_model_simple
from utils import (
    load_weights_into_gpt,
    plot_losses,
)

from get_gpt2_weights import load_numpy_weights
from utils import download_and_load_dataset_file, format_input

SEED = 123
DATA_FILE = Path("data/instruction-data.json")
DATA_URL = (
    "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch"
    "/main/ch07/01_main-chapter-code/instruction-data.json"
)
MODEL_DIR = Path("checkpoints/gpt2")
CHECKPOINTS_DIR = Path("checkpoints")
FIGURES_DIR = Path("figures")
MAX_LENGTH = 1024
DEFAULT_MODEL_NAME = "gpt2-medium (355M)"
MODEL_CONFIGS = {
    "gpt2-small (124M)": {"emb_dim": 768, "n_layers": 12, "n_heads": 12},
    "gpt2-medium (355M)": {"emb_dim": 1024, "n_layers": 24, "n_heads": 16},
    "gpt2-large (774M)": {"emb_dim": 1280, "n_layers": 36, "n_heads": 20},
    "gpt2-xl (1558M)": {"emb_dim": 1600, "n_layers": 48, "n_heads": 25},
}


def main(args):
    tokenizer = tiktoken.get_encoding("gpt2")
    device = torch.device("cpu")

    DATA_FILE.parent.mkdir(exist_ok=True)
    data = download_and_load_dataset_file(DATA_FILE, DATA_URL)
    print("\nData downloaded:")
    print("\nNumber of entries:", len(data))

    train_portion = int(len(data) * 0.85)
    test_portion = int(len(data) * 0.1)
    val_portion = len(data) - train_portion - test_portion

    train_data = data[:train_portion]
    test_data = data[train_portion : train_portion + test_portion]
    val_data = data[train_portion + test_portion :]

    print("\nTrain: 85%, Test: 10%, Val: 5%")
    print("\nTraining set length:", len(train_data))
    print("\nValidation set length:", len(val_data))
    print("\nTest set length:", len(test_data))

    customized_collate_fn = partial(
        custom_collate_fn, device=device, allowed_max_length=MAX_LENGTH
    )

    num_workers = args.num_workers
    batch_size = args.batch_size

    torch.manual_seed(SEED)

    train_dataset = InstructionDataset(train_data, tokenizer)
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        collate_fn=customized_collate_fn,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
    )

    val_dataset = InstructionDataset(val_data, tokenizer)
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        collate_fn=customized_collate_fn,
        shuffle=False,
        drop_last=False,
        num_workers=num_workers,
    )

    base_config = {
        "vocab_size": 50257,
        "context_length": 1024,
        "drop_rate": 0.0,
        "qkv_bias": True,
    }

    chosen_model_name = DEFAULT_MODEL_NAME
    base_config.update(MODEL_CONFIGS[chosen_model_name])

    model_size = chosen_model_name.split(" ")[-1].lstrip("(").rstrip(")")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    settings, params = load_numpy_weights(model_size=model_size, models_dir=MODEL_DIR)

    model = GPTModel(base_config)
    load_weights_into_gpt(model, params)
    model.eval()

    model.to(device)
    torch.manual_seed(SEED)

    with torch.no_grad():
        train_loss = calc_loss_loader(train_loader, model, device, num_batches=5)

        val_loss = calc_loss_loader(val_loader, model, device, num_batches=5)
    print("\nPre-finetuning (Pretraining) performance")
    print("\n-Training loss:", train_loss)
    print("\n-Validation loss:", val_loss)

    start_time = time.time()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=0.1
    )

    num_epochs = args.num_epochs

    train_losses, val_losses, token_seen = train_model_simple(
        model,
        train_loader,
        val_loader,
        optimizer,
        device,
        num_epochs=num_epochs,
        eval_freq=5,
        eval_iter=5,
        start_context=format_input(val_data[0]),
        tokenizer=tokenizer,
    )
    end_time = time.time()
    execution_time_minutes = (end_time - start_time) / 60
    print(f"Training completed in {execution_time_minutes:.2f} minutes.")

    CHECKPOINTS_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)

    epochs_tensor = torch.linspace(0, num_epochs, len(train_losses))
    plot_losses(
        epochs_tensor,
        token_seen,
        train_losses,
        val_losses,
        save_path=FIGURES_DIR / "loss.png",
    )

    # save model
    file_name = f"{re.sub(r'[()]', '', chosen_model_name)}-sft.pth"

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        CHECKPOINTS_DIR / file_name,
    )
    print(f"Model saved as {file_name}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Fine-tune GPT-2 model on instruction data"
    )
    parser.add_argument(
        "--batch_size", type=int, default=8, help="Batch size for training"
    )
    parser.add_argument(
        "--num_epochs", type=int, default=2, help="Number of epochs for training"
    )
    parser.add_argument(
        "--learning_rate", type=float, default=5e-5, help="Learning rate for optimizer"
    )
    parser.add_argument(
        "--num_workers", type=int, default=0, help="Number of workers for data loading"
    )
    args = parser.parse_args()

    main(args)
