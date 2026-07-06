# GPT-2 From Scratch

This repository is my study project built while reading *Build a Large Language Model (From Scratch)* by Sebastian Raschka. It was implemented independently while following the book's GPT-2 ideas, with the goal of understanding how a GPT-style model is put together, how pretrained GPT-2 weights can be loaded, and how the model can be pre-trained and fine-tuned end to end.

The code is intentionally small and practical: model components live in `gpt2/`, training scripts live at the repository root, and the checkpoints / figures / data folders are used for local experiments.

## What this project covers

- GPT-style transformer blocks implemented from scratch in PyTorch.
- Loading pretrained GPT-2 weights into a local PyTorch model.
- A small pretraining pipeline on text data.
- An instruction fine-tuning pipeline on Alpaca-style data.
- A one-time TensorFlow-to-NumPy conversion step so the pretrained GPT-2 weights can be reused without running TensorFlow during training.

## Project layout

- `gpt2/` - model building blocks such as attention, MLP, layer norm, and the GPT model wrapper.
- `train.py` - shared training loop.
- `execute_train.py` - pretraining entry point.
- `fine_tune_gpt.py` - instruction fine-tuning entry point.
- `download_convert_weights.py` - downloads GPT-2 checkpoint files and converts them to `.npz` for PyTorch loading.
- `download_gpt2_weights.py` - helper for downloading GPT-2 files and loading the converted NumPy weights.
- `data_loader.py` - dataset and batching helpers.
- `data_splitter.py` - text splitting helper for pretraining data.
- `loss_function.py` - loss helpers.
- `utils.py` - utility functions for plotting, token/text conversion, and weight loading.

## Requirements

Python 3.10+ is recommended.

Install dependencies:

```bash
pip install -r requirements.txt
```

TensorFlow is only needed for the one-time weight conversion script. PyTorch is used for model training and fine-tuning.

## Setup

1. Create and activate a virtual environment.
2. Install the requirements.
3. Make sure the `data/`, `checkpoints/`, and `figures/` folders exist or let the scripts create them.

Example:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Pretraining

Run the pretraining script:

```bash
python execute_train.py
```

This loads the Wiki-style training text, builds a GPT-2 style model from scratch, and trains it with the shared loop in `train.py`.

## Fine-tuning

Fine-tuning uses pretrained GPT-2 weights plus instruction data.

### 1. Download and convert the GPT-2 weights

Run the conversion helper first:

```bash
python download_convert_weights.py
```

This script downloads the raw GPT-2 checkpoint files into `checkpoints/gpt2/<model_size>/` and converts them into `model.ckpt.npz` for later loading.

### 2. Run instruction fine-tuning

After the converted weights exist, run:

```bash
python fine_tune_gpt.py
```

This script downloads the instruction dataset, loads the converted GPT-2 weights, fine-tunes the model, saves a checkpoint, and writes a loss plot to `figures/`.

## Outputs

- Model checkpoints are saved in `checkpoints/`.
- Loss plots are saved in `figures/`.
- Downloaded data is stored in `data/`.

## Notes

- `download_convert_weights.py` is a one-time preprocessing step. It exists so TensorFlow is only needed for conversion, not during training.
- The repository was built as a learning project inspired by *LLMs from Scratch*; the implementation was written independently while studying the book.
- The scripts are designed for local experimentation rather than large-scale training.

## License

This project is licensed under the [MIT License](LICENSE).

## References

- Sebastian Raschka: [sebastianraschka.com](https://sebastianraschka.com/)
- Book: [Build a Large Language Model (From Scratch)](https://www.manning.com/books/build-a-large-language-model-from-scratch)
- Official code repository: [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)