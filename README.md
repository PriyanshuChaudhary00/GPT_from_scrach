# GPT from Scratch

A clean, modular PyTorch implementation of a word-level Generative Pre-trained Transformer (GPT) model built entirely from scratch. This project is inspired by Andrej Karpathy's *nanoGPT* and focuses on clean, readable code to understand the internal mechanics of Decoder-only Transformers.

## Features

- **Custom Multi-Head Self-Attention**: Implements causal (masked) self-attention.
- **Word-Level Tokenizer**: Custom whitespace-based tokenization pipeline.
- **Residual Connections & Layer Normalization**: Pre-LN architecture matching modern GPT models.
- **Hardware-Accelerated Training**: Automatically detects and utilizes Apple Silicon GPU (`mps`) or standard CPU.
- **Checkpointing**: Saves training weights to resume training or run inference.
- **Training Analysis**: Automated logging and loss-curve plotting.

---

## Architecture Breakdown

The model structure follows the standard Transformer Decoder design:
1. **Token & Position Embeddings**: Transforms word tokens and their sequence positions into continuous embeddings.
2. **Transformer Blocks**: A stack of $N$ layers, each containing:
   - **Pre-Layer Normalization**: Applied before self-attention and feed-forward networks for training stability.
   - **Multi-Head Causal Attention**: Allows tokens to attend to past context without looking into the future.
   - **Feed-Forward Network (FFN)**: Projects embeddings into a higher dimension (4x expansion) with GELU activation, then back.
   - **Residual Connections**: Added around both the attention and FFN layers.
3. **Linear Output Layer**: Projects the final hidden states back to vocabulary logits for token prediction.

---

## File Structure

```bash
.
├── GPT_model.py     # GPT architecture definitions (Head, MultiHeadAttention, FFN, Blocks, GPT)
├── dataSet.py       # Dataset splitting and batch extraction helper functions
├── tokenizer.py     # Simple custom word-level tokenizer (cleaner, encoder, decoder)
├── train.py         # Training loop, checkpoints saver, and loss plotter
├── predict.py       # Autoregressive text generation utility
├── prediction.py    # CLI script to load a checkpoint and run text generation
├── input.txt        # Input dataset text file
├── checkpoints/     # Saved model weights (.pth files)
└── results/         # Saved training loss plots (.png files)
```

---

## Getting Started

### 1. Prerequisites
Make sure you have Python 3 and PyTorch installed:
```bash
pip install torch matplotlib
```

### 2. Prepare the Data
Ensure your training text is saved in `input.txt` in the root directory.

### 3. Train the Model
Run the training script. It will train the model, save checkpoints inside `checkpoints/`, and output the final loss curve to `results/`.
```bash
python train.py
```

### 4. Generate Text / Inference
To run text generation using a trained checkpoint, specify your prompt in `prediction.py` and run:
```bash
python prediction.py
```

---

## Model Hyperparameters

The default configurations used in `train.py`:

| Parameter | Value | Description |
| :--- | :--- | :--- |
| `block_size` | 8 | Context length (number of words) |
| `batch_size` | 16 | Number of independent sequences processed in parallel |
| `n_emb` | 64 | Dimension of token & positional embeddings |
| `num_heads` | 4 | Number of attention heads |
| `num_layers` | 6 | Number of Transformer blocks |
| `epochs` | 20000 | Total training steps |
| `lr` | 1e-3 | AdamW learning rate |
