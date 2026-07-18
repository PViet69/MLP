# MLP from Scratch

A **2-layer Multi-Layer Perceptron** for MNIST digit classification built entirely with NumPy. No PyTorch, TensorFlow, or autograd — every forward and backward pass step is written explicitly.

## Architecture

```
Input (784) → Linear(128) → ReLU → Linear(10) → Softmax → Output (10)
```

| Component | Shape | Params |
|-----------|-------|--------|
| W1 | (128, 784) | 100,352 |
| b1 | (128,) | 128 |
| W2 | (10, 128) | 1,280 |
| b2 | (10,) | 10 |
| **Total** | | **~101,770** |

## Files

- **`main.py`** — MLP library: activations, loss, one-hot encoding, forward/backward/train/predict
- **`notebook.ipynb`** — loads MNIST, trains model, plots loss/accuracy, evaluates on test set

## Requirements

```
pip install numpy matplotlib keras
```

## Expected Performance

- **Test accuracy:** ~92–95% after 10 epochs
- **Training time:** ~1–2 minutes on CPU

## How It Works

The forward pass feeds input through two linear layers with ReLU and softmax activations. The backward pass computes gradients via the chain rule and updates weights using mini-batch SGD. See `main.py` for the full implementation — every line is commented.
