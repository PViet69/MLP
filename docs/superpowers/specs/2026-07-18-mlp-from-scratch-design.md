# MLP from Scratch — Design Doc

## Overview

Build a minimal multi-layer perceptron (MLP) for MNIST digit classification using only NumPy. No ML frameworks. Goal: understand forward/backward pass mechanics by writing every line.

## MLP Components

| Component | What it does |
|-----------|-------------|
| **Weight matrices** `W1, W2` | Store learned connections between layers. Shape `(n_out, n_in)` |
| **Bias vectors** `b1, b2` | Shift each neuron's activation. Shape `(n_out,)` |
| **Activation functions** | ReLU (hidden) introduces non-linearity. Softmax (output) converts logits to probabilities |
| **Loss function** | Cross-entropy measures distance between predicted and true distributions |
| **Forward pass** | Feeds input through layers: `X → Z1 → H1 → Z2 → Y_pred` |
| **Backward pass** | Computes gradients via chain rule: `dZ2 → dW2/db2 → dH1 → dZ1 → dW1/db1` |
| **Optimizer (SGD)** | Updates weights: `W -= lr * dW` |
| **Training loop** | Iterates epochs, shuffles data, feeds mini-batches, tracks loss/accuracy |

## Architecture

```
Input (784) → Linear(128) → ReLU → Linear(10) → Softmax → Output (10)
```

Single hidden layer with 128 neurons. Output layer produces score for each digit 0-9.

### Visual (simplified — 4 inputs, 3 hidden, 2 outputs)

```
 Input        Hidden         Output
 Layer        Layer          Layer
  (4)         (128→3)        (10→2)
                               
  x₁ ──w₁₁─── h₁ ──w₁₁─── o₁
      \       | \       /    
       \      |  \     /     
  x₂ ───w₂₂─── h₂ ──w₂₂─── o₂
       /      |  /     
      /       | /       
  x₃ ──w₃₃─── h₃ 
      /                    
     /                      
  x₄ ─────────              
                               
   ↑ each x   ↑ ReLU      ↑ softmax
     connected   squashes     → probabilities
     to all h    negatives
```

Each input connects to *every* hidden neuron (fully connected). Each hidden connects to every output. Weights `w_ij` live on edges. Biases (not drawn) shift each neuron before activation.

### Weight Shapes

| Variable | Shape | Params |
|----------|-------|--------|
| W1 | (128, 784) | 100,352 |
| b1 | (128,) | 128 |
| W2 | (10, 128) | 1,280 |
| b2 | (10,) | 10 |

**Total: ~101,770 trainable parameters**

### Initialization

- **Weights:** `W = np.random.randn(n_out, n_in) * 0.01` — small gaussians prevent saturated activations
- **Biases:** `np.zeros((n_out,))` — start at zero

## Forward Pass

```
Z1 = X @ W1.T + b1      → (batch, 128)
H1 = np.maximum(0, Z1)  → (batch, 128)    ReLU
Z2 = H1 @ W2.T + b2      → (batch, 10)
Y_pred = softmax(Z2)     → (batch, 10)    exponentiates + normalizes
```

### Activation Formulas

**ReLU:** `f(z) = max(0, z)`

**Softmax:** `f(z_i) = exp(z_i) / sum_j exp(z_j)`

Numerical stability trick: subtract max logit before exponentiating:
```python
def softmax(z):
    z -= np.max(z, axis=1, keepdims=True)
    return np.exp(z) / np.sum(np.exp(z), axis=1, keepdims=True)
```

### Loss — Cross-Entropy

```
loss = -sum(y_true * log(y_pred)) / batch_size
```

## Backward Pass

### Output Layer

Gradient of CE+softmax combined simplifies:

```
dZ2 = Y_pred - Y_true        → (batch, 10)
dW2 = dZ2.T @ H1 / batch      → (10, 128)
db2 = np.mean(dZ2, axis=0)   → (10,)
```

### Hidden Layer

```
dH1 = dZ2 @ W2                → (batch, 128)
dZ1 = dH1 * (Z1 > 0)         → (batch, 128)    ReLU derivative
dW1 = dZ1.T @ X / batch        → (128, 784)
db1 = np.mean(dZ1, axis=0)   → (128,)
```

### SGD Update

```python
W1 -= lr * dW1
b1 -= lr * db1
W2 -= lr * dW2
b2 -= lr * db2
```

## Data

- **Dataset:** MNIST (28×28 grayscale digits, 60k train / 10k test)
- **Source:** `keras.datasets.mnist.load_data()` or download `mnist.npz` from `https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz` and load with `np.load()` — keeps it NumPy-only
- **Preprocessing:**
  - Normalize pixels to `[0, 1]`: `X / 255.0`
  - Flatten to 784-dim vector: `X.reshape(-1, 784)`
  - One-hot encode labels: `3 → [0,0,0,1,0,0,0,0,0,0]`
  - Split 10% of training data as validation set

## Training Loop

```python
for epoch in range(10):
    shuffle training data
    for batch in mini-batches of size 32:
        forward → loss → backward → update
    
    evaluate on validation set
    print epoch, loss, accuracy
```

### Hyperparameters

| Param | Value | Reason |
|-------|-------|--------|
| Hidden units | 128 | Good balance for minimal net |
| Batch size | 32 | Standard mini-batch size |
| Learning rate | 0.01 | Safe starting point |
| Epochs | 10 | Enough to converge on small net |

## Expected Performance

- **Training accuracy:** ~95-96%
- **Test accuracy:** ~92-95%
- **Loss:** Cross-entropy < 0.3 after 10 epochs

## Evaluation

```
y_pred_classes = np.argmax(Y_pred, axis=1)
accuracy = np.mean(y_pred_classes == y_true)
```

## File Structure

```
mlp/
├── main.py              # Entry point: load data, train, evaluate
├── mlp.py               # MLP class with forward/backward/train
├── activations.py       # ReLU, softmax, derivatives
├── losses.py            # Cross-entropy loss
└── utils.py             # Data loading, preprocessing, one-hot encoding
```

## Implementation Order

1. `activations.py` — ReLU, softmax, helper
2. `losses.py` — cross-entropy
3. `mlp.py` — MLP class (init, forward, backward, train, predict)
4. `utils.py` — load_mnist, preprocess, one-hot
5. `main.py` — wire everything, run training loop

## Appendix: Gradient Derivation (Output Layer)

Why `dZ2 = Y_pred - Y_true`:

```
L = -sum(Y_true * log(softmax(Z2)))
∂L/∂Z2_i = Y_pred_i - Y_true_i
```

Cross-entropy derivative cancels softmax Jacobian — one of the neat simplifications in ML.
