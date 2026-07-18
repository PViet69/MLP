# MLP from Scratch Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build minimal 2-layer MLP for MNIST using only NumPy

**Architecture:** Single hidden layer (128 neurons) with ReLU activation, softmax output, cross-entropy loss. Train via mini-batch SGD.

**Tech Stack:** Python 3.12+, NumPy, Jupyter Notebook

## Global Constraints

- Only NumPy allowed — no scikit-learn, no PyTorch, no TensorFlow, no JAX
- Every activation, loss, gradient, and update computed explicitly (no autograd)
- Code must be readable and commented for school project

---

## File Structure

Two files:

```
mlp/
├── main.py                  # MLP code — helpers + MLP class only
└── notebook.ipynb           # imports main.py, loads data, trains, visualizes
```

`main.py` = pure library. Notebook = the driver that uses it.

Layout inside `main.py`:

```
1. Imports (numpy)
2. Helper:  one_hot(y, num_classes)
3. Helper:  relu(Z)
4. Helper:  softmax(Z)
5. Helper:  cross_entropy(Y_pred, Y_true)
6. Class:   MLP.__init__
7. Class:   MLP.forward
8. Class:   MLP.backward
9. Class:   MLP.predict
10. Class:   MLP.train
```

No script block at bottom — that goes in notebook.

---

### Task 1: Helper functions — `relu`, `softmax`, `one_hot`, `cross_entropy`

**File:** Modify `main.py`

- [ ] **Write `relu(Z)`**
  ```python
  def relu(Z):
      return np.maximum(0, Z)
  ```

- [ ] **Write `softmax(Z)`**
  ```python
  def softmax(Z):
      Z -= np.max(Z, axis=1, keepdims=True)
      return np.exp(Z) / np.sum(np.exp(Z), axis=1, keepdims=True)
  ```

- [ ] **Write `one_hot(y, num_classes=10)`**
  ```python
  def one_hot(y, num_classes=10):
      n = len(y)
      one_hot = np.zeros((n, num_classes))
      one_hot[np.arange(n), y] = 1
      return one_hot
  ```

- [ ] **Write `cross_entropy(Y_pred, Y_true)`**
  ```python
  def cross_entropy(Y_pred, Y_true):
      clipped = np.clip(Y_pred, 1e-12, 1.0)
      return -np.sum(Y_true * np.log(clipped)) / Y_pred.shape[0]
  ```

---

### Task 2: `MLP` class

**File:** Modify `main.py`

- [ ] **Write class + `__init__`**
  ```python
  class MLP:
      def __init__(self, input_size, hidden_size, output_size, lr=0.01):
          self.lr = lr
          self.W1 = np.random.randn(hidden_size, input_size) * 0.01
          self.b1 = np.zeros(hidden_size)
          self.W2 = np.random.randn(output_size, hidden_size) * 0.01
          self.b2 = np.zeros(output_size)
  ```

- [ ] **Write `forward`**
  ```python
      def forward(self, X):
          self.X = X
          self.Z1 = X @ self.W1.T + self.b1
          self.H1 = relu(self.Z1)
          self.Z2 = self.H1 @ self.W2.T + self.b2
          return softmax(self.Z2)
  ```

- [ ] **Write `backward`**
  ```python
      def backward(self, Y_pred, Y_true):
          batch_size = Y_pred.shape[0]
          dZ2 = Y_pred - Y_true
          dW2 = dZ2.T @ self.H1 / batch_size
          db2 = np.mean(dZ2, axis=0)
          dH1 = dZ2 @ self.W2
          dZ1 = dH1 * (self.Z1 > 0)
          dW1 = dZ1.T @ self.X / batch_size
          db1 = np.mean(dZ1, axis=0)
          self.W2 -= self.lr * dW2
          self.b2 -= self.lr * db2
          self.W1 -= self.lr * dW1
          self.b1 -= self.lr * db1
  ```

- [ ] **Write `predict`**
  ```python
      def predict(self, X):
          Y_pred = self.forward(X)
          return np.argmax(Y_pred, axis=1)
  ```

- [ ] **Write `train`**
  ```python
      def train(self, X, Y, epochs, batch_size=32, verbose=True):
          n = X.shape[0]
          history = {"loss": [], "acc": []}
          for epoch in range(epochs):
              idx = np.random.permutation(n)
              X_shuffled, Y_shuffled = X[idx], Y[idx]
              epoch_loss = 0
              for i in range(0, n, batch_size):
                  X_batch = X_shuffled[i:i+batch_size]
                  Y_batch = Y_shuffled[i:i+batch_size]
                  y_pred = self.forward(X_batch)
                  loss = cross_entropy(y_pred, Y_batch)
                  self.backward(y_pred, Y_batch)
                  epoch_loss += loss * len(X_batch)
              epoch_loss /= n
              y_pred_all = self.predict(X)
              acc = np.mean(y_pred_all == np.argmax(Y, axis=1))
              history["loss"].append(epoch_loss)
              history["acc"].append(acc)
              if verbose:
                  print(f"Epoch {epoch+1}/{epochs} — loss: {epoch_loss:.4f}, acc: {acc:.4f}")
          return history
  ```
  Returns `history` dict so notebook can plot it.

---

### Task 3: Notebook — load data, train, visualize

**File:** Create `notebook.ipynb`

Build cells for:

- [ ] **Cell 1: Import**
  ```python
  import numpy as np
  from main import MLP, one_hot
  import matplotlib.pyplot as plt
  ```

- [ ] **Cell 2: Load MNIST**
  ```python
  from keras.datasets import mnist
  (X_train, y_train), (X_test, y_test) = mnist.load_data()
  ```

- [ ] **Cell 3: Preprocess**
  ```python
  X_train = X_train.reshape(-1, 784) / 255.0
  X_test = X_test.reshape(-1, 784) / 255.0
  Y_train = one_hot(y_train)
  Y_test = one_hot(y_test)
  print(f"Train: {X_train.shape}, Test: {X_test.shape}")
  ```

- [ ] **Cell 4: Train model**
  ```python
  model = MLP(input_size=784, hidden_size=128, output_size=10, lr=0.01)
  history = model.train(X_train, Y_train, epochs=10, batch_size=32)
  ```

- [ ] **Cell 5: Plot loss + accuracy curves**
  ```python
  fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
  ax1.plot(history["loss"])
  ax1.set_title("Training Loss")
  ax1.set_xlabel("Epoch")
  ax1.set_ylabel("Loss")
  ax2.plot(history["acc"])
  ax2.set_title("Training Accuracy")
  ax2.set_xlabel("Epoch")
  ax2.set_ylabel("Accuracy")
  plt.tight_layout()
  plt.show()
  ```

- [ ] **Cell 6: Test evaluation**
  ```python
  y_pred = model.predict(X_test)
  test_acc = np.mean(y_pred == y_test)
  print(f"Test accuracy: {test_acc:.4f}")
  ```

- [ ] **Cell 7 (bonus): Show some predictions**
  ```python
  fig, axes = plt.subplots(2, 5, figsize=(10, 4))
  for i, ax in enumerate(axes.flat):
      ax.imshow(X_test[i].reshape(28, 28), cmap="gray")
      ax.set_title(f"Pred: {y_pred[i]}, True: {y_test[i]}")
      ax.axis("off")
  plt.tight_layout()
  plt.show()
  ```

---

### Task 4: Run it

- [ ] **Install deps** — `pip install numpy matplotlib keras`
- [ ] **Run notebook** — open in VS Code or Jupyter, run all cells
- [ ] **Expected** — loss drops each epoch, accuracy climbs to ~92-95%, test accuracy similar, prediction grid at bottom

---

## Self-Review Checklist

- **Spec coverage:** All components in one file. ReLU, softmax, cross-entropy, forward, backward, SGD, data loading, train loop, eval, plots.
- **Separation:** `main.py` = pure library (no side effects). Notebook = driver + visualization.
- **History returned:** `train()` returns dict for plotting — notebook has access without re-running.
- **Shape consistency:** `W1 (128,784)`, `W2 (10,128)` — forward uses `.T`, backward matches.
