---
tags: [Technique]
---

# 01. Overview

Use PyTorch optimizers and learning-rate schedulers in a neural-network training loop.
See [[01 - Foundation/Calculus/Optimizers|Optimizers — theory]] for update equations and scheduler formulas.

# 02. Applicability

## Use Cases

Train with full-batch gradient descent, stochastic gradient descent (SGD), mini-batch SGD, momentum, Adam, or AdamW.
Schedule the learning rate by training progress or a validation metric.

## Prerequisites

- Use a differentiable loss and trainable model parameters.
- Use a mean loss so gradient scale does not grow directly with batch size.
- Provide validation measurements for metric-driven scheduling.

## Tradeoffs

- Full-batch gradient descent computes the exact empirical gradient, but requires a full data pass per update.
- Single-example SGD has cheap, noisy updates.
- Mini-batches enable efficient parallel computation with gradient noise.

# 03. Integration

## Procedure

1. Construct the optimizer once, outside the training loop. Construct a scheduler if needed.
2. For each training batch, clear gradients, compute the loss, run backpropagation, and update the parameters.
3. Advance the scheduler at its intended cadence, after optimizer updates. Pass the validation metric to a plateau scheduler after validation.

## Settings

### Optimizers

PyTorch's `SGD` supports full batches, single examples, and mini-batches. The data loader determines the batch size.
Use `batch_size=1` for single-example SGD, or `batch_size=len(train_ds)` for full-batch gradient descent in the example below.
Momentum with `dampening=0`, `nesterov=False`, and no weight decay matches the theory note's momentum equations.
Enable `nesterov=True` with positive momentum and `dampening=0` for Nesterov momentum.

These values are starting points, not universal defaults:

| **Parameter** | **Effect** | **Starting point** |
| --- | --- | --- |
| `lr` | Controls update scale. Reduce it if training diverges. | SGD: `1e-2`; Adam/AdamW: `1e-3` |
| `momentum` | Retains gradient directions in SGD. | `0.9` |
| `betas` | Controls Adam moment smoothing. | `(0.9, 0.999)` |
| `weight_decay` | Adam uses coupled L2 by default. AdamW decouples weight decay from moment estimates. | `1e-2` with AdamW |

### Learning-rate scheduling

The examples advance the scheduler once per epoch. Schedule lengths count calls, not necessarily epochs.
Choose one scheduling alternative. Use `mode="min"` for validation loss or `mode="max"` for a metric where higher is better.

| **Schedule** | **Behavior** | **Main settings** |
| --- | --- | --- |
| `StepLR` | Multiplies the rate at fixed intervals. | `step_size`, `gamma` |
| `CosineAnnealingLR` | Follows a cosine curve over the planned horizon, without restarts. | `T_max`, `eta_min` |
| `LinearLR` + `CosineAnnealingLR` | Increases from a fraction of the base rate, then decays. | Warmup length, total horizon |
| `ReduceLROnPlateau` | Reduces the rate after validation stops improving. | `mode`, `factor`, `patience` |

## Example

This CPU example uses 8 features, 3 classes, 96 training examples, and 32 validation examples.
`CrossEntropyLoss` receives logits and integer class labels. Choose one optimizer and one scheduler before training.

```py
import torch
from torch import nn
from torch import optim
from torch.utils.data import DataLoader, TensorDataset


EPOCHS = 20

torch.manual_seed(0)

x = torch.randn(128, 8)
y = (x @ torch.randn(8, 3)).argmax(dim=1)

train_ds = TensorDataset(x[:96], y[:96])
train_dl = DataLoader(train_ds, batch_size=16, shuffle=True)
x_val, y_val = x[96:], y[96:]

model = nn.Linear(8, 3)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)
# optimizer = optim.SGD(model.parameters(), lr=1e-2)
# optimizer = optim.SGD(model.parameters(), lr=1e-2, momentum=0.9)
# optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)
# scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)

for epoch in range(1, EPOCHS + 1):
    model.train()
    for x, y in train_dl:
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.inference_mode():
        val_loss = criterion(model(x_val), y_val).item()

    scheduler.step()
```

### Linear warmup followed by cosine decay

Replace the scheduler construction above with this block before entering the same training loop:

```py
warmup_epochs = 2  # Require 0 < warmup_epochs < EPOCHS.
warmup = optim.lr_scheduler.LinearLR(
    optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
)
cosine = optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=EPOCHS - warmup_epochs, eta_min=1e-5
)
scheduler = optim.lr_scheduler.SequentialLR(
    optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
)
```

### Reduce on plateau

After the same data, model, and optimizer setup, replace the scheduler construction and training loop with:

```py
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.1, patience=5
)

for epoch in range(1, EPOCHS + 1):
    model.train()
    for x, y in train_dl:
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.inference_mode():
        val_loss = criterion(model(x_val), y_val).item()

    scheduler.step(val_loss)  # Pass the monitored validation metric.
```

# 05. References

- [[01 - Foundation/Calculus/Optimizers|Optimizers — theory]]
- [PyTorch optimization and scheduler guide](https://docs.pytorch.org/docs/stable/optim.html).
- PyTorch API: [SGD](https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html), [Adam](https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html), and [AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html).
- PyTorch API: [SequentialLR](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.SequentialLR.html) and [ReduceLROnPlateau](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html).
