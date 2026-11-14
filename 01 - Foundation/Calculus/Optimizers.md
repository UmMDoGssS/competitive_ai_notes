---
tags: [Method]
---

# 01. Overview
Optimizers update model parameters from gradients. Learning-rate schedules control the update scale during training.

# 02. Theory

## Foundation
See [[Optimization Basics]] for minima and stochastic gradients, and [[Derivatives & Gradients]] for gradient computation.
View parameters $vb(Theta)$ and gradient buffers as flattened arrays. Let $cal(L)_i$ be example $i$'s loss among $n$ training examples.
At update $t >= 1$, use a nonempty batch $cal(B)_t subset.eq {1, dots, n}$:
$$
cal(L)(vb(Theta)) &:= 1/n sum_(i=1)^n cal(L)_i(vb(Theta)) \
vb(g)_t &:= 1/abs(cal(B)_t) sum_(i in cal(B)_t) grad cal(L)_i(vb(Theta)_(t-1))
$$
Here $eta_t > 0$ is the learning rate. Use a mean loss so gradient scale does not grow directly with batch size.

## Formula

### Gradient descent, SGD, and mini-batch SGD
All three use the same update:
$$
vb(Theta)_t <- vb(Theta)_(t-1) - eta_t vb(g)_t
$$

| Method | Examples per update | Main trade-off |
| --- | --- | --- |
| Full-batch gradient descent | All $n$ | Exact empirical gradient, but a full data pass per update |
| Stochastic gradient descent (SGD) | One | Cheap, noisy updates |
| Mini-batch SGD | More than one, fewer than $n$ | Efficient parallel computation with gradient noise |

In practice, “SGD” often includes mini-batches. PyTorch's `SGD` supports all three. The data loader determines the batch size.

### Momentum
Start with a zero buffer. For $0 <= mu < 1$:
$$
vb(u)_t &<- mu vb(u)_(t-1) + vb(g)_t \
vb(Theta)_t &<- vb(Theta)_(t-1) - eta_t vb(u)_t
$$
Momentum retains previous gradient directions. These equations match PyTorch SGD with no decay, `dampening=0`, and `nesterov=False`.
Nesterov adds a look-ahead correction. Enable `nesterov=True` with positive momentum and `dampening=0`.

### Adam
Adam combines moving averages of gradients and squared gradients with coordinate-wise scaling.
Initialize both moment buffers to zero. For coordinate $j$, $0 <= beta_1, beta_2 < 1$, and $epsilon > 0$:
$$
m_(t,j) &<- beta_1 m_(t-1,j) + (1-beta_1) g_(t,j) \
v_(t,j) &<- beta_2 v_(t-1,j) + (1-beta_2) g_(t,j)^2 \
hat(m)_(t,j) &:= m_(t,j)/(1-beta_1^t) \
hat(v)_(t,j) &:= v_(t,j)/(1-beta_2^t) \
theta_(t,j) &<- theta_(t-1,j) - eta_t frac(hat(m)_(t,j), sqrt(hat(v)_(t,j)) + epsilon)
$$
Lowercase $theta_(t,j)$ and $g_(t,j)$ denote parameter and gradient components. Bias correction compensates for zero initialization.
These equations omit weight decay and AMSGrad. The square, square root, and division act per coordinate.

### AdamW
AdamW decouples weight decay from Adam's moment estimates. For $lambda >= 0$, replace Adam's parameter update with:
$$
theta_(t,j) <- (1-eta_t lambda) theta_(t-1,j) - eta_t frac(hat(m)_(t,j), sqrt(hat(v)_(t,j)) + epsilon)
$$
With ordinary Adam's coupled L2 penalty, $lambda theta_(t-1,j)$ enters the gradient and therefore the moments. These are different regularizers.

### Learning-rate scheduling
Keep the rate constant without a scheduler. Common alternatives are:

| Schedule | Behavior | Main settings |
| --- | --- | --- |
| `StepLR` | Multiply the rate by `gamma` every `step_size` calls | Interval and decay factor |
| `CosineAnnealingLR` | Follow a cosine curve toward `eta_min` over the planned horizon | `T_max`, minimum rate |
| Linear warmup → cosine | Increase from a fraction of the base rate, then decay | Warmup length and total horizon |
| `ReduceLROnPlateau` | Reduce the rate after validation stops improving | `mode`, `factor`, `patience` |

Scheduler lengths count calls. The examples below call once per epoch, after optimizer updates.
Plateau scheduling instead requires the validation metric after validation. Use `mode="min"` for loss or `mode="max"` for a higher-is-better metric.

# 03. Practical

## Contracts
- The examples use PyTorch on CPU, floating-point inputs, and a mean-reduced loss.
- Classification logits have shape `[batch, 3]`. Targets are `torch.long` class indices with shape `[batch]`.
- Pass logits directly to `CrossEntropyLoss`. Do not apply softmax first.

## Workflow
Construct the optimizer and scheduler once, outside the training loop. Recreating them discards accumulated state.
For each batch, clear gradients, compute the loss, run backpropagation, and update parameters. Advance the scheduler at its stated cadence.

## Example

### Training and optimizer choices
Run this example as one script. Choose one optimizer, not several sequential assignments.
```py
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.manual_seed(0)
x = torch.randn(128, 8)
y = (x @ torch.randn(8, 3)).argmax(dim=1)
train_data = TensorDataset(x[:96], y[:96])
train_loader = DataLoader(train_data, batch_size=16, shuffle=True)
x_val, y_val = x[96:], y[96:]
model = nn.Linear(8, 3)
criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
# Alternatives: replace the line above with ONE of these.
# optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
# optimizer = torch.optim.SGD(model.parameters(), lr=1e-2, momentum=0.9)
# optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)

epochs = 20
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.5)

for epoch in range(epochs):
    model.train()
    for xb, yb in train_loader:
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        val_loss = criterion(model(x_val), y_val).item()
    scheduler.step()

print(f"val_loss={val_loss:.3f}, lr={optimizer.param_groups[0]['lr']:.3g}")
```
For plain SGD, use `batch_size=1` for single-example updates or `batch_size=len(train_data)` for full-batch gradient descent.
Sanity checks: the loss stays finite, parameters change, and this Adam example ends with learning rate `6.25e-5`.

### Linear warmup followed by cosine decay
Replace the `StepLR` construction before training with this block. Keep the same epoch-end `scheduler.step()`.
```py
warmup_epochs = 2  # Require 0 < warmup_epochs < epochs.
warmup = torch.optim.lr_scheduler.LinearLR(
    optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
)
cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer, T_max=epochs - warmup_epochs, eta_min=1e-5
)
scheduler = torch.optim.lr_scheduler.SequentialLR(
    optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
)
```
This schedule starts at 10% of the optimizer's base rate and reaches `eta_min` after the full horizon.
For cosine decay without warmup, use `torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)` alone.

### Validation-driven reduction
Alternatively, replace the scheduler construction with:
```py
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-5
)
```
After validation, replace `scheduler.step()` inside the epoch loop with:
```py
scheduler.step(val_loss)
```
The first metric establishes a baseline. With `patience=2`, three consecutive checks without sufficient improvement then trigger a reduction, subject to `min_lr`.
Do not combine these alternative schedules.

## Limitations
- If training diverges, first check the learning rate and gradient finiteness. Adam does not remove the need to tune the rate.
- Gradients accumulate across backward calls. Clear them before each ordinary update unless accumulation is intentional.
- Tune batch size and learning rate together. Larger batches reduce update frequency per epoch.
- Momentum stores one extra parameter-sized buffer. Adam and AdamW store two moment buffers.
- These optimizers do not guarantee a global minimum for a general nonconvex loss. Adam is not always better than SGD.
- To resume training, save and restore model, optimizer, and scheduler states.

## Parameters

These are starting points, not universal defaults.

| Parameter | Effect | Starting point |
| --- | --- | --- |
| `lr` ($eta$) | Update scale | SGD: `1e-2`; Adam/AdamW: `1e-3` |
| `momentum` ($mu$) | Gradient persistence in SGD | `0.9` |
| `betas` ($beta_1, beta_2$) | Adam moment smoothing | `(0.9, 0.999)` |
| `eps` ($epsilon$) | Adam denominator stability | `1e-8` |
| `weight_decay` ($lambda$) | Regularization strength | `0` without decay; try `1e-2` with AdamW |

# 04. References
- [[Optimization Basics]]
- [[Derivatives & Gradients]]
- [PyTorch optimization and scheduler guide](https://docs.pytorch.org/docs/stable/optim.html).
- PyTorch API: [SGD](https://docs.pytorch.org/docs/stable/generated/torch.optim.SGD.html), [Adam](https://docs.pytorch.org/docs/stable/generated/torch.optim.Adam.html), and [AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html).
- PyTorch API: [SequentialLR](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.SequentialLR.html) and [ReduceLROnPlateau](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html).
