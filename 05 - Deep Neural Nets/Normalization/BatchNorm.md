---
tags: [Method]
---

# 01. Overview

Batch normalization (BatchNorm) normalizes activations per channel, then optionally applies a learned scale and shift. It uses either current batch statistics or running statistics, depending on the layer mode and settings.

# 02. Theory

## Objectives

Normalization controls the center and scale of activations that later layers receive. BatchNorm can make deep networks easier to optimize and allow larger learning rates.

BatchNorm is common in convolutional neural networks ([[CNN|CNNs]]) because it fits how convolution shares filters. A convolution uses the same filter at every spatial position of an output channel. BatchNorm estimates one mean and variance per channel across images and spatial positions. Using multiple spatial positions gives each channel more values for its estimates, even with a small batch.

## Foundation

For the formulas, combine the batch axis and any sequence or spatial axes into one axis of length $m$. Let $c$ be the channel count. Index positions on the combined axis by $0 <= i < m$ and channels by $0 <= j < c$. Each pair $(i, j)$ selects one activation.

| **Object** | **Shape** | **Meaning** |
| --- | --- | --- |
| $vb(X)$, $vb(Y)$ | $(m, c)$ | Input and output tensors |
| $vb(mu)_"batch"$, $vb(v)_"batch"$ | $(c,)$ | Batch mean and variance per channel |
| $vb(mu)$, $vb(v)$ | $(c,)$ | Mean and variance used in this pass |
| $vb(gamma)$, $vb(beta)$ | $(c,)$ | Scale and shift per channel |

A small constant $epsilon > 0$ prevents division by zero.

## Formula

### Forward pass

Compute batch statistics separately for each channel when the pass needs them. Normalize with the selected statistics, then apply the scale and shift:

$$
vb(mu)_("batch",j) &:= frac(1, m) sum_(i=0)^(m-1) vb(X)_(i,j) \
vb(v)_("batch",j) &:= frac(1, m) sum_(i=0)^(m-1) (vb(X)_(i,j) - vb(mu)_("batch",j))^2 \
vb(Y)_(i,j) &:= vb(gamma)_j frac(vb(X)_(i,j) - vb(mu)_j, sqrt(vb(v)_j + epsilon)) + vb(beta)_j
$$

PyTorch initializes the learned scale to one and the learned shift to zero. A disabled scale acts as one, and a disabled shift acts as zero.

### Training and evaluation

| **`track_running_stats`** | **Training mode** | **Evaluation mode** |
| --- | --- | --- |
| `True` (default) | Uses batch statistics and updates the running mean and variance. | Uses running statistics without updating them. |
| `False` | Uses batch statistics. | Uses batch statistics. |

In PyTorch, the batch variance for the forward pass uses denominator $m$. The batch variance estimate for the running update uses $m - 1$ instead. With numeric `momentum` $a$, update a channel's stored mean or variance $r$ using its batch observation $s$:

$$
r <- (1 - a) r + a s
$$

# 03. Practical

## Contracts

Use a floating-point tensor with channels on axis 1. The output preserves the input shape. Set `num_features` to the channel count $c$. The other axes are batch size $n$, sequence length $l$, depth $d$, height $H$, and width $W$.

| **PyTorch layer** | **Input shape** |
| --- | --- |
| `nn.BatchNorm1d` | $(n, c)$ or $(n, c, l)$ |
| `nn.BatchNorm2d` | $(n, c, H, W)$ |
| `nn.BatchNorm3d` | $(n, c, d, H, W)$ |

## Example

Place `BatchNorm2d` between the convolution and ReLU. Disable the convolution bias because batch centering cancels it during training. For inference, call `eval()` to select running statistics and use `torch.inference_mode()` to disable gradient tracking.

```py
import torch
from torch import nn

bn = nn.BatchNorm2d(8)
model = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1, bias=False), bn, nn.ReLU())
x = torch.randn(4, 3, 16, 16)

model.train()
with torch.no_grad():
    model(x)  # Updates running statistics even without gradients.
stats = (bn.running_mean.clone(), bn.running_var.clone())

model.eval()
with torch.inference_mode():
    y = model(x)
assert y.shape == (4, 8, 16, 16)
torch.testing.assert_close((bn.running_mean, bn.running_var), stats, rtol=0, atol=0)
```

## Limitations

Batch statistics can be noisy when there are few values per channel. PyTorch rejects inputs with exactly one value per channel when it uses batch statistics. A batch of size one can still work if each channel has multiple spatial or sequence positions.

## Parameters

### Library defaults

| **Parameter** | **Effect** | **Library default** |
| --- | --- | --- |
| `num_features` | Sets the required channel count. | -- |
| `eps` | Adds a constant to the variance before the square root. | `1e-5` |
| `momentum` | Weights each new observation in the running update. `None` takes a cumulative average over batches. | `0.1` |
| `affine` | Enables learned scale and shift. | `True` |
| `track_running_stats` | Stores running statistics for evaluation. | `True` |
| `bias` | Enables the learned shift when `affine=True`. `False` keeps the scale but removes the shift. | `True` |

# 04. References

- [Ioffe and Szegedy (2015): Batch Normalization](https://proceedings.mlr.press/v37/ioffe15.html)
- PyTorch 2.15: [`BatchNorm1d`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.BatchNorm1d.html), [`BatchNorm2d`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.BatchNorm2d.html), [`BatchNorm3d`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.BatchNorm3d.html)
- [[CNN]] — how to use BatchNorm in a convolution block.
