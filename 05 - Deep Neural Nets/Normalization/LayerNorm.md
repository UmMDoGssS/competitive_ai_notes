---
tags: [Method]
---

# 01. Overview

Layer normalization (LayerNorm) normalizes activations over the specified trailing axes. It can apply a learned scale and shift to each element on those axes. Unlike [[BatchNorm]], it uses current input statistics in both training and evaluation.

# 02. Theory

## Objectives

LayerNorm controls the center and scale of activations without depending on other samples in the batch. In a [[Transformer Block|Transformer]], normalizing over the feature axis gives each token its own mean and variance. This lets the layer normalize a token without mixing it with other tokens or samples.

## Foundation

For the formulas, combine the normalized trailing axes into one axis of length $d$. Combine the remaining leading axes into one axis of length $m$, or use $m = 1$ if there are none. Index leading positions by $0 <= i < m$ and normalized elements by $0 <= j < d$. Each pair $(i, j)$ selects one activation.

| **Object** | **Shape** | **Meaning** |
| --- | --- | --- |
| $vb(X)$, $vb(Y)$ | $(m, d)$ | Input and output tensors after flattening |
| $vb(mu)$, $vb(v)$ | $(m,)$ | Mean and variance per leading position |
| $vb(gamma)$, $vb(beta)$ | $(d,)$ | Scale and shift per normalized element, shared across leading positions |

A small constant $epsilon > 0$ prevents division by zero.

## Formula

### Forward pass

Compute the mean and variance separately at each leading position. Normalize its values, then apply the scale and shift:

$$
vb(mu)_i &:= frac(1, d) sum_(j=0)^(d-1) vb(X)_(i,j) \
vb(v)_i &:= frac(1, d) sum_(j=0)^(d-1) (vb(X)_(i,j) - vb(mu)_i)^2 \
vb(Y)_(i,j) &:= vb(gamma)_j frac(vb(X)_(i,j) - vb(mu)_i, sqrt(vb(v)_i + epsilon)) + vb(beta)_j
$$

PyTorch uses `correction=0` for the variance. It does not store running statistics. The learned scale starts at one and the learned shift at zero. A disabled scale acts as one, and a disabled shift acts as zero.

# 03. Practical

## Contracts

Use a floating-point tensor whose trailing dimensions match `normalized_shape` exactly. An integer selects only the last axis. A tuple selects as many trailing axes as it has sizes. The output preserves the input shape. When enabled, the scale and shift have the shape specified by `normalized_shape`.

## Example

Use `LayerNorm(4)` on a tensor with two samples, three tokens per sample, and four features per token. Disable the affine transform to check normalization directly.

```py
import torch
from torch import nn

x = torch.arange(1., 25.).square().reshape(2, 3, 4)
norm = nn.LayerNorm(4, elementwise_affine=False)
y = norm(x)

mean = x.mean(dim=-1, keepdim=True)
var = x.var(dim=-1, correction=0, keepdim=True)
expected = (x - mean) / (var + norm.eps).sqrt()

assert y.shape == x.shape
torch.testing.assert_close(y, expected)
```

## Limitations

On a channels-first image tensor, `LayerNorm(channels)` targets width rather than channels. PyTorch raises a shape error unless width happens to match the channel count. Move channels to the last axis first if the goal is to normalize only across channels. If the normalized axes contain just one value, the output is only the shift, or zero if the shift is disabled.

## Parameters

### Library defaults

These are the PyTorch 2.15 `nn.LayerNorm` settings.

| **Parameter** | **Effect** | **Library default** |
| --- | --- | --- |
| `normalized_shape` | Sets the required sizes of the trailing axes to normalize. | -- |
| `eps` | Adds a constant to the variance before the square root. | `1e-5` |
| `elementwise_affine` | Enables learned scale and shift per normalized element. | `True` |
| `bias` | Enables the learned shift when `elementwise_affine=True`. `False` keeps the scale but removes the shift. | `True` |

# 04. References

- [Ba, Kiros, and Hinton (2016): Layer Normalization](https://arxiv.org/abs/1607.06450)
- PyTorch 2.15: [`LayerNorm`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.LayerNorm.html)
