---
tags: [Method]
---

# 01. Overview

Group normalization (GroupNorm) divides the channels into equal groups and normalizes each group separately for each sample. It can then apply a learned scale and shift per channel. Unlike [[BatchNorm]], it uses current input statistics in both training and evaluation.

# 02. Theory

## Objectives

GroupNorm controls the center and scale of activations without pooling statistics across samples. It is useful in [[CNN|CNNs]] when memory limits the batch size. Each estimate uses channels and spatial positions from one sample, so it does not depend on how many other samples fit in the batch.

## Foundation

Let $n$ be the batch size, $c$ the channel count, and $g$ the group count. Each group contains $q := c / g$ consecutive channels. For the formulas, combine the spatial axes into one axis of length $s$, or use $s = 1$ if there are none.

Index samples by $0 <= i < n$, groups by $0 <= j < g$, channels by $0 <= k < c$, and spatial positions by $0 <= p < s$. Each triple $(i, k, p)$ selects one activation. Channel $k$ belongs to group $f(k) := floor(k / q)$.

| **Object** | **Shape** | **Meaning** |
| --- | --- | --- |
| $vb(X)$, $vb(Y)$ | $(n, c, s)$ | Input and output tensors after flattening the spatial axes |
| $vb(M)$, $vb(V)$ | $(n, g)$ | Mean and variance per sample and group |
| $vb(gamma)$, $vb(beta)$ | $(c,)$ | Scale and shift per channel, shared across samples and positions |

A small constant $epsilon > 0$ prevents division by zero.

## Formula

### Forward pass

Compute the mean and variance over the $q s$ values in each group of each sample. Normalize with that group's statistics, then apply the channel's scale and shift:

$$
vb(M)_(i,j) &:= frac(1, q s) sum_(k=j q)^((j+1) q-1) sum_(p=0)^(s-1) vb(X)_(i,k,p) \
vb(V)_(i,j) &:= frac(1, q s) sum_(k=j q)^((j+1) q-1) sum_(p=0)^(s-1) (vb(X)_(i,k,p) - vb(M)_(i,j))^2 \
vb(Y)_(i,k,p) &:= vb(gamma)_k frac(vb(X)_(i,k,p) - vb(M)_(i,f(k)), sqrt(vb(V)_(i,f(k)) + epsilon)) + vb(beta)_k
$$

PyTorch uses `correction=0` for the variance. It does not store running statistics. The learned scale starts at one and the learned shift at zero. A disabled scale acts as one, and a disabled shift acts as zero.

### Group count

- With $g = 1$, GroupNorm uses the same reduction axes as [[LayerNorm]] over the full channel and spatial shape. GroupNorm still uses one scale and shift per channel, not per channel and spatial position.
- With $g = c$, GroupNorm uses one group per channel. It computes the same statistics as instance normalization with current input statistics.

# 03. Practical

## Contracts

Use a floating-point tensor with the batch on axis 0 and channels on axis 1. For images, the shape is $(n, c, H, W)$, where $H$ is height and $W$ is width. Set `num_channels` to $c$. The group count must be a positive divisor of $c$. The output preserves the input shape.

## Example

Use `GroupNorm(2, 4)` on one image with four channels. Disable the affine transform and flatten the channels and spatial positions within each group to check normalization directly.

```py
import torch
from torch import nn

x = torch.arange(1., 25.).square().reshape(1, 4, 2, 3)
norm = nn.GroupNorm(2, 4, affine=False)
y = norm(x)

grouped = x.reshape(1, 2, -1)
mean = grouped.mean(dim=-1, keepdim=True)
var = grouped.var(dim=-1, correction=0, keepdim=True)
expected = (grouped - mean) / (var + norm.eps).sqrt()

assert y.shape == x.shape
torch.testing.assert_close(y, expected.reshape_as(x))
```

## Limitations

A group with only one value loses all input variation during normalization. PyTorch rejects this case when the batch also contains just one sample, even in evaluation mode.

## Parameters

### Library defaults

These are the PyTorch 2.15 `nn.GroupNorm` settings.

| **Parameter** | **Effect** | **Library default** |
| --- | --- | --- |
| `num_groups` | Sets the required number of channel groups. | -- |
| `num_channels` | Sets the required input channel count. | -- |
| `eps` | Adds a constant to the variance before the square root. | `1e-5` |
| `affine` | Enables learned scale and shift per channel. | `True` |
| `bias` | Enables the learned shift when `affine=True`. `False` keeps the scale but removes the shift. | `True` |

# 04. References

- [Wu and He (2018): Group Normalization](https://openaccess.thecvf.com/content_ECCV_2018/html/Yuxin_Wu_Group_Normalization_ECCV_2018_paper.html)
- PyTorch 2.15: [`GroupNorm`](https://docs.pytorch.org/docs/2.15/generated/torch.nn.GroupNorm.html)
