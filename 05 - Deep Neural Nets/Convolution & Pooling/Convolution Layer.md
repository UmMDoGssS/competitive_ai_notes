---
tags: [Method]
---

# 01. Overview

A convolution layer computes local weighted sums using the same kernel weights at every output position. It can act on any number of ordered axes, such as time or space.
Like a [[Linear Layer]], it is affine with bias and does not include an activation function. This note covers ungrouped convolution with symmetric zero padding.

# 02. Theory

## Foundation

Use a channels-first layout with $r >= 1$ convolved axes and batch size $abs(cal(B))$. Batch, channel, and position indices start at zero. Axis labels run from $1$ to $r$.

| **Object** | **Shape**                                               | **Meaning**            |
| ------- | ------------------------------------------------------- | ---------------------- |
| $vb(X)$ | $(abs(cal(B)), c_"in", l_("in",1), dots, l_("in",r))$    | Input batch            |
| $vb(W)$ | $(c_"out", c_"in", k_1, dots, k_r)$                      | Learned kernel weights |
| $vb(b)$ | $(c_"out",)$                                            | Optional learned bias  |
| $vb(Y)$ | $(abs(cal(B)), c_"out", l_("out",1), dots, l_("out",r))$ | Output batch           |

On axis $i$, $l_("in",i)$, $k_i$, and $l_("out",i)$ are the input, kernel, and output lengths. Let $s_i$ be the stride and $d_i$ the dilation. Use $p_i$ zeros on each side of axis $i$.

## Assumptions

Locality favors patterns in nearby positions. Weight sharing favors patterns that are useful at different positions on the same axes.

## Formula

### Forward pass

Let $a$ index the sample, $j$ the output channel, and $c$ the input channel. Let $vb(u)$ be an output position and $cal(K)$ the set of kernel offsets $vb(v)$ with $0 <= vb(v)_i < k_i$ on every axis.
For each offset, $vb(z)$ is the sampled input position:
$$
vb(z)_i := s_i vb(u)_i - p_i + d_i vb(v)_i
$$
$$
vb(Y)_(a,j,vb(u)) := vb(b)_j + sum_(c=0)^(c_"in" - 1) sum_(vb(v) in cal(K)) vb(W)_(j,c,vb(v)) vb(X)_(a,c,vb(z))
$$
Treat samples outside the input as zero. Omit the bias term when bias is disabled. This operation is cross-correlation because it does not flip the kernel.

### Dilation and effective kernel span

Stride spaces the window starts. Dilation spaces the samples within a window. The effective kernel span $k'_i$ includes the gaps between samples:
$$
k'_i := d_i (k_i - 1) + 1
$$

### Output shape

Count the strided windows that fit in the padded input. Apply this formula independently to each convolved axis:
$$
l_("out",i) := floor(frac(l_("in",i) + 2 p_i - k'_i, s_i)) + 1
$$
The padded length $l_("in",i) + 2 p_i$ must be at least $k'_i$ on each axis for a nonempty output.
The output shape is $(abs(cal(B)), c_"out", l_("out",1), dots, l_("out",r))$.

# 03. Practical

## Contracts

- An unbatched input and output omit the leading batch axis. The input channel count must match the layer.
- Kernel sizes, strides, and dilations are positive integers. Padding sizes are nonnegative integers.
- There are $c_"out" times c_"in" times product_(i=1)^r k_i$ learned weights, plus $c_"out"$ learned scalars if bias is enabled.

## Example

```py
import torch
from torch import nn

x = torch.arange(1., 10.).reshape(1, 1, 9)
w = torch.tensor([[[1., 2., 3.]]])

for dilation, expected in [(2, [16., 28., 40., 22.]), (1, [8., 20., 32., 44., 26.])]:
    layer = nn.Conv1d(1, 1, 3, stride=2, padding=1, dilation=dilation, bias=False)
    with torch.no_grad():
        layer.weight.copy_(w)
        y = layer(x)
    torch.testing.assert_close(y, torch.tensor([[expected]]))
```

## Parameters

### Library defaults

These are the PyTorch `nn.Conv1d` settings used for ungrouped convolution with zero padding.

Use an odd `kernel_size` and keep `dilation=1` for both presets. **Preserve length** uses `stride=1`. **Downsample by 2** uses `stride=2` and rounds the output length up.

| **Parameter**                 | **Effect**                                    | **Library default** | **User defaults**     |
| ----------------------------- | --------------------------------------------- | ------------------- | --------------------- |
| `in_channels`, `out_channels` | Required input and output channel counts.     | --                  | --                    |
| `kernel_size`                 | Required number of samples per axis.          | --                  | `3`, `5` (for 2D CNN) |
| `stride`                      | Spaces window starts.                         | `1`                 | --                    |
| `padding`                     | Adds zeros to both sides of each axis.        | `0`                 | $floor(k' / 2)$       |
| `dilation`                    | Spaces samples within each window.            | `1`                 | --                    |
| `bias`                        | Enables one additive bias per output channel. | `True`              | --                    |

# 04. References

- [PyTorch: `nn.Conv1d`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv1d.html) — one-axis shape and parameter conventions.
