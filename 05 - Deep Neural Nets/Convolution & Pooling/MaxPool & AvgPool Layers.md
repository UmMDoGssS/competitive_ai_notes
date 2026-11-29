---
tags: [Method]
---

# 01. Overview

Max pooling takes the largest value in each window. Average pooling takes the mean. Neither learns weights or mixes channels.

# 02. Theory

## Foundation

Use a channels-first layout with one pooled axis. Let $abs(cal(B))$ be the batch size and $c$ the channel count.
Let $l_"in"$ and $l_"out"$ be the input and output lengths on the pooled axis.
Sample index $a$, channel index $j$, input position $t$, and output position $u$ start at zero.

| **Object** | **Shape**                   | **Meaning**  |
| ------- | --------------------------- | ------------ |
| $vb(X)$ | $(abs(cal(B)), c, l_"in")$  | Input batch  |
| $vb(Y)$ | $(abs(cal(B)), c, l_"out")$ | Output batch |

For fixed pooling, $k$ and $s$ are the kernel size and stride, both positive integers.
The set $cal(W)_u$ contains the input positions for output position $u$, from $b_u$ inclusive to $e_u$ exclusive.

## Assumptions

Pooling assumes nearby feature values within a channel are related. A local maximum or mean summarizes those values when their exact positions are less important.

## Formula

### Forward pass

For fixed pooling, use no padding, unit dilation, and floor mode. The stride spaces the window starts:
$$
b_u &:= s u \
e_u &:= b_u + k
$$

Adaptive pooling derives the window bounds from the input length and the requested output length:
$$
b_u &:= floor(frac(u l_"in", l_"out")) \
e_u &:= ceil(frac((u + 1) l_"in", l_"out"))
$$
Adaptive windows can overlap.

For each sample and channel, take the maximum or mean over the window:
$$
vb(Y)_(a,j,u) := cases(
  max_(t in cal(W)_u) vb(X)_(a,j,t) & "for max pooling",
  frac(1, abs(cal(W)_u)) sum_(t in cal(W)_u) vb(X)_(a,j,t) & "for average pooling",
)
$$

### Output shape

Fixed pooling counts the windows that fit. The input length $l_"in"$ must be at least $k$.
$$
l_"out" := floor(frac(l_"in" - k, s)) + 1
$$
For adaptive pooling, $l_"out"$ is the requested positive `output_size`.

Both variants map $(abs(cal(B)), c, l_"in")$ to $(abs(cal(B)), c, l_"out")$.
For 2D pooling, apply the window bounds and output-size rules separately to height and width.

# 03. Practical

## Contracts

PyTorch's 1D layers take `(batch, channels, length)` or `(channels, length)`. Pooling changes only the length.

## Example

```py
import torch
from torch import nn

x = torch.arange(1., 6.).reshape(1, 1, 5)
for pool, expected in [
    (nn.MaxPool1d(2, stride=2), [2., 4.]),
    (nn.AvgPool1d(2, stride=2), [1.5, 3.5]),
    (nn.AdaptiveMaxPool1d(2), [3., 5.]),
    (nn.AdaptiveAvgPool1d(2), [2., 4.]),
]:
    torch.testing.assert_close(pool(x), torch.tensor([[expected]]))
```

## Parameters

### Library defaults

These settings apply to PyTorch's fixed and adaptive 1D pooling layers.

| **Parameter** | **Effect**                                    | **Library default**         | **User default**      |
| ------------- | --------------------------------------------- | --------------------------- | --------------------- |
| `kernel_size` | Window size for fixed pooling.                | --                          | `(2, 2)` (For 2D CNN) |
| `stride`      | Step between window starts for fixed pooling. | `None` (uses `kernel_size`) | --                    |
| `output_size` | Output length for adaptive pooling.           | --                          | --                    |

# 04. References

- [[Convolution Layer]]
- PyTorch: [`MaxPool1d`](https://docs.pytorch.org/docs/stable/generated/torch.nn.MaxPool1d.html), [`AvgPool1d`](https://docs.pytorch.org/docs/stable/generated/torch.nn.AvgPool1d.html), [`AdaptiveMaxPool1d`](https://docs.pytorch.org/docs/stable/generated/torch.nn.AdaptiveMaxPool1d.html), [`AdaptiveAvgPool1d`](https://docs.pytorch.org/docs/stable/generated/torch.nn.AdaptiveAvgPool1d.html).
