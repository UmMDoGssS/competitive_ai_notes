---
tags: [Method]
---

# 01. Overview
Max pooling takes the largest value in each window. Average pooling takes the mean. Neither learns weights or mixes channels.

# 02. Theory

## Formula
Fixed pooling uses a kernel size $k$ and stride $s$. With no padding, unit dilation, and floor mode, the output length is:
$$
l_"out" := floor(frac(l_"in" - k, s)) + 1
$$
The input length $l_"in"$ must be at least $k$.

Adaptive pooling computes windows from the input length and the requested `output_size`. These windows can overlap.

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

| **Parameter** | **Effect** | **Library default** |
| --- | --- | --- |
| `kernel_size` | Window size for fixed pooling. | -- |
| `stride` | Step between window starts for fixed pooling. | `None` (uses `kernel_size`) |
| `output_size` | Output length for adaptive pooling. | -- |

**User preset (fixed pooling):** `kernel_size=2`, `stride=2`.

# 04. References
- [[Convolution Layer]]
- PyTorch: [`MaxPool1d`](https://docs.pytorch.org/docs/stable/generated/torch.nn.MaxPool1d.html), [`AvgPool1d`](https://docs.pytorch.org/docs/stable/generated/torch.nn.AvgPool1d.html), [`AdaptiveMaxPool1d`](https://docs.pytorch.org/docs/stable/generated/torch.nn.AdaptiveMaxPool1d.html), [`AdaptiveAvgPool1d`](https://docs.pytorch.org/docs/stable/generated/torch.nn.AdaptiveAvgPool1d.html).
