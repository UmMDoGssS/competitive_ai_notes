---
tags: [Method]
---

# 01. Overview
A linear layer learns weighted sums of input features and an optional additive bias. It is also called a dense or fully connected layer.
With bias, the transformation is affine rather than strictly linear. The layer does not include an activation function.

# 02. Theory

## Foundation
Let $n$ be the input width, $m$ the output width, and $abs(cal(B))$ the batch size. Assume positive integer widths and batch size.
Individual vectors are columns. A batch stores samples as rows, as in [[Vectors & Matrices]].

| Object  | Space                      | Meaning               |
| ------- | -------------------------- | --------------------- |
| $vb(x)$ | $RR^n$                     | One input vector      |
| $vb(W)$ | $RR^(m times n)$           | Learned weight matrix |
| $vb(b)$ | $RR^m$                     | Learned bias vector   |
| $vb(y)$ | $RR^m$                     | One output vector     |
| $vb(X)$ | $RR^(abs(cal(B)) times n)$ | Input batch           |
| $vb(Y)$ | $RR^(abs(cal(B)) times m)$ | Output batch          |
Mathematical indices start at one. Index $i$ selects an output component, $j$ an input component, and $r$ a sample.
For example, $vb(W)_(i,j)$ is a scalar weight, and $vb(X)_(r,j)$ is a scalar input feature.

## Assumptions
Assumes the data can be predicted using a linear transformation. However when many linear layers are put together in series with activation functions between them, the model may learn non linear relationships.

## Formula

### Forward pass
For one input:
$$
vb(y) &:= f(vb(x)) = vb(W) vb(x) + vb(b) \
vb(y)_i &= sum_(j=1)^n vb(W)_(i,j) vb(x)_j + vb(b)_i
$$
Each output component has its own weights and bias. Setting the bias vector to zero gives a strictly linear map.

For a row batch, let $vb(1) in RR^(abs(cal(B)))$ be a column vector whose entries are all one:
$$
vb(Y) := vb(X) vb(W)^T + vb(1) vb(b)^T
$$
The outer product adds the same bias vector to every output row. PyTorch performs this addition through broadcasting.
The layer has $m times n + m$ learned scalar parameters with bias, or $m times n$ without bias.

### Backward pass
The layer has no independent loss function. Its gradients come from a scalar loss $cal(L)$ in the surrounding model.
Define the upstream gradient:
$$
vb(G) := pdv(cal(L), vb(Y)) in RR^(abs(cal(B)) times m)
$$
Then:
$$
pdv(cal(L), vb(W)) &= vb(G)^T vb(X) \
pdv(cal(L), vb(b)) &= vb(G)^T vb(1) \
pdv(cal(L), vb(X)) &= vb(G) vb(W)
$$
The bias gradient sums contributions across samples. If the loss uses a mean reduction, $vb(G)$ already contains that scaling. Do not divide by the batch size again.
If `bias=False`, omit the bias terms and bias gradient.

# 03. Practical

## Contracts
`nn.Linear(in_features=in_dim, out_features=out_dim)` transforms only the last input dimension. It preserves all leading dimensions and does not flatten the input.

| Input                  | Output                  | Interpretation                                   |
| ---------------------- | ----------------------- | ------------------------------------------------ |
| `(in_dim,)`            | `(out_dim,)`            | One sample                                       |
| `(BATCH_SIZE, in_dim)` | `(BATCH_SIZE, out_dim)` | Row batch                                        |
| `(..., in_dim)`        | `(..., out_dim)`        | Any number of leading dimensions, including none |

- `layer.weight` has shape `(out_dim, in_dim)`. The row-batch calculation uses `x @ layer.weight.T`, not `x @ layer.weight`.
- `layer.bias` has shape `(out_dim,)`, or is `None` when `bias=False`.
- The same parameters apply at every leading-dimension position. The layer does not mix samples or token positions.
- For ordinary real-valued use without mixed precision, match the input's floating-point dtype and device to the layer's parameters.
- Outputs are unrestricted real values, not probabilities.

## Example
```py
import torch
from torch import nn

# With bias
layer = nn.Linear(3, 2, dtype=torch.float64)
with torch.no_grad():
    layer.weight.copy_(torch.tensor(
        [[1., 2., 3.], [-1., 0., 1.]], dtype=torch.float64
    ))
    layer.bias.copy_(torch.tensor([0.5, -0.5], dtype=torch.float64))

x = torch.tensor(
    [[1., 0., -1.], [0., 2., 1.]],
    dtype=torch.float64,
    requires_grad=True,
)
y = layer(x)

# Output
expected = torch.tensor([[-1.5, -2.5], [7.5, 0.5]], dtype=x.dtype)
torch.testing.assert_close(y, expected)
torch.testing.assert_close(y, x @ layer.weight.T + layer.bias)
torch.testing.assert_close(layer(x[0]), y[0])
assert y.shape == (2, 2)
assert sum(p.numel() for p in layer.parameters()) == 8
assert layer(torch.zeros(4, 5, 3, dtype=x.dtype)).shape == (4, 5, 2)

# No bias
no_bias = nn.Linear(3, 2, bias=False, dtype=x.dtype)
assert no_bias.bias is None
assert sum(p.numel() for p in no_bias.parameters()) == 6
torch.testing.assert_close(no_bias(x), x @ no_bias.weight.T)

# Gradient
g = torch.tensor([[1., 2.], [-1., 3.]], dtype=x.dtype)
loss = (y * g).sum()
loss.backward()
torch.testing.assert_close(layer.weight.grad, g.T @ x.detach())
torch.testing.assert_close(layer.bias.grad, g.sum(dim=0))
torch.testing.assert_close(x.grad, g @ layer.weight.detach())
print(y.detach())
```

Expected output:
```text
tensor([[-1.5000, -2.5000],
        [ 7.5000,  0.5000]], dtype=torch.float64)
```

## Parameters

| **Parameter**        | **Effect**                                                 | **Default**                                              |
| -------------------- | ---------------------------------------------------------- | -------------------------------------------------------- |
| `in_features` ($n$)  | Sets the input width. Must match the last input dimension. | Required                                                 |
| `out_features` ($m$) | Sets the output width.                                     | Required                                                 |
| `bias`               | Enables a learned additive bias.                           | `True`                                                   |
| `device`             | Selects the parameter device at construction.              | `None`: current default device. Set to GPU with `"cuda"` |
| `dtype`              | Selects the parameter dtype at construction.               | `None`: current default floating-point dtype             |

These constructor settings are not learned. The learned state is `weight` and, when enabled, `bias`.
The constructor's `bias` argument is a Boolean switch. The attribute `layer.bias` holds the learned vector or `None`.

By default, PyTorch samples weights and enabled biases uniformly between $-1 / sqrt(n)$ and $1 / sqrt(n)$.

## Tuning
- Keep `in_features` consistent with the upstream representation. Set an output head's width from the task, such as one logit per class.
- Tune hidden-layer width against validation performance and parameter cost. There is no universal best width.
- Start with PyTorch's default initialization unless the architecture requires a different scheme.
- Keep bias enabled unless a specific architectural reason makes it redundant. `bias=False` removes only the offset, not the learned weights.

# 04. References
- [PyTorch API: `torch.nn.Linear`](https://docs.pytorch.org/docs/stable/generated/torch.nn.Linear.html) — shapes, constructor settings, learned state, and initialization.
- [[Vectors & Matrices]] — matrix products and row-batch orientation.
- [[ReLU Family]] — hidden-layer nonlinearities.
- [[05 - Deep Neural Nets/Loss & Optimizers/Optimizers|Optimizers]] — parameter updates and training loops.
