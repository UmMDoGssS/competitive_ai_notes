---
tags: [Method]
---

# 01. Overview

ReLU is a cheap hidden-layer activation. Its variants change the negative branch, while GELU and SiLU provide smooth alternatives.

# 02. Theory

## Objectives

Add nonlinearity between layers. Otherwise, a stack of affine layers reduces to one affine layer.

## Formula

Let $z$ be a scalar preactivation. Apply each function elementwise to tensors.

### ReLU

$$
"ReLU"(z) &:= max(z, 0)\
"ReLU"'(z) &= cases(
    1 & "if" z > 0,
    0 & "if" z < 0,
)
$$
ReLU blocks gradients for negative inputs. At $z = 0$, it is not differentiable.

### LeakyReLU

$$
"LeakyReLU"(z) &:= max(z, 0) + alpha min(z, 0)\
"LeakyReLU"'(z) &= cases(
    1 & "if" z > 0,
    alpha & "if" z < 0,
)
$$
Where:
- $alpha$ is a fixed negative-branch slope, usually $0 < alpha < 1$.

### PReLU

$$
"PReLU"(z) &:= max(z, 0) + w min(z, 0)\
"PReLU"'(z) &= cases(
    1 & "if" z > 0,
    w & "if" z < 0,
)
$$
Where:
- $w$ is a learned negative-branch slope.

LeakyReLU and PReLU are not differentiable at zero unless their slope is $1$. Frameworks choose a backward convention there.

### RReLU

Randomized Leaky ReLU (RReLU) samples its negative-branch slope during training.
$$
"RReLU"(z) &:= max(z, 0) + alpha min(z, 0)\
"RReLU"'(z) &= cases(
    1 & "if" z > 0,
    alpha & "if" z < 0,
)
$$
Where:
- $l$ and $u$ are the lower and upper slope bounds.
- Training samples $alpha$ uniformly between $l$ and $u$, independently for each negative element on every forward pass.
- Evaluation uses $alpha := (l + u) / 2$.

The derivative holds the sampled slope fixed. At zero, RReLU is not differentiable unless $alpha = 1$.

### GELU

Let $c$ and $P$ be the standard normal cumulative distribution function and probability density function.
$$
"GELU"(z) &:= z c(z)\
"GELU"'(z) &= c(z) + z P(z)\
P(z) &:= frac(1, sqrt(2 pi)) exp(-z^2 / 2)
$$
The tanh approximation is:
$$
"GELU"(z) approx 0.5 z (1 + tanh(sqrt(2 / pi) (z + 0.044715 z^3)))
$$

### SiLU

$$
"SiLU"(z) &:= z sigma(z)\
"SiLU"'(z) &= sigma(z) + z sigma(z)(1 - sigma(z))\
$$
Where:
- $sigma$ is the logistic [[Sigmoid & Softmax|sigmoid]]. SiLU is also called Swish.

### ELU

$$
"ELU"(z) &:= cases(
    z & "if" z >= 0,
    alpha (exp(z) - 1) & "if" z < 0,
)\
"ELU"'(z) &= cases(
    1 & "if" z > 0,
    alpha exp(z) & "if" z < 0,
)
$$
$alpha > 0$ sets the negative saturation limit $-alpha$. ELU is differentiable at zero only when $alpha = 1$.

Very negative inputs make ELU's gradient approach zero.

# 03. Practical

## Workflow

Use these activations in hidden layers. Choose the output activation separately for the task and loss.

## Example

### ReLU

```py
import torch.nn as nn
import torch.nn.functional as F

class MyModel(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear1 = nn.Linear(in_dim, out_dim)
        self.linear2 = nn.Linear(out_dim, out_dim)
        self.linear3 = nn.Linear(out_dim, out_dim)
        self.activation = nn.ReLU()

    def forward(self, x):
        x = self.linear1(x)
        x = self.activation(x)  # using nn.ReLU
        x = self.linear2(x)
        x = F.relu(x)  # using nn.functional.relu
        x = self.linear3(x)
        return x
```

### LeakyReLU

```py
import torch.nn as nn
import torch.nn.functional as F

class MyModel(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear1 = nn.Linear(in_dim, out_dim)
        self.linear2 = nn.Linear(out_dim, out_dim)
        self.linear3 = nn.Linear(out_dim, out_dim)
        self.activation = nn.LeakyReLU(negative_slope=0.01)

    def forward(self, x):
        x = self.linear1(x)
        x = self.activation(x)
        x = self.linear2(x)
        x = F.leaky_relu(x, negative_slope=0.01)
        x = self.linear3(x)
        return x
```

### PReLU

```py
import torch.nn as nn

class MyModel(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear1 = nn.Linear(in_dim, out_dim)
        self.linear2 = nn.Linear(out_dim, out_dim)
        self.activation1 = nn.PReLU(num_parameters=1, init=0.25)

    def forward(self, x):
        x = self.linear1(x)
        x = self.activation1(x)
        x = self.linear2(x)
        return x
```

### RReLU

Pass `self.training` to the functional version so `model.eval()` switches both activations to the mean slope.
```py
import torch.nn as nn
import torch.nn.functional as F

class MyModel(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear1 = nn.Linear(in_dim, out_dim)
        self.linear2 = nn.Linear(out_dim, out_dim)
        self.activation = nn.RReLU(lower=1 / 8, upper=1 / 3)

    def forward(self, x):
        x = self.linear1(x)
        x = self.activation(x)
        x = self.linear2(x)
        return x
```

### GELU

```py
import torch.nn as nn
import torch.nn.functional as F

class MyModel(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear1 = nn.Linear(in_dim, out_dim)
        self.linear2 = nn.Linear(out_dim, out_dim)
        self.linear3 = nn.Linear(out_dim, out_dim)
        self.activation = nn.GELU(approximate="none")

    def forward(self, x):
        x = self.linear1(x)
        x = self.activation(x)
        x = self.linear2(x)
        x = F.gelu(x, approximate="none")
        x = self.linear3(x)
        return x
```

### SiLU

```py
import torch.nn as nn
import torch.nn.functional as F

class MyModel(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear1 = nn.Linear(in_dim, out_dim)
        self.linear2 = nn.Linear(out_dim, out_dim)
        self.linear3 = nn.Linear(out_dim, out_dim)
        self.activation = nn.SiLU()

    def forward(self, x):
        x = self.linear1(x)
        x = self.activation(x)
        x = self.linear2(x)
        x = F.silu(x)
        x = self.linear3(x)
        return x
```

### ELU

```py
import torch.nn as nn
import torch.nn.functional as F

class MyModel(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear1 = nn.Linear(in_dim, out_dim)
        self.linear2 = nn.Linear(out_dim, out_dim)
        self.linear3 = nn.Linear(out_dim, out_dim)
        self.activation = nn.ELU(alpha=1.0)

    def forward(self, x):
        x = self.linear1(x)
        x = self.activation(x)
        x = self.linear2(x)
        x = F.elu(x, alpha=1.0)
        x = self.linear3(x)
        return x
```

## Parameters

### Library defaults

These defaults apply to the PyTorch `torch.nn` modules below.

#### LeakyReLU

| **Parameter**             | **Effect**                      | **Library default** |
| ------------------------- | ------------------------------- | ------------------- |
| `negative_slope` ($alpha$) | Sets the slope for negative inputs. | `0.01`          |

#### PReLU

| **Parameter**    | **Effect**                                      | **Library default** |
| ---------------- | ----------------------------------------------- | ------------------- |
| `num_parameters` | Uses one shared slope or one slope per channel. | `1`                 |
| `init` ($w_0$)   | Sets the initial value of each learned slope.   | `0.25`              |

PyTorch treats dimension 1 as channels for inputs with at least two dimensions.

#### RReLU

| **Parameter** | **Effect**        | **Library default**           |
| ------------- | ----------------- | ----------------------------- |
| `lower` ($l$) | Lower slope bound | `0.125` ($1 / 8$)              |
| `upper` ($u$) | Upper slope bound | `0.3333333333333333` ($1 / 3$) |

#### GELU

| **Parameter** | **Effect**                                             | **Library default** |
| ------------- | ------------------------------------------------------ | ------------------- |
| `approximate` | `"none"` uses exact GELU. `"tanh"` uses an approximation. | `"none"`            |

#### ELU

| **Parameter** | **Effect**                                        | **Library default** |
| ------------- | ------------------------------------------------- | ------------------- |
| `alpha`       | Sets the negative saturation limit to $-alpha$.   | `1.0`               |

### Common parameters

| **Parameter**            | **Starting point**      | **When to change it**                                                 |
| ------------------------ | ----------------------- | --------------------------------------------------------------------- |
| PReLU `num_parameters`  | `1` for a shared slope. | Set it to the channel count if each channel needs its own learned slope. |
| GELU `approximate`       | `"none"` for exact GELU. | Use `"tanh"` when reproducing a model that used the tanh approximation. |

# 04. References

- [He et al. (2015), “Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification”](https://arxiv.org/abs/1502.01852)
- [Hendrycks and Gimpel (2016), “Gaussian Error Linear Units (GELUs)”](https://arxiv.org/abs/1606.08415)
- [Elfwing et al. (2017), “Sigmoid-Weighted Linear Units for Neural Network Function Approximation in Reinforcement Learning”](https://arxiv.org/abs/1702.03118)
- [Clevert et al. (2016), “Fast and Accurate Deep Network Learning by Exponential Linear Units (ELUs)”](https://arxiv.org/abs/1511.07289)
- PyTorch API: [ReLU](https://docs.pytorch.org/docs/stable/generated/torch.nn.ReLU.html), [LeakyReLU](https://docs.pytorch.org/docs/stable/generated/torch.nn.LeakyReLU.html), [PReLU](https://docs.pytorch.org/docs/stable/generated/torch.nn.PReLU.html), [RReLU](https://docs.pytorch.org/docs/stable/generated/torch.nn.RReLU.html), [GELU](https://docs.pytorch.org/docs/stable/generated/torch.nn.GELU.html), [SiLU](https://docs.pytorch.org/docs/stable/generated/torch.nn.SiLU.html), and [ELU](https://docs.pytorch.org/docs/stable/generated/torch.nn.ELU.html).
