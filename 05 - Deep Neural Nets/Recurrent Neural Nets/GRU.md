---
tags: [Method]
---

# 01. Overview

A **gated recurrent unit (GRU)** is a recurrent layer that uses a reset gate and an update gate. It carries one hidden state between steps. Unlike an [[LSTM]], it has no separate cell state.

# 02. Theory

## Objectives

A GRU learns what to retain and what to replace in its hidden state. The reset gate controls the recurrent contribution to the candidate state. The update gate controls how much of the previous state to carry forward directly.

## Foundation

Consider one forward layer. Let $t$ index steps from $1$ to $T$, the sequence length. Let $d_"in"$ be the input width and $d_"h"$ the hidden width. Vectors are columns.

| **Object** | **Space** | **Meaning** |
| --- | --- | --- |
| $vb(x)_t$ | $RR^(d_"in")$ | Input at step $t$ |
| $vb(h)_t$ | $RR^(d_"h")$ | Hidden state after step $t$. $vb(h)_0$ is the initial state. |
| $vb(r)_t$ | $(0, 1)^(d_"h")$ | Reset gate |
| $vb(z)_t$ | $(0, 1)^(d_"h")$ | Update gate |
| $vb(n)_t$ | $(-1, 1)^(d_"h")$ | Candidate hidden state |

## Procedure

1. Start with the initial hidden state $vb(h)_0$.
2. Compute the reset and update gates from $vb(x)_t$ and $vb(h)_(t-1)$.
3. Scale the recurrent contribution with the reset gate. Combine it with the input contribution to form the candidate.
4. Use the update gate to mix the candidate and the previous state. Return the result as the step output.

Pass that same state to the next step. At input step $2$, use $vb(h)_1$ to compute the gates and candidate. Then mix the candidate with $vb(h)_1$.

## Formula

For each gate or candidate label $s in {r, z, n}$, compute the input contribution $vb(a)_(s,t)$ and the recurrent contribution $vb(u)_(s,t)$:

$$
vb(a)_(s,t) &:= vb(W)_(s,"ih") vb(x)_t + vb(b)_(s,"ih") \
vb(u)_(s,t) &:= vb(W)_(s,"hh") vb(h)_(t-1) + vb(b)_(s,"hh")
$$

The input and recurrent weights have shapes $d_"h" times d_"in"$ and $d_"h" times d_"h"$. Both biases have width $d_"h"$. Apply sigmoid $sigma$ and $tanh$ elementwise. Let $dot.o$ denote elementwise multiplication and $vb(1) in RR^(d_"h")$ be the vector of ones.

$$
vb(r)_t &:= sigma(vb(a)_(r,t) + vb(u)_(r,t)) \
vb(z)_t &:= sigma(vb(a)_(z,t) + vb(u)_(z,t)) \
vb(n)_t &:= tanh(vb(a)_(n,t) + vb(r)_t dot.o vb(u)_(n,t)) \
vb(h)_t &:= (vb(1) - vb(z)_t) dot.o vb(n)_t + vb(z)_t dot.o vb(h)_(t-1)
$$

When an update gate entry is near $1$, the corresponding hidden state entry stays close to its previous value. PyTorch applies the reset gate after the candidate's recurrent matrix multiplication and bias addition. The original formulation applies it to the previous state before the matrix multiplication.

# 03. Practical

## Contracts

Use `output, h_n = gru(x, h_0)` with `torch.nn.GRU`. Omit `h_0` to start the hidden state at zero.

In the shapes below, `B` is the batch size and `T` is the number of steps. `K` is `num_layers`, `F` is `input_size`, and `H` is `hidden_size`. `D` is `1` for a forward layer or `2` for a bidirectional layer.

| **Tensor** | **Shape (`batch_first=True`)** | **Meaning** |
| --- | --- | --- |
| `x` | `(B, T, F)` | Input features at each step |
| `h_0` | `(K * D, B, H)` | Initial hidden states |
| `output` | `(B, T, D * H)` | Last layer's hidden states at every input position |
| `h_n` | `(K * D, B, H)` | Terminal hidden states of every layer and direction |

The default `batch_first=False` swaps the first two axes of dense `x` and `output` only.

- **Per step:** Use `output`. Packed input returns packed `output`. If you use dense output, exclude padding from the loss.
- **Forward:** Use `h_n[-1]` for unpadded or packed input. With dense right padding, gather the last valid `output` for each sequence.
- **Bidirectional:** Concatenate `h_n[-2]` (forward) and `h_n[-1]` (reverse) along the feature axis for a sequence prediction. Pack unequal-length inputs. The reverse direction reaches its terminal state at the first valid input position.

## Example

Run one forward layer on two unpadded sequences. Check that the last output matches the terminal hidden state.

```py
import torch
from torch import nn

gru = nn.GRU(input_size=1, hidden_size=2, batch_first=True)
x = torch.tensor([[[1.0], [0.0], [-1.0]], [[0.5], [1.0], [0.0]]])
output, h_n = gru(x)

assert output.shape == (2, 3, 2)
assert h_n.shape == (1, 2, 2)
torch.testing.assert_close(output[:, -1, :], h_n[-1])
```

# 04. References

- [PyTorch: `torch.nn.GRU`](https://docs.pytorch.org/docs/stable/generated/torch.nn.GRU.html) — equations and reset gate placement.
- [[RNN]] — shared weights and backpropagation through time.
- [[Sequence Modelling]] — padding, packing, and loss masks.
