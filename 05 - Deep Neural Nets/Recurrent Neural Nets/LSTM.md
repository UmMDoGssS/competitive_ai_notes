---
tags: [Method]
---

# 01. Overview

A **long short-term memory (LSTM)** layer is a gated recurrent layer that carries two states between steps. The cell state stores information. The hidden state exposes part of that information as the output at each step.

# 02. Theory

## Objectives

An LSTM learns what to retain in the cell state, what to write into it, and what to expose in the hidden state. The gates can help preserve information across many steps, but they do not guarantee that the layer learns long-range dependencies.

## Foundation

Consider one forward layer without projection. Let $t$ index steps from $1$ to $T$, the sequence length. Let $d_"in"$ be the input width and $d_"h"$ the hidden and cell width. Vectors are columns.

| **Object**           | **Space**         | **Meaning**                                                                |
| -------------------- | ----------------- | -------------------------------------------------------------------------- |
| $vb(x)_t$            | $RR^(d_"in")$     | Input at step $t$                                                          |
| $vb(h)_t$, $vb(c)_t$ | $RR^(d_"h")$ each | Hidden and cell states after step $t$. Index $0$ gives the initial states. |
| $vb(i)_t$            | $(0, 1)^(d_"h")$  | Input gate: how much candidate content to write                            |
| $vb(f)_t$            | $(0, 1)^(d_"h")$  | Forget gate: how much of the previous cell state to keep                   |
| $vb(o)_t$            | $(0, 1)^(d_"h")$  | Output gate: how much of the transformed cell state to expose              |
| $vb(g)_t$            | $(-1, 1)^(d_"h")$ | Candidate cell content                                                     |

## Procedure

1. Start with the initial hidden state $vb(h)_0$ and cell state $vb(c)_0$.
2. Compute the gates and candidate from $vb(x)_t$ and $vb(h)_(t-1)$.
3. Use the forget gate to retain part of the previous cell state. Add the candidate scaled by the input gate.
4. Apply the output gate to the transformed new cell state to get $vb(h)_t$. Return the hidden state as the step output.

Pass **both** states to the next step. At input step $2$, use $vb(h)_1$ to compute the gates and candidate. Use $vb(c)_1$ to update the cell state.

## Formula

For each gate or candidate label $s in {i, f, g, o}$, compute:

$$
vb(a)_(s,t) := vb(W)_(s,"ih") vb(x)_t + vb(b)_(s,"ih") + vb(W)_(s,"hh") vb(h)_(t-1) + vb(b)_(s,"hh")
$$

For each label, the input and recurrent weights have shapes $d_"h" times d_"in"$ and $d_"h" times d_"h"$. Both biases have width $d_"h"$. Apply sigmoid $sigma$ and $tanh$ elementwise. Let $dot.o$ denote elementwise multiplication.

$$
vb(i)_t &:= sigma(vb(a)_(i,t)) \
vb(f)_t &:= sigma(vb(a)_(f,t)) \
vb(g)_t &:= tanh(vb(a)_(g,t)) \
vb(o)_t &:= sigma(vb(a)_(o,t)) \
vb(c)_t &:= vb(f)_t dot.o vb(c)_(t-1) + vb(i)_t dot.o vb(g)_t \
vb(h)_t &:= vb(o)_t dot.o tanh(vb(c)_t)
$$

# 03. Practical

## Contracts

Use `output, (h_n, c_n) = lstm(x, (h_0, c_0))` with `torch.nn.LSTM`. Omit the initial state tuple to start both states at zero.

In the unprojected shapes below, `B` is the batch size and `T` is the number of steps. `K` is `num_layers`, `F` is `input_size`, and `H` is `hidden_size`. `D` is `1` for a forward layer or `2` for a bidirectional layer.

| **Tensor**   | **Shape (`batch_first=True`)** | **Meaning**                                                  |
| ------------ | ------------------------------ | ------------------------------------------------------------ |
| `x`          | `(B, T, F)`                    | Input features at each step                                  |
| `h_0`, `c_0` | `(K * D, B, H)` each           | Initial hidden and cell states                               |
| `output`     | `(B, T, D * H)`                | Last layer's hidden states at every input position           |
| `h_n`, `c_n` | `(K * D, B, H)` each           | Terminal hidden and cell states of every layer and direction |

The default `batch_first=False` swaps the first two axes of dense `x` and `output` only. With projection, `proj_size` replaces `H` in the hidden states and per-direction output, but not in the cell states.

- **Per step:** Use `output`. Packed input returns packed `output`. If you use dense output, exclude padding from the loss.
- **Forward:** Use `h_n[-1]` for unpadded or packed input. With dense right padding, gather the last valid `output` for each sequence. If you need the terminal cell states of padded sequences, pack the input and read `c_n[-1]`.
- **Bidirectional:** Concatenate `h_n[-2]` (forward) and `h_n[-1]` (reverse) along the feature axis for a sequence prediction. Pack unequal-length inputs. The reverse direction reaches its terminal state at the first valid input position.

## Example

Run one forward layer on two unpadded sequences. Check that the last output matches the terminal hidden state. The terminal cell state is returned separately.

```py
import torch
from torch import nn

lstm = nn.LSTM(input_size=1, hidden_size=2, batch_first=True)
x = torch.tensor([[[1.0], [0.0], [-1.0]], [[0.5], [1.0], [0.0]]])
output, (h_n, c_n) = lstm(x)

assert output.shape == (2, 3, 2)
assert h_n.shape == c_n.shape == (1, 2, 2)
torch.testing.assert_close(output[:, -1, :], h_n[-1])
```

# 04. References

- [PyTorch: `torch.nn.LSTM`](https://docs.pytorch.org/docs/stable/generated/torch.nn.LSTM.html) — equations and tensor shapes.
- [[RNN]] — shared weights and backpropagation through time.
- [[Sequence Modelling]] — padding, packing, and loss masks.
