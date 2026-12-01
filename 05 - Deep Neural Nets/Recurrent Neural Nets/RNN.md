---
tags: [Method]
---

# 01. Overview

A **vanilla recurrent neural network (RNN)** updates a fixed-width hidden state from the current input and the previous state. It shares the same weights across all steps. A separate head, such as a [[Linear Layer]], maps the hidden states to one prediction per sequence or per step.

# 02. Theory

## Objectives

A forward RNN learns to represent the sequence seen so far. The layer has no loss of its own. It learns through the task loss on the head's predictions.

## Foundation

For one forward layer, let $t$ index input steps from $1$ to $T$, the sequence length. Let $d_"in"$ be the input width and $d_"h"$ the hidden width. Vectors are columns.

| **Object** | **Space** | **Meaning** |
| --- | --- | --- |
| $vb(x)_t$ | $RR^(d_"in")$ | Input at step $t$ |
| $vb(h)_t$ | $RR^(d_"h")$ | State after step $t$. $vb(h)_0$ is the initial state. |
| $vb(W)_"ih"$ | $RR^(d_"h" times d_"in")$ | Input-to-hidden weights |
| $vb(W)_"hh"$ | $RR^(d_"h" times d_"h")$ | Hidden-to-hidden weights |
| $vb(b)_"ih"$, $vb(b)_"hh"$ | $RR^(d_"h")$ each | Learned bias vectors |

## Procedure

1. Start with the initial state $vb(h)_0$ and the first input $vb(x)_1$.
2. Combine the current input $vb(x)_t$ with the previous state $vb(h)_(t-1)$ to compute $vb(h)_t$.
3. Save $vb(h)_t$ as the output for this step. Use it as the previous state when the next input arrives. Repeat the update through step $T$.

Reusing the state makes the update recurrent. The second update reads $vb(x)_2$ directly and can depend on $vb(x)_1$ only through $vb(h)_1$.

**Backpropagation through time (BPTT)** applies the chain rule through the state updates and sums gradient contributions to the shared parameters. Gradients can vanish or explode over many steps, which makes long-range dependencies hard to learn.

## Formula

At each step $t$, apply the same update:

$$
vb(h)_t := f(vb(W)_"ih" vb(x)_t + vb(b)_"ih" + vb(W)_"hh" vb(h)_(t-1) + vb(b)_"hh")
$$

PyTorch applies $f$ elementwise: $tanh$ by default, or $"ReLU"$. With `bias=False`, omit both bias terms.

# 03. Practical

## Contracts

Use `output, h_n = rnn(x, h_0)` with `torch.nn.RNN`. In the batch shapes below, `B` is the batch size, `T` is the number of steps, and `K` is `num_layers`. `F` is `input_size`, `H` is `hidden_size`, and `D` is `1` for a forward RNN or `2` for a bidirectional RNN.

| **Tensor** | **Shape (`batch_first=True`)** | **Meaning**                                   |
| ---------- | ------------------------------ | --------------------------------------------- |
| `x`        | `(B, T, F)`                    | Input features at each step                   |
| `h_0`      | `(K * D, B, H)`                | Initial states. Defaults to zeros if omitted. |
| `output`   | `(B, T, D * H)`                | Last layer's states at every input position   |
| `h_n`      | `(K * D, B, H)`                | Terminal states of every layer and direction  |

The default `batch_first=False` swaps the first two axes of `x` and `output` only.

- **One prediction per step:** Apply the head to dense `output`. Unpack packed output first if the head expects a dense batch. Exclude padded positions from the loss.
- **One prediction per sequence (forward):** Use `h_n[-1]` for unpadded or packed input. With dense right padding, gather `output[i, lengths[i] - 1]` for each batch row `i` instead (`batch_first=True`). Dense RNNs update their states even on zero padding.
- **One prediction per sequence (bidirectional):** Concatenate `h_n[-2]` (forward) and `h_n[-1]` (reverse) along the feature axis. Pack unequal-length inputs, so the reverse direction does not read padding first. Do not use bidirectionality when it would expose inputs unavailable at prediction time.

## Example

Run one forward `tanh` layer on two unpadded sequences. Check that the last output matches the last layer's terminal state.

```py
import torch
from torch import nn

rnn = nn.RNN(input_size=1, hidden_size=2, batch_first=True)
x = torch.tensor([[[1.0], [0.0], [-1.0]], [[0.5], [1.0], [0.0]]])
output, h_n = rnn(x)

assert output.shape == (2, 3, 2)
assert h_n.shape == (1, 2, 2)
torch.testing.assert_close(output[:, -1, :], h_n[-1])
```

# 04. References

- [PyTorch: `torch.nn.RNN`](https://docs.pytorch.org/docs/stable/generated/torch.nn.RNN.html) — full API and defaults.
- [Dive into Deep Learning: Backpropagation Through Time](https://d2l.ai/chapter_recurrent-neural-networks/bptt.html) — gradient paths and truncation.
- [[Sequence Modelling]] — padding, packing, and loss masks.
