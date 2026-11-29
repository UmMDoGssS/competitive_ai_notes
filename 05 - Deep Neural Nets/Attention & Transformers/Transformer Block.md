---
tags: [Method]
---

# 01. Overview

A Transformer block maps a sequence of hidden states to a new sequence with the same length and feature width. [[Attention|Self-attention]] mixes information across allowed positions. A feed-forward network (FFN) transforms each position independently with the same weights. Residual connections add each sublayer's output to its input stream, and [[LayerNorm]] normalizes features within each position.

# 02. Theory

## Foundation

Let $cal(B)$ be the batch. Use a batch-first layout with axes for batch items, sequence positions, and features, in that order.

| **Object**  | **Meaning**                    |
| ----------- | ------------------------------ |
| $n$         | Sequence length                |
| $d_"model"$ | Model width                    |
| $h$         | Number of self-attention heads |
| $d_"ff"$    | Intermediate width of the FFN  |

| **Object** | **Object**                    | **Meaning**                |
| ---------- | ----------------------------- | -------------------------- |
| $vb(X)$    | $(abs(cal(B)), n, d_"model")$ | Block input                |
| $vb(U)$    | $(abs(cal(B)), n, d_"model")$ | State after self-attention |
| $vb(Y)$    | $(abs(cal(B)), n, d_"model")$ | Block output               |

Self-attention projects the combined output of its heads to width $d_"model"$. The FFN projects from width $d_"ff"$ back to $d_"model"$. Each residual addition needs two tensors of the same shape.

LayerNorm computes statistics across the $d_"model"$ features of each token. It does not combine positions or batch items. The FFN also does not mix positions or supply position information. A model can add position information to its input representations or supply it within attention.

## Formula

### Pre-norm forward pass

Let $a$ be multi-head self-attention with the chosen mask, and let $f$ be the FFN. Let $g_1$ and $g_2$ be separate LayerNorm functions for the two sublayers. In pre-norm, each sublayer reads a normalized tensor, but the residual path bypasses that normalization:

$$
vb(U) &:= vb(X) + a(g_1(vb(X))) \
vb(Y) &:= vb(U) + f(g_2(vb(U)))
$$

For one token vector $vb(x)$, the FFN projects to its intermediate width, applies an elementwise activation $sigma$, and projects back:

$$
f(vb(x)) := vb(W)_2 sigma(vb(W)_1 vb(x) + vb(b)_1) + vb(b)_2
$$

The learned matrices $vb(W)_1$ and $vb(W)_2$ have shapes $(d_"ff", d_"model")$ and $(d_"model", d_"ff")$. The biases $vb(b)_1$ and $vb(b)_2$ have lengths $d_"ff"$ and $d_"model"$. The original Transformer uses ReLU for $sigma$. On a tensor, $f$ applies the same transformation to every token. The block equations omit dropout.

### Post-norm comparison

The original Transformer applies LayerNorm after each residual addition. For the same two sublayers, the post-norm order is:

$$
vb(U) &:= g_1(vb(X) + a(vb(X))) \
vb(Y) &:= g_2(vb(U) + f(vb(U)))
$$

### Encoder and decoder variants

| **Block** | **Self-attention** | **Additional sublayer** |
| --- | --- | --- |
| Encoder | Bidirectional over valid input positions | None |
| Decoder-only | Causal: current and earlier valid positions | None in a standard decoder-only block |
| Decoder in an encoder–decoder model | Causal: current and earlier valid positions | Cross-attention between self-attention and the FFN |

Cross-attention takes queries from the decoder and keys and values from the encoder. The source and target lengths can differ. The cross-attention output has one vector per decoder query, so its residual addition stays on the decoder stream.

# 03. Practical

## Example

```python
import torch
from torch import nn

torch.manual_seed(0)
block = nn.TransformerEncoderLayer(
    d_model=16,
    nhead=4,
    dim_feedforward=32,
    batch_first=True,
    norm_first=True,
    dropout=0.0,
).eval()

x = torch.randn(2, 6, 16)
causal_mask = torch.ones(6, 6, dtype=torch.bool).triu(diagonal=1)

x_changed = x.clone()
x_changed[:, 3:, :] = torch.randn_like(x_changed[:, 3:, :])

with torch.inference_mode():
    y = block(x, src_mask=causal_mask)
    y_changed = block(x_changed, src_mask=causal_mask)

assert y.shape == y_changed.shape == x.shape
assert torch.isfinite(y).all() and torch.isfinite(y_changed).all()
torch.testing.assert_close(y[:, :3, :], y_changed[:, :3, :])
```

The output shape is `[2, 6, 16]`. Changing the last three inputs leaves the first three outputs unchanged within floating-point tolerance.

# 04. References

- [Vaswani et al., *Attention Is All You Need*, §§3.1–3.3](https://arxiv.org/abs/1706.03762) — original encoder and decoder blocks, attention, and position-wise FFN.
- [Xiong et al., *On Layer Normalization in the Transformer Architecture*](https://arxiv.org/abs/2002.04745) — pre-norm and post-norm placement.
- [PyTorch `TransformerEncoderLayer`](https://docs.pytorch.org/docs/stable/generated/torch.nn.TransformerEncoderLayer.html) and [PyTorch `MultiheadAttention`](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html) — layer options and mask shapes and semantics.
- [[Attention]] and [[LayerNorm]] — details of the two operations.
