---
tags: [Theory]
---

# 01. Overview

An embedding represents an item as a vector that a model can use. Common examples include tokens, product IDs, and image patches.

# 02. Theory

## Definition

An embedding maps each input to a vector with a fixed number of dimensions. A token embedding layer uses a token ID to select a row from a learned table. The ID selects the row, but its numeric value does not encode similarity between tokens.

## Explanation

### Positional embeddings

Token embeddings tell a model **which token** occurs. Positional embeddings tell it **where**. Without a positional signal, unmasked [[Attention|self-attention]] cannot tell which token comes before another.

One Transformer design adds a position vector to each token embedding before attention. At position $i$, let $t_i$ be the token ID, $f(t_i)$ its embedding, and $vb(p)_i$ the same-width position vector. The input vector $vb(x)_i$ is:

$$
vb(x)_i := f(t_i) + vb(p)_i
$$

The position vector can come from a learned table or a fixed rule, such as a sinusoidal encoding. Addition is one way to supply position information. See [[Tokenization & Sequence Modelling]].

## Example

A classic word2vec analogy compares differences between learned word vectors. Let $vb(v)_"king"$ denote the vector for *king*, and use the same notation for the other words:

$$
vb(v)_"king" - vb(v)_"queen" &approx vb(v)_"man" - vb(v)_"woman" \
vb(v)_"king" - vb(v)_"man" + vb(v)_"woman" &approx vb(v)_"queen"
$$

The vector arithmetic can land near *queen* in some trained embedding spaces. This is an empirical pattern, not an exact identity or a guarantee.

# 03. References

- Mikolov et al. (2013), [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781).
- Vaswani et al. (2017), [Attention Is All You Need](https://arxiv.org/abs/1706.03762), §3.5.
