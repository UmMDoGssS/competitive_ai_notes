---
tags: [Theory]
---

# 01. Overview

Attention lets a model retrieve different information for different queries. It scores available items, converts the scores to weights, and uses those weights to mix the items' values.

A recurrent decoder can use attention to read from its encoder states. A Transformer uses attention as its main way to mix information across positions, without passing it through recurrent steps.

# 02. Theory

## Definition

### Queries, keys, and values

- A **query** represents what the current position is looking for.
- A **key** represents how an available item can be matched to a query.
- A **value** carries the information that the item can contribute to the output.

Each item has a paired key and value. The query and key determine the match score. The value contributes to the output. A query can retrieve several values at once by giving them nonzero weights.

### From scores to outputs

Let $vb(q)_i$ be the query at position $i$. Let $vb(k)_j$ and $vb(v)_j$ be the paired key and value at position $j$. Positions start at $1$. For $n_k$ available keys, attention computes one output vector $vb(z)_i$:

1. **Score.** A scoring function $f$ produces a scalar score for each query–key pair. Write these scores as entries of the matrix $vb(S)$.
2. **Normalize.** Apply [[Sigmoid & Softmax|softmax]] over the keys for this query. The resulting weights form row $i$ of the matrix $vb(A)$.
3. **Mix.** Take the weighted sum of the paired values.

$$
vb(S)_(i,j) &:= f(vb(q)_i, vb(k)_j) \
vb(A)_(i,j) &:= frac(exp(vb(S)_(i,j)), sum_(r=1)^(n_k) exp(vb(S)_(i,r))) \
vb(z)_i &:= sum_(j=1)^(n_k) vb(A)_(i,j) vb(v)_j
$$

Scores are unnormalized. The weights for each query are nonnegative and sum to one. The normalization does not mix scores from different queries.

## Foundation

### Prerequisites and notation

Attention operates on representations such as [[02 - Data & Processing/Modalities & Representaions/Embeddings|embeddings]] or hidden states. See [[02 - Data & Processing/Modalities & Representaions/Sequence Modeling|sequence modeling]] for how models represent ordered inputs.

For one sequence or sequence pair, let $n_q$ be the number of queries and $n_k$ the number of key–value pairs. Individual vectors are columns. The matrices below store their transposes as rows, so each row corresponds to one position. The widths $d_q$, $d_k$, and $d_v$ count the features of a query, a key, and a value, respectively.

| Matrix           | Shape           | Contents                         |
| ---------------- | --------------- | -------------------------------- |
| $vb(Q)$          | $n_q times d_q$ | Queries                          |
| $vb(K)$          | $n_k times d_k$ | Keys                             |
| $vb(V)$          | $n_k times d_v$ | Values                           |
| $vb(S)$, $vb(A)$ | $n_q times n_k$ | Scores and weights, respectively |
| $vb(Z)$          | $n_q times d_v$ | Output vectors                   |

In matrix form, softmax normalizes each row of $vb(S)$ separately. Multiplying by $vb(V)$ produces one output row per query:

$$
vb(Z) := vb(A) vb(V)
$$

## Explanation

### Where queries, keys, and values come from

#### Self-attention

In **self-attention**, queries, keys, and values come from the same sequence. For example, a word's representation can use information from other words in the same sentence.

A common construction uses separate learned linear projections of the input matrix $vb(X)$. The equations omit projection biases:

$$
vb(Q) &:= vb(X) vb(W)_"query" \
vb(K) &:= vb(X) vb(W)_"key" \
vb(V) &:= vb(X) vb(W)_"value"
$$

The same source does not imply equal queries, keys, and values. The projections give each representation a different role.

#### Cross-attention

In **cross-attention**, queries come from one sequence and keys and values come from another. In a recurrent translation model, the decoder state supplies the query. The encoder states supply the key–value pairs. The decoder can form a different source summary at each step instead of relying on a single fixed summary.

The sequences need not have the same length. Two target queries over three source positions produce a $2 times 3$ weight matrix and two output vectors.

### How attention scores are computed

The scoring function changes how a query matches a key. It does not change which axis softmax normalizes or how the weights mix the values.

#### Bahdanau (additive scoring)

Bahdanau attention projects the query and key into a shared scoring space. It adds the projections, applies $tanh$ elementwise, and uses a learned vector $vb(u)$ to reduce the result to a scalar:

$$
vb(S)_(i,j) := vb(u)^T tanh(vb(U)_"query" vb(q)_i + vb(U)_"key" vb(k)_j)
$$

The two scoring projections must have the same output width, but the query and key widths can differ. *Additive* refers to adding the projections before the nonlinearity. In the original recurrent model, the previous decoder state queries the encoder states. The model scores each encoder state and uses the state itself as the value.

#### Luong (dot and general scoring)

Luong attention offers multiple scoring functions. The **dot** score is the unscaled inner product. It requires the query and key to have the same width:

$$
vb(S)_(i,j) := vb(q)_i^T vb(k)_j
$$

The **general** score inserts a learned matrix $vb(W) in RR^(d_q times d_k)$. This bilinear score lets the model learn how key features interact with query features:

$$
vb(S)_(i,j) := vb(q)_i^T vb(W) vb(k)_j
$$

Luong et al. also compare a *concat* variant that concatenates the query and key before scoring them.

#### Scaled dot-product scoring

Scaled dot-product attention divides the dot product by the square root of the shared query and key width, $d_k$. It applies this scaling before softmax:

$$
vb(S)_(i,j) &:= frac(vb(q)_i^T vb(k)_j, sqrt(d_k)) \
vb(S) &:= frac(vb(Q) vb(K)^T, sqrt(d_k))
$$

The scale depends on feature width, not sequence length. If all query and key components are mutually independent, have mean zero, and have variance one, each product has variance one. The unscaled dot product sums $d_k$ such products, so its variance is $d_k$. Dividing by $sqrt(d_k)$ gives variance one under those assumptions.

This calculation explains why scaling helps keep softmax from putting almost all the weight on one key as the width grows. It does not guarantee variance one for learned queries and keys.

### Which positions can be attended to

#### Bidirectional attention

With **bidirectional self-attention**, each query can use valid keys at earlier and later positions, as well as its own position. This suits tasks where the whole input is available. For example, a Transformer encoder can use words on either side to build a representation of a word.

#### Causal attention

With **causal self-attention**, a query at position $i$ can use only keys at positions $j <= i$. This blocks information from later positions. For three valid positions, the visibility matrix is lower triangular. Rows are queries, columns are keys, and $1$ means the pair is allowed:

$$
mat(delim: "[", 1, 0, 0; 1, 1, 0; 1, 1, 1)
$$

The causal mask sets blocked scores to $-infinity$ before softmax. Since $exp(-infinity) = 0$, blocked positions receive zero weight. The allowed weights still sum to one if their scores are finite and at least one key is allowed.

A padding mask blocks padding positions rather than future positions. The two masks can apply together. Causal decoder self-attention can also coexist with cross-attention that reads the full source, if the source is already available.

### How many attention heads are used

#### Single-head attention

A single head computes one distribution over keys for each query. It uses that same distribution to mix every feature of the values. The result is one vector per query.

#### Multi-head attention

Multi-head attention uses several heads in parallel. Each head has its own learned query, key, and value projections. Each head computes its own weights and mixes its own projected values. Different heads can learn different patterns, but they do not have to specialize.

Let $h$ be the number of heads and $vb(Z)_r$ be the output matrix from head $r$. Concatenate the head outputs along the feature dimension, then apply the learned output projection $vb(W)_"out"$:

$$
vb(Y) := (vb(Z)_1 parallel dots parallel vb(Z)_h) vb(W)_"out"
$$

Concatenation combines features at each query position. It does not add query positions. The output projection mixes features from different heads.

## Interpretation

### Putting the choices together

Source, scoring, visibility, and head count answer separate questions about an attention layer. For example, *causal* says which positions are visible. It does not tell you how scores are computed or how many heads the layer uses.

| **Example**                                 | **Source of queries and keys**      | **Score**          | **Visible keys**              | **Heads** |
| ------------------------------------------- | ----------------------------------- | ------------------ | ----------------------------- | --------- |
| Bahdanau recurrent decoder                  | Cross-attention: decoder to encoder | Additive           | Full source                   | Single    |
| Original Transformer encoder                | Self-attention                      | Scaled dot product | Full input                    | Multiple  |
| Original Transformer decoder self-attention | Self-attention                      | Scaled dot product | Current and earlier positions | Multiple  |

The recurrent decoder still advances one step at a time. Attention gives it direct access to any allowed encoder state. In a Transformer, attention itself mixes information between allowed positions. It can compute outputs for all positions in parallel during training when their inputs are known, even with a causal mask. Autoregressive generation still produces tokens one step at a time.

# 03. References

- [Bahdanau, Cho, and Bengio, *Neural Machine Translation by Jointly Learning to Align and Translate*, §§3.1 and A.1.2](https://arxiv.org/abs/1409.0473) — additive scoring and recurrent encoder–decoder attention.
- [Luong, Pham, and Manning, *Effective Approaches to Attention-based Neural Machine Translation*, §3.1](https://aclanthology.org/D15-1166/) — dot, general, and concat scoring.
- [Vaswani et al., *Attention Is All You Need*, §3.2](https://arxiv.org/abs/1706.03762) — scaled dot-product attention, causal masking, and multiple heads.
- [[Transformer Block]] — attention in the wider Transformer architecture.
