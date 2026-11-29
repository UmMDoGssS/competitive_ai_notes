---
tags: [Method]
---

# 01. Overview

Build future-prediction examples from ordered observations, then batch variable-length sequences with padding, packing, and masks.

# 02. Theory

## Foundation

A **sequence** is an ordered collection of steps. A **step** can be a sensor reading, an [[Audio Representation|audio frame]], or a [[Tokenization|token]]. A **sequence boundary** separates one series from another, such as the readings from one sensor and the readings from another. Adjacent steps do not have to be equally spaced in time. If the gaps matter, keep the timestamps or elapsed times.

### Forecast Origin, Lookback, and Horizon

The **forecast origin** is the time at which you make a prediction. The **lookback** is the history you include as input. The **horizon** is how far ahead you predict, measured in steps or elapsed time.

| **Prediction task**               | **Inputs and targets for the series `[5, 6, 8, 9]`**                                         |
| --------------------------------- | -------------------------------------------------------------------------------------------- |
| One step from one origin          | Use `[5, 6]` to predict `8`.                                                                 |
| Several steps from one origin     | Use `[5, 6]` to predict `[8, 9]`.                                                            |
| One step from each input position | Align inputs `[5, 6, 8]` with targets `[6, 8, 9]`. Each input position is a separate origin. |

For a multi-step forecast, predict the full horizon at once or feed each prediction back as input for the next step. With feedback, use the predicted value, not a future observation that is unavailable at the original origin.

### Causal Visibility

A forecast may use only information available at its origin. For next-step prediction, the observed value at position $i$ may help predict the value at $i + 1$. A **causal mask** can therefore allow input positions $j <= i$ and block positions $j > i$. The allowed positions form a lower triangle that includes the diagonal.

If all predictions share one origin after the history window, they can use the entire observed window. Forecasting alone does not require a triangular mask over that history. See [[Attention#Which positions can be attended to|causal masking in attention]] for one use of this rule.

# 03. Practical

## Contracts

Before batching, keep each history as a sequence of feature vectors with shape `(steps, features)`. Use the same feature count and data type across histories. Retain each history's length before padding. For packing, every length must be positive and count exactly the real steps at the start of its row.

| **Batch item**        | **Shape**                           | **Meaning**                                                      |
| --------------------- | ----------------------------------- | ---------------------------------------------------------------- |
| Padded histories      | `(batch, steps, features)`          | `steps` is the longest history in the batch.                     |
| Original lengths      | `(batch,)`                          | Number of real steps in each history.                            |
| Valid-step mask       | `(batch, steps)`                    | `True` marks a real input step, even if its value is zero.       |
| Fixed-horizon targets | `(batch, horizon, target_features)` | All target steps follow the same origin within each example.     |
| Next-step targets     | `(batch, steps, target_features)`   | Each valid input position aligns with the following observation. |

## Workflow

1. **Order each series.** Group observations by entity or recording. Preserve the source order or sort by the documented time field. Do not build a window across a sequence boundary.
2. **Choose the origin and align the targets.** Define the lookback and horizon before padding. For per-position next-step prediction, take `series[:-1]` as input and `series[1:]` as the target.
3. **Check the split and feature availability.** For a chronological holdout, set split boundaries by target time. Keep all targets in each window within the same split. Earlier observations can be context for a later split if they were available at the origin. A holiday calendar can be known in advance, but a later sensor reading cannot. A mask cannot remove future information already encoded in an input feature.
4. **Choose padding or packing.** Right-pad histories for a dense batch and keep their true lengths. Build the valid-step mask from the lengths, not the padding value. Use `pack_padded_sequence` only if the next operation accepts a `PackedSequence`. Pass the lengths on the CPU if they are a tensor. Use `enforce_sorted=False` when the batch is not sorted by decreasing length.
5. **Keep input visibility and target validity separate.** A padding mask identifies artificial input steps. A causal mask limits which positions a prediction can use. For per-step outputs, exclude padded target rows separately. Check the receiving API's Boolean convention before passing a mask.

## Example

### Build Padding and Causal Masks

Batch two numeric series, `[0, 12, 14]` and `[5, 6, 8, 9]`, for next-step prediction. Keep the batch as a dense tensor. The first zero is a real measurement. Right-padding adds a second zero to its input row.

| **Series** | **Padded input** | **Padded target** | **True length** |
| ------ | ------------ | ------------- | ----------- |
| Short | `[0, 12, 0]` | `[12, 14, 0]` | 2 |
| Long | `[5, 6, 8]` | `[6, 8, 9]` | 3 |

```python
import torch
from torch.nn.utils.rnn import pad_sequence

series = [
    torch.tensor([[0.0], [12.0], [14.0]]),
    torch.tensor([[5.0], [6.0], [8.0], [9.0]]),
]
histories = [s[:-1] for s in series]
targets = [s[1:] for s in series]
lengths = torch.tensor([len(x) for x in histories], device="cpu")

x = pad_sequence(histories, batch_first=True, padding_side="right")
y = pad_sequence(targets, batch_first=True, padding_side="right")
assert x.shape == y.shape == (2, 3, 1)
assert x.squeeze(-1).tolist() == [[0.0, 12.0, 0.0], [5.0, 6.0, 8.0]]
assert y.squeeze(-1).tolist() == [[12.0, 14.0, 0.0], [6.0, 8.0, 9.0]]

# True means a real step. The value of the step does not matter.
positions = torch.arange(x.size(1))
valid = positions[None, :] < lengths[:, None]
assert x[0, 0, 0] == x[0, 2, 0] == 0
assert valid.tolist() == [[True, True, False], [True, True, True]]

# Rows are prediction positions. Columns are input positions.
# True means the prediction may use that input.
causal = positions[None, :] <= positions[:, None]
allowed = causal[None, :, :] & valid[:, None, :]
assert not allowed[0, :, 2].any()  # The short series has no third input.
assert allowed[1, 1].tolist() == [True, True, False]
# In this next-step batch, the valid target rows match the valid input rows.
assert y[valid].shape == (5, 1)
```

The visibility mask has shape `(batch, prediction_steps, input_steps)` and uses `True` for allowed inputs. It blocks future input positions and padded columns. It does not make the padded prediction row meaningful. Use `valid` to select the five real target rows in this example.

### Pack and Unpack a Padded Batch

Pack the same histories without creating a mask. Packing uses the original lengths to omit padded steps. It does not enforce causality. Keep the shorter history first to check that unpacking restores the original order.

```python
import torch
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

histories = [
    torch.tensor([[0.0], [12.0]]),
    torch.tensor([[5.0], [6.0], [8.0]]),
]
lengths = torch.tensor([len(history) for history in histories], device="cpu")
x = pad_sequence(histories, batch_first=True, padding_side="right")

packed = pack_padded_sequence(
    x, lengths, batch_first=True, enforce_sorted=False
)
assert packed.batch_sizes.tolist() == [2, 2, 1]
assert packed.data.shape == (5, 1)

restored, restored_lengths = pad_packed_sequence(packed, batch_first=True)
assert torch.equal(restored, x)
assert torch.equal(restored_lengths, lengths)
```

The packed batch contains five real input steps, grouped by time position. Its `batch_sizes` counts how many sequences still have a step at each position. Unpacking restores the dense layout and the original batch order.

# 04. References

- [Forecasting: Principles and Practice, 3rd ed.: Time series cross-validation](https://otexts.com/fpp3/tscv.html)
- [PyTorch 2.9: `pad_sequence`](https://docs.pytorch.org/docs/2.9/generated/torch.nn.utils.rnn.pad_sequence.html)
- [PyTorch 2.9: `pack_padded_sequence`](https://docs.pytorch.org/docs/2.9/generated/torch.nn.utils.rnn.pack_padded_sequence.html)
- [PyTorch 2.9: `pad_packed_sequence`](https://docs.pytorch.org/docs/2.9/generated/torch.nn.utils.rnn.pad_packed_sequence.html)
