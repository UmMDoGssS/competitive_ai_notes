---
tags: [Method]
---

# 01. Overview
Categorical cross-entropy (CE) uses softmax for mutually exclusive classes. Binary cross-entropy (BCE) uses sigmoid for one binary outcome or for multiple labels that can occur together. A two-class problem can use either two CE logits or one BCE logit.

# 02. Theory

## Objectives
Train the model to match the target class distribution with CE. For a hard target, this means assigning high probability to the correct class. With BCE, train each output to predict its own binary outcome.

## Foundation
Let $cal(B)$ be a nonempty batch with size $abs(cal(B))$. Let $m$ be the number of classes for CE or the number of binary outputs for BCE. Assume $m >= 2$ for CE and $m >= 1$ for BCE.

Individual vectors are columns. A batch stores samples as rows, as in [[Vectors & Matrices]]. Sample index $i$ and output index $j$ start at one in the formulas. Use natural logarithms.

| Object       | Space                          | Meaning                      |
| ------------ | ------------------------------ | ---------------------------- |
| $vb(z)$      | $RR^m$                         | Logit vector                 |
| $vb(hat(y))$ | $(0, 1)^m$                     | Predicted probability vector |
| $vb(y)$      | $[0, 1]^m$                     | Target vector                |
| $vb(Z)$      | $RR^(abs(cal(B)) times m)$     | Logit batch                  |
| $vb(hat(Y))$ | $(0, 1)^(abs(cal(B)) times m)$ | Predicted probability batch  |
| $vb(Y)$      | $[0, 1]^(abs(cal(B)) times m)$ | Target batch                 |

A logit is a raw model score. For CE, apply softmax over the classes in each sample. The predicted probabilities and the target entries each sum to one per sample. For BCE, apply sigmoid to each logit. Neither the predicted probabilities nor the target entries must sum to one. See [[Sigmoid & Softmax]].

## Formula

### CE
For one sample and for a batch, respectively:
$$
cal(L)_"CE"(vb(z), vb(y)) &:= -sum_(j=1)^m vb(y)_j log(vb(hat(y))_j) \
cal(L)_"CE"(vb(Z), vb(Y)) &:= -1/abs(cal(B)) sum_(i=1)^abs(cal(B)) sum_(j=1)^m vb(Y)_(i,j) log(vb(hat(Y))_(i,j))
$$
For a hard target, the entry for the correct class $c$ is one and all other entries are zero. The sample loss reduces to $-log(vb(hat(y))_c)$.

Partial derivative with respect to each logit:
$$
pdv(cal(L)_"CE", vb(z)_j) &= vb(hat(y))_j - vb(y)_j \
pdv(cal(L)_"CE", vb(Z)_(i,j)) &= 1/abs(cal(B)) (vb(hat(Y))_(i,j) - vb(Y)_(i,j))
$$

### BCE
For one binary output, let $z$ be the logit and $y$ the target. The sigmoid $sigma$ gives the predicted probability $hat(y) := sigma(z)$ of the positive outcome. The loss term is:
$$
cal(L)_"BCE"(z, y) := -y log(hat(y)) - (1 - y) log(1 - hat(y))
$$
For one sample and for a batch, respectively:
$$
cal(L)_"BCE"(vb(z), vb(y)) &:= 1/m sum_(j=1)^m cal(L)_"binary"(vb(z)_j, vb(y)_j) \
cal(L)_"BCE"(vb(Z), vb(Y)) &:= 1/(abs(cal(B)) m) sum_(i=1)^abs(cal(B)) sum_(j=1)^m cal(L)_"binary"(vb(Z)_(i,j), vb(Y)_(i,j))
$$
Partial derivative with respect to each logit:
$$
pdv(cal(L)_"BCE", vb(z)_j) &= 1/m (vb(hat(y))_j - vb(y)_j) \
pdv(cal(L)_"BCE", vb(Z)_(i,j)) &= 1/(abs(cal(B)) m) (vb(hat(Y))_(i,j) - vb(Y)_(i,j))
$$

# 03. Practical

## Contracts
For batches with one row per sample, PyTorch expects floating-point logits:

| PyTorch loss           | Logit shape        | Target shape and type                                                                                   |
| ---------------------- | ------------------ | ------------------------------------------------------------------------------------------------------- |
| `nn.CrossEntropyLoss`  | $(abs(cal(B)), m)$ | Class indices: $(abs(cal(B)),)$, `torch.long`. Valid indices are `0` through `m - 1`.                   |
| `nn.CrossEntropyLoss`  | $(abs(cal(B)), m)$ | Class distributions: same shape as logits, floating point. Entries are in `[0, 1]` and rows sum to one. |
| `nn.BCEWithLogitsLoss` | $(abs(cal(B)), m)$ | Binary targets: same shape as logits, floating point. Entries are in `[0, 1]`.                          |

## Example

```py
from math import log

import torch
from torch import nn

labels = torch.tensor([0, 1], dtype=torch.long)
ce_logits = torch.tensor([[0.0, log(3)], [0.0, 0.0]], requires_grad=True)
bce_logits = torch.tensor([[log(3)], [0.0]], requires_grad=True)

for name, criterion, logits, target in (
    ("CE", nn.CrossEntropyLoss(), ce_logits, labels),
    ("BCE", nn.BCEWithLogitsLoss(), bce_logits, labels[:, None].float()),
):
    loss = criterion(logits, target)
    (grad,) = torch.autograd.grad(loss, logits)
    print(f"{name}: {loss.item():.6f}, gradient: {grad.round(decimals=6).tolist()}")
```

Expected output:

```text
CE: 1.039721, gradient: [[-0.375, 0.375], [0.25, -0.25]]
BCE: 1.039721, gradient: [[0.375], [-0.25]]
```


## Limitations
- Pass raw logits to both criteria. Applying softmax or sigmoid first changes the loss. The criteria combine the probability transform with the loss for numerical stability.
- Check the range and row sums of CE probability targets. PyTorch does not validate these constraints.
- If the model emits one logit per mutually exclusive class, use CE to model one distribution. Separate BCE outputs do not enforce a single class choice.

## Parameters

### CE

| **Parameter**     | **Effect** | **PyTorch default** |
| ----------------- | ---------- | ------------------- |
| `reduction`       | `"mean"` averages sample losses. `"sum"` adds them. `"none"` keeps each sample loss for inspection or custom reduction. | `"mean"` |
| `weight`          | Sets one weight per class. Increase a class weight relative to the others to give that class more influence, for example when it is underrepresented. | `None` |
| `ignore_index`    | Excludes samples with this class-index target from the loss and mean. Use it for padding or unlabeled positions, not with probability targets. | `-100` |
| `label_smoothing` | Mixes each target with a uniform class distribution. The mixing amount must be in `[0, 1]`. This reduces the incentive for overconfident predictions and can improve generalization. | `0.0` |

### BCE

| **Parameter** | **Effect**                                                                                                                                                | **PyTorch default** |
| ------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------- |
| `reduction`   | `"mean"` averages the binary loss terms. `"sum"` adds them. `"none"` keeps each term for inspection, masking, or custom reduction.                        | `"mean"`            |
| `weight`      | Scales both the positive and negative parts of each loss term. Use it to give selected samples or outputs more or less influence.                         | `None`              |
| `pos_weight`  | Scales only the positive part of each loss term. A value above one makes missed positives more costly and can improve recall at the expense of precision. | `None`              |

# 04. References
- [[Vectors & Matrices]] and [[Derivatives & Gradients]]
- [[Sigmoid & Softmax]] and [[Entropy & KL Divergence]]
- [Müller et al. (2019), “When does label smoothing help?”](https://papers.neurips.cc/paper_files/paper/2019/hash/f1748d6b0fd9d439f71450117eba2725-Abstract.html)
- PyTorch API: [CrossEntropyLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.CrossEntropyLoss.html) and [BCEWithLogitsLoss](https://docs.pytorch.org/docs/stable/generated/torch.nn.BCEWithLogitsLoss.html)
