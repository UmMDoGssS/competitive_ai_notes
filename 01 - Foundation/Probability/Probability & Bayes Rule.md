---
tags: [Theory]
---

# 01. Overview

Rules for combining probabilities, conditioning on evidence, and reversing conditional probabilities.

# 02. Theory

## Definition

Let $P$ be a probability measure on sample space $cal(Omega)$, with events $cal(A)$ and $cal(B)$. A superscript $c$ denotes an event's complement.
$$
0 &<= P(cal(A)) <= 1 \
P(cal(Omega)) &= 1 \
P(cal(A)^c) &= 1 - P(cal(A))
$$

## Properties

### Joint and conditional probability

For $P(cal(B)) > 0$:
$$
P(cal(A) | cal(B)) := frac(P(cal(A) inter cal(B)), P(cal(B)))
$$
$$
P(cal(A) inter cal(B)) = P(cal(A) | cal(B)) P(cal(B))
$$
The joint probability describes both events occurring. Conditioning restricts attention to outcomes where the conditioning event occurs.
$$
P(cal(A) union cal(B)) = P(cal(A)) + P(cal(B)) - P(cal(A) inter cal(B))
$$

### Marginalization and Bayes' rule

Let $cal(E)_1, dots, cal(E)_k$ partition the sample space into disjoint events with positive probabilities. Then:
$$
P(cal(B)) = sum_(i=1)^k P(cal(B) | cal(E)_i) P(cal(E)_i)
$$
For $P(cal(A)), P(cal(B)) > 0$:
$$
P(cal(A) | cal(B)) = frac(P(cal(B) | cal(A)) P(cal(A)), P(cal(B)))
$$
The prior $P(cal(A))$ becomes the posterior $P(cal(A) | cal(B))$ after observing $cal(B)$. Reversing the condition requires the prior and normalization.

### Independence

Events are independent when:
$$
P(cal(A) inter cal(B)) = P(cal(A)) P(cal(B))
$$
Given $P(cal(B)) > 0$, this is equivalent to:
$$
P(cal(A) | cal(B)) = P(cal(A))
$$
Conditional independence given event $cal(C)$, with $P(cal(C)) > 0$, means:
$$
P(cal(A) inter cal(B) | cal(C)) = P(cal(A) | cal(C)) P(cal(B) | cal(C))
$$
Independence does not imply conditional independence, or the reverse. Disjointness is not independence.

## Example

Let $cal(A)$ mean a condition is present and $cal(B)$ mean a positive test. Suppose:
$$
P(cal(A)) &= 0.01 \
P(cal(B) | cal(A)) &= 0.99 \
P(cal(B) | cal(A)^c) &= 0.05
$$
$$
P(cal(A) | cal(B)) = frac(0.99 times 0.01, 0.99 times 0.01 + 0.05 times 0.99) = 1/6 approx 0.167
$$
High sensitivity does not remove the effect of a low base rate.

# 03. References

- [Goodfellow, Bengio, and Courville, *Deep Learning*, §§3.1–3.8](https://www.deeplearningbook.org/contents/prob.html).
