---
tags: [Theory]
---

# 01. Overview
Rules for combining probabilities, conditioning on evidence, and reversing conditional probabilities.

# 02. Theory

## Definition
Let $p$ be a probability measure on sample space $cal(Omega)$, with events $cal(A)$ and $cal(B)$. A superscript $c$ denotes an event's complement.
$$
0 &<= p(cal(A)) <= 1 \
p(cal(Omega)) &= 1 \
p(cal(A)^c) &= 1 - p(cal(A))
$$

## Properties

### Joint and conditional probability
For $p(cal(B)) > 0$:
$$
p(cal(A) | cal(B)) := frac(p(cal(A) inter cal(B)), p(cal(B)))
$$
$$
p(cal(A) inter cal(B)) = p(cal(A) | cal(B)) p(cal(B))
$$
The joint probability describes both events occurring. Conditioning restricts attention to outcomes where the conditioning event occurs.
$$
p(cal(A) union cal(B)) = p(cal(A)) + p(cal(B)) - p(cal(A) inter cal(B))
$$

### Marginalization and Bayes' rule
Let $cal(E)_1, dots, cal(E)_k$ partition the sample space into disjoint events with positive probabilities. Then:
$$
p(cal(B)) = sum_(i=1)^k p(cal(B) | cal(E)_i) p(cal(E)_i)
$$
For $p(cal(A)), p(cal(B)) > 0$:
$$
p(cal(A) | cal(B)) = frac(p(cal(B) | cal(A)) p(cal(A)), p(cal(B)))
$$
The prior $p(cal(A))$ becomes the posterior $p(cal(A) | cal(B))$ after observing $cal(B)$. Reversing the condition requires the prior and normalization.

### Independence
Events are independent when:
$$
p(cal(A) inter cal(B)) = p(cal(A)) p(cal(B))
$$
Given $p(cal(B)) > 0$, this is equivalent to:
$$
p(cal(A) | cal(B)) = p(cal(A))
$$
Conditional independence given event $cal(C)$, with $p(cal(C)) > 0$, means:
$$
p(cal(A) inter cal(B) | cal(C)) = p(cal(A) | cal(C)) p(cal(B) | cal(C))
$$
Independence does not imply conditional independence, or the reverse. Disjointness is not independence.

## Example
Let $cal(A)$ mean a condition is present and $cal(B)$ mean a positive test. Suppose:
$$
p(cal(A)) &= 0.01 \
p(cal(B) | cal(A)) &= 0.99 \
p(cal(B) | cal(A)^c) &= 0.05
$$
$$
p(cal(A) | cal(B)) = frac(0.99 times 0.01, 0.99 times 0.01 + 0.05 times 0.99) = 1/6 approx 0.167
$$
High sensitivity does not remove the effect of a low base rate.

# 03. References
- [Goodfellow, Bengio, and Courville, *Deep Learning*, §§3.1–3.8](https://www.deeplearningbook.org/contents/prob.html).
