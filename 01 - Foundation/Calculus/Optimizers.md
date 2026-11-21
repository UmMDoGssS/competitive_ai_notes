---
tags: [Theory]
---

# 01. Overview

Optimizers update model parameters from gradients. Learning-rate schedules control the update scale during training.
See [[05 - Deep Neural Nets/Loss & Optimizers/Optimizers|Optimizers — practical guide]] for PyTorch examples and settings.

# 02. Theory

## Definition

See [[Optimization Basics]] for minima and stochastic gradients, and [[Derivatives & Gradients]] for gradient computation.
View parameters $vb(Theta)$ and gradient buffers as flattened arrays. Let $cal(L)_i$ be example $i$'s loss among $n$ training examples.
At update $t >= 1$, use a nonempty batch $cal(B)_t subset.eq {1, dots, n}$:
$$
cal(L)(vb(Theta)) &:= 1/n sum_(i=1)^n cal(L)_i(vb(Theta)) \
vb(g)_t &:= 1/abs(cal(B)_t) sum_(i in cal(B)_t) grad cal(L)_i(vb(Theta)_(t-1))
$$
Here $eta_t >= 0$ is the learning rate. A zero rate pauses parameter updates.

### Gradient optimizers

#### Gradient descent, SGD, and mini-batch SGD

All three use the same update:
$$
vb(Theta)_t <- vb(Theta)_(t-1) - eta_t vb(g)_t
$$

| Method                            | Examples per update           |
| --------------------------------- | ----------------------------- |
| Full-batch gradient descent       | All $n$                       |
| Stochastic gradient descent (SGD) | One                           |
| Mini-batch SGD                    | More than one, fewer than $n$ |

“SGD” often includes mini-batches.

#### Momentum

Start with a zero buffer. For $0 <= mu < 1$:
$$
vb(u)_t &<- mu vb(u)_(t-1) + vb(g)_t \
vb(Theta)_t &<- vb(Theta)_(t-1) - eta_t vb(u)_t
$$
Momentum retains previous gradient directions. These equations omit weight decay and dampening.
Nesterov momentum adds a look-ahead correction to the update direction.

#### Adam

Adam combines moving averages of gradients and squared gradients with coordinate-wise scaling.
Let $vb(m)_t$ and $vb(v)_t$ be flattened first- and second-moment buffers. Initialize both buffers to zero.
Here $t$ selects the update, and $j$ selects a scalar parameter, gradient, or moment coordinate.
For $0 <= beta_1, beta_2 < 1$ and $epsilon > 0$:
$$
vb(m)_(t,j) &<- beta_1 vb(m)_(t-1,j) + (1-beta_1) vb(g)_(t,j) \
vb(v)_(t,j) &<- beta_2 vb(v)_(t-1,j) + (1-beta_2) vb(g)_(t,j)^2 \
hat(vb(m))_(t,j) &:= vb(m)_(t,j)/(1-beta_1^t) \
hat(vb(v))_(t,j) &:= vb(v)_(t,j)/(1-beta_2^t) \
vb(Theta)_(t,j) &<- vb(Theta)_(t-1,j) - eta_t frac(hat(vb(m))_(t,j), sqrt(hat(vb(v))_(t,j)) + epsilon)
$$
These equations omit weight decay and AMSGrad. The square, square root, and division act per coordinate.

#### AdamW

AdamW decouples weight decay from Adam's moment estimates. For $lambda >= 0$, replace Adam's parameter update with:
$$
vb(Theta)_(t,j) <- (1-eta_t lambda) vb(Theta)_(t-1,j) - eta_t frac(hat(vb(m))_(t,j), sqrt(hat(vb(v))_(t,j)) + epsilon)
$$
With ordinary Adam's coupled L2 penalty, $lambda vb(Theta)_(t-1,j)$ enters the gradient and therefore the moments. These are different regularizers.

### Learning-rate scheduling

In this section, let $t >= 0$ count completed schedule intervals and $eta_0 > 0$ be the base rate.
An interval can be an epoch or a parameter update. The optimizer uses $eta(t)$ during the next interval.
Without scheduling, the rate stays constant:
$$
eta(t) := eta_0
$$

#### Step decay

For an integer interval $s >= 1$ and decay factor $0 < gamma < 1$:
$$
eta(t) := eta_0 gamma^(display(floor(t/s)))
$$
The first reduction occurs after $s$ completed intervals.

#### Cosine decay

For an integer horizon $t_"max" >= 1$, $0 <= t <= t_"max"$, and $0 <= eta_"min" <= eta_0$:
$$
eta(t) := eta_"min" + (eta_0-eta_"min")/2 (1 + cos(pi t/t_"max"))
$$
The rate starts at $eta_0$ and reaches $eta_"min"$ at $t=t_"max"$. This decay does not include restarts.

#### Linear warmup followed by cosine decay

Let $w$ be an integer warmup length with $0 < w < t_"max"$, and let $0 < alpha <= 1$ be the initial rate fraction.
$$
eta(t) := cases(
  eta_0 (alpha + (1-alpha) t/w) quad &"if" 0 <= t < w,
  eta_"min" + display((eta_0-eta_"min")/2) (1 + cos(display(pi (t-w)/(t_"max"-w)))) quad &"if" w <= t <= t_"max",
)
$$
The rate starts at $alpha eta_0$, reaches $eta_0$ at $t=w$, then reaches $eta_"min"$ at $t=t_"max"$.

#### Reduce on plateau

Here $t >= 1$ counts validation checks. Start with $eta(0)=eta_0$ and establish the best metric at the first check.
Let $c_t$ count checks without sufficient improvement since the last improvement or reduction, before deciding the current rate change.
For integer patience $p >= 0$, decay factor $0 < gamma < 1$, and $0 <= eta_"min" <= eta_0$:
$$
eta(t) := cases(
  max(eta_"min", gamma eta(t-1)) quad &"if" c_t > p,
  eta(t-1) quad &"otherwise",
)
$$
Compare against the best metric using a chosen improvement threshold and minimization or maximization direction.
Reset the counter on sufficient improvement or after a reduction event. Thus a reduction requires $p+1$ consecutive non-improving checks.
This idealized rule omits cooldown and numerical tolerances.

# 03. References

- [[Optimization Basics]]
- [[Derivatives & Gradients]]
- [[05 - Deep Neural Nets/Loss & Optimizers/Optimizers|Optimizers — practical guide]]
- [PyTorch optimization and scheduler guide](https://docs.pytorch.org/docs/stable/optim.html).
- Scheduler formulas: [Step decay](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.StepLR.html), [cosine decay](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.CosineAnnealingLR.html), and [plateau reduction](https://docs.pytorch.org/docs/stable/generated/torch.optim.lr_scheduler.ReduceLROnPlateau.html).
