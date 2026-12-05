---
id: pascanu2013difficulty
title: On the difficulty of training Recurrent Neural Networks
authors: [Razvan Pascanu, Tomas Mikolov, Yoshua Bengio]
year: 2013
venue: ICML 2013 conference paper
url: https://arxiv.org/abs/1211.5063
arxiv: 1211.5063
doi:
pdf_sha256: cc8692b8d9d4ef8c8a377e0a894832a92186007792fce4f7e313925ea20f6cd5
tags: [recurrent-network, vanishing-gradient, exploding-gradient, gradient-clipping, optimization]
area: memory
area2:
status: read
read: 2026-12-05
---

# On the difficulty of training Recurrent Neural Networks

<!-- Copy read: arXiv v2 (12 pages: 9 of paper and references, then supplementary analysis and
experimental setup on pp. 10-12). Licence: arXiv's non-exclusive distribution licence (abstract
page); the note paraphrases and copies no figures. The ICML 2013 venue is not printed in this copy;
it is from the task brief, and Chung et al.'s reference list (arXiv 1412.3555, p. 9) cites the paper
as ICML'13. -->

## TL;DR

Explains exploding and vanishing gradients in plain RNNs (Jacobian products, attractors, cliffs in
the loss) and proposes rescaling the gradient when its norm passes a threshold, plus a regulariser
against vanishing. Clipping alone fails past 20 steps on temporal order; with both, 200 steps solve.

## Problem

A plain RNN updates its state as x_t = W_rec σ(x_{t-1}) + W_in u_t + b (Eq. 2, p. 1), the same
weights at every step. Backpropagation through time unrolls this into a very deep network; the
gradient is a sum of "temporal contributions", each carrying error from step t back to step k through
a product of t − k Jacobians W_rec^T diag(σ'(x_{i-1})) (Eq. 3-5, p. 2). Like a long product of
numbers, it shrinks to zero (vanishing: distant events cannot be learned) or blows up (exploding:
the gradient norm jumps) (Sec. 2, p. 2). Transformer readers: attention connects any two positions
directly, whereas here every dependency passes through every intermediate step.

## Method

- Spectral conditions. λ1 is the largest absolute eigenvalue of W_rec, γ the bound on σ' (1 for tanh,
  1/4 for sigmoid) (Sec. 2.1, pp. 2-3).
- Dynamical-systems view: the state settles into attractors; gradients can explode when a parameter
  change moves the state across a boundary between basins of attraction, with inputs folded in as
  time-varying maps (Sec. 2.2, Fig. 3-5, pp. 3-4).
- Geometric view: in a one-unit RNN the loss has steep walls. If curvature explodes along the same
  direction as the gradient, one SGD step at a wall throws the parameters far away; shortening the
  step keeps them in the smooth region (a hypothesis) (Sec. 2.3, Fig. 6, pp. 4-5).
- Gradient norm clipping: if ‖g‖ ≥ threshold, set g ← (threshold / ‖g‖) g. The direction is kept;
  only the length changes (Alg. 1, Sec. 3.2, p. 6). It differs from Mikolov's earlier element-wise
  clipping (Sec. 3.1, p. 6).
- Vanishing-gradient regulariser: penalise, per step, how far the back-propagated error's norm
  changes through one Jacobian: Ω = Σ_k (‖(∂E/∂x_{k+1}) (∂x_{k+1}/∂x_k)‖ / ‖∂E/∂x_{k+1}‖ − 1)²
  (Eq. 9, p. 7). Only its "immediate" derivative w.r.t. W_rec is used, treating states and error
  signals as constants (Eq. 10, p. 7). It preserves norm only along the current error direction, is a
  soft constraint, and can itself push towards exploding gradients, so it is used with clipping
  (Sec. 3.3, p. 7).
- Methods compared: SGD, SGD+C (clipping), SGD+CR (clipping and regulariser) (Sec. 4.1.1, p. 7).
- Where gated cells fit: the paper describes LSTM ([[hochreiter1997long]]) as a structural fix for
  vanishing gradients that does not explicitly address exploding ones (Sec. 3.1, p. 6). Its own
  experiments use plain tanh or sigmoid RNNs, not LSTM (pp. 10-12).

## Assumptions

- A1: A plain RNN with one state vector, x_t = W_rec σ(x_{t-1}) + W_in u_t + b (Sec. 1.1, Eq. 2, p. 1)
- A2: The derivative of σ is bounded in absolute value by γ (Sec. 2.1, p. 2)
- A3: Training by backpropagation through time with stochastic gradient descent (Sec. 1.1, Sec. 4.1.1,
  p. 1, p. 7)
- A4: The loss has a wide smooth region next to each high-curvature wall, and curvature explodes along
  the same direction as the gradient (a stated assumption and hypothesis) (Sec. 2.3, p. 5)
- A5: Hyper-parameters are chosen per task by grid search on a validation set, including the clipping
  threshold and regularisation factor (p. 11)
- A6: Synthetic tasks with one-hot or scalar inputs where a few marked positions must be remembered
  (p. 11)
- A7: Natural tasks are polyphonic music and character-level language modelling with RNNs of 300-500
  units trained on 200-step sequences (p. 12)

## Claims

- C1: For a linear RNN, λ1 < 1 is sufficient for long-term gradient components to vanish and λ1 > 1
  is necessary for gradients to explode [A1] (Sec. 2.1, p. 2, p. 10)
- C2: With bounded σ', the paper states λ1 < 1/γ is sufficient for vanishing and so λ1 > 1/γ
  necessary for exploding (γ = 1 tanh, 1/4 sigmoid); long-term terms then decay exponentially in
  t − k (see Limitations on the proof) [A1, A2] (Sec. 2.1, Eq. 6-7, pp. 2-3)
- C3: Crossing a boundary between basins of attraction is sufficient for gradients to explode;
  crossing a bifurcation is neither necessary nor sufficient [A1] (Sec. 2.2, pp. 3-4)
- C4: Hypothesis: when gradients explode, curvature along the same direction explodes too, forming a
  wall in the loss, so clipping the step length can suffice without second-order methods
  [A1, A3, A4] (Sec. 2.3, pp. 4-5)
- C5: An L1 or L2 penalty on W_rec can prevent explosion but confines the model to a single point
  attractor, where stored information dies out exponentially, so no long-term memory [A1]
  (Sec. 3.1, p. 5)
- C6: Training is not very sensitive to the clipping threshold for a given task and model size, and
  works even with rather small thresholds; a heuristic is to look at average gradient norms (no
  numbers given) [A1, A3] (Sec. 3.2, p. 6)
- C7: On temporal order, neither SGD nor SGD+C solves sequences longer than 20 steps
  [A1, A3, A5, A6] (Sec. 4.1.1, Fig. 7, pp. 7-8)
- C8: SGD+CR solves temporal order with 100% success for sequences up to 200 steps
  [A1, A3, A5, A6] (Sec. 4.1.1, Fig. 7, p. 8)
- C9: One model trained on lengths 50-200 (temporal order) generalises to sequences about twice as
  long as in training (up to 400 steps) [A1, A3, A5, A6] (Sec. 4.1.1, p. 8, p. 11)
- C10: SGD+CR also solves addition, multiplication, 3-bit temporal order and both noiseless
  memorisation variants (100% success; one model for lengths up to 200 except memorisation, one per
  length 50-200); random permutation succeeded in only 1 of 8 runs [A1, A3, A5, A6]
  (Sec. 4.1.2, p. 8, pp. 11-12)
- C11: On addition, one 50-unit tanh model for lengths 50-200 reaches 100% success and keeps error
  under 1% up to 400 steps [A1, A3, A5, A6] (p. 11)
- C12: Music, test negative log-likelihood per step for SGD / SGD+C / SGD+CR: Piano-midi.de 7.56 /
  7.53 / 7.46; Nottingham 3.80 / 3.48 / 3.46; MuseData 7.11 / 7.00 / 6.99 [A1, A3, A5, A7]
  (Table 1, p. 8)
- C13: The authors report SGD+CR as a statistically significant improvement on the best published RNN
  results on the music datasets, except MuseData where it equals them (no test or error bars shown)
  [A1, A3, A5, A7] (Sec. 4.2, p. 8)
- C14: Penn Treebank characters, test bits per character for SGD / SGD+C / SGD+CR: next character
  1.50 / 1.42 / 1.41; 5th character ahead N/A / 3.89 / 3.74 [A1, A3, A5, A7] (Table 2, p. 8)
- C15: Clipping fixes an optimisation problem and does not act as a regulariser, since training and
  test error both improve [A1, A3, A5, A7] (Sec. 4.2, p. 8)

## Implementation notes

- Addition: 50 tanh units, learning rate 0.01, α = 0.5, clipping threshold 6, weights N(0, 0.1²);
  success is at most 1% errors on 10000 test samples, an error being ≥ 0.04 (source: p. 11).
- Temporal order: 50 units, learning rate 0.001, α = 2, threshold 6; random permutation and 3-bit
  order use 100 units (source: p. 11, p. 12).
- Music: sigmoid units, 200-step sequences, threshold 8 on the gradient averaged over the sequence;
  300 units (400 for MuseData); learning rate 1.0 (0.5 MuseData), halved when error rises; α decays
  as 1/(2t) per epoch (1/t from 0.1 for MuseData) (source: p. 12).
- Language: 500 sigmoid units, no biases, 200-step sequences with the state carried over, threshold
  45 on the gradient of the cost summed over the sequence (music uses the mean, so the two thresholds
  are not comparable); learning rates 0.001-0.1 and α 0.01 or 0.05 by task (source: p. 12).
- Which norm: the global norm of the whole gradient ∂E/∂θ (source: Alg. 1, p. 6).

## Limitations / open questions

- Reader's observation on C2: the proof bounds the Jacobian by ‖W_rec‖ · ‖diag σ'‖ (Eq. 6, p. 3), so
  it needs the matrix 2-norm (largest singular value) below 1/γ. A largest eigenvalue below 1/γ does
  not give that for a non-normal matrix. The linear case in the supplement assumes W_rec is
  diagonalisable (p. 10).
- The regulariser is soft and one-directional, and does not guarantee that error norm is preserved
  (Sec. 3.3, p. 7).
- The clipping threshold is an extra hyper-parameter (Sec. 3.2, p. 6).
- Teacher forcing, Hessian-free optimisation and echo state networks are discussed, not run
  (Sec. 3.1, pp. 5-6).
- Fig. 7 does not state how many runs each success rate averages (p. 8); Table 2 gives no reason for
  the N/A of plain SGD (p. 8).
- No gated architecture is compared, so the paper does not say whether clipping plus LSTM or GRU
  would beat SGD+CR (reader's open question).

## Related

- related [[hochreiter1997long]]: LSTM's constant error path is the structural answer to vanishing
  gradients; this paper reuses its synthetic tasks (Sec. 4.1, p. 7).
- related [[vaswani2017attention]]: attention avoids the long Jacobian chain analysed here.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
