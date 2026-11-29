---
id: chang2022object
title: "Object Representations as Fixed Points: Training Iterative Refinement Algorithms with Implicit Differentiation"
authors: [Michael Chang, Thomas L. Griffiths, Sergey Levine]
year: 2022
venue: NeurIPS 2022 conference
url: https://arxiv.org/abs/2207.00787
arxiv: 2207.00787
doi:
pdf_sha256: af85c370f9cf447ca0100b1e755a8de6915515622c9ffe0dbba989e2a8c9f122
tags: [slot-attention, implicit-differentiation, training-stability, slate, fixed-point]
area: object-centric
area2:
status: read
read: 2026-11-29
---

# Object Representations as Fixed Points: Training Iterative Refinement Algorithms with Implicit Differentiation

## TL;DR

Trains slot attention as a fixed point with a first-order Neumann implicit gradient (one extra
differentiable step on the detached slots). On SLATE: better FID and MSE on 3 datasets, no need
for gradient clipping or warmup, insensitive to iteration count; BPTT's Jacobian norm explodes.

## Problem

Slot attention (and similar iterative refinement for latent sets) is trained by backpropagating
through the unrolled iterations, which is reported to be unstable: the Jacobian spectral norm of the
update grows, and training needs gradient clipping, learning-rate warmup and decay, and a tuned
number of iterations (Sec. 1, p. 2). Refinement is used to break the symmetry among equally
plausible set explanations through the randomness of the initial guess rather than through learned
weights (Sec. 1, p. 1).

## Method

- Implicit function theorem gradient at a fixed point z* (Eq. 1, Sec. 3, p. 3); the inverse-Jacobian
  term can be solved as a linear system (Eq. 2) or by a Neumann series (Eq. 3); the first-order term
  (T=1) is one application of f at z* (Sec. 3, p. 4).
- Motivation: slot attention resembles EM; slots are optimised per image, assignments per pixel
  (Sec. 4.1, p. 4). The paper has no theory that slot attention converges or optimises an ELBO; it
  observes small forward relative residuals empirically (Sec. 4.2, Fig. 3a, p. 4, p. 6).
- Implicit slot attention: iterate slot attention for n steps without a gradient tape, then
  apply one more step to the detached slots (`slots = step(slots.detach(), k, v)`) and backpropagate
  only through that step (Sec. 4.3, Fig. 2, p. 5). Backward time and space are O(1) in n, versus O(n)
  (Table 1, p. 5).
- Test bed: SLATE (dVAE tokens, learned position encoding, slot attention, Image-GPT decoder with
  cross-entropy on tokens) with the official SLATE and DEQ code, ShapeStacks hyperparameters,
  A100 (Sec. 5.1, p. 5-6). Datasets: CLEVR-Mirror, ShapeStacks, COCO-2017; 64x64 and 96x96 images.
- Solver variants IB, BB, IN, BN (forward iteration or Broyden; gradient by Broyden or Neumann)
  (Table 2, Sec. 5.2, p. 6); IN is the one named implicit slot attention (Sec. 5.3, p. 7).

## Assumptions

- A1: The slot-attention forward iteration approaches a fixed point (small relative residual); not
  proved (Sec. 4.2, Fig. 3a, p. 4, p. 6).
- A2: The decoder is a discrete-token Image-GPT (SLATE) for the main results; the spatial broadcast
  decoder is checked only qualitatively (Sec. 5.1, p. 5, Sec. 5.6, p. 10).
- A3: Static images from synthetic or simple-scene datasets (CLEVR-Mirror, ShapeStacks) plus COCO;
  resolution 64x64 or 96x96 (Sec. 5.1, p. 5).
- A4: Slots start from independent randomly initialised guesses (Sec. 1, p. 1, Sec. 3, p. 3); how
  they are produced (shared Gaussian or per-slot parameters) is not discussed (reader's inference).
- A5: Property-prediction and segmentation results use Locatello et al.'s own CLEVR setup (released
  code, 3 iterations; supervised set prediction for Fig. 7, spatial broadcast decoder for Fig. 8)
  (Sec. 5.5, p. 9, Sec. 5.6, p. 10).

## Claims

- C1: The forward relative residual of slot attention, ||f(z,x)-z|| / ||f(z,x)||, is small throughout
  training, so it can be treated as a fixed-point operation [A1, A2, A3] (Fig. 3a, p. 6, Sec. 4.2, p. 4)
- C2: Three of four implicit-differentiation variants (BB, IN, BN) reach about 10x lower training
  cross-entropy than vanilla slot attention on 64x64 CLEVR-Mirror (vanilla plateaus near 130, 7
  iterations, Broyden max 7), with similar curves; IB is less stable [A2, A3] (Fig. 3b, Sec. 5.2, p. 6)
- C3: Implicit SLATE has lower FID and MSE than vanilla SLATE on all 3 datasets after 250k steps:
  CLEVR 22.19 vs 25.89 FID, 10.66 vs 67.04 MSE; COCO 127.79 vs 147.48, 1659.15 vs 1821.75;
  ShapeStacks 34.2 vs 34.76, 108.67 vs 312.14; final evaluation used 2 seeds and the table has no
  error bars, so the small ShapeStacks FID gap carries no uncertainty estimate [A2, A3] (Table 3, p. 7, Sec. 5.3, p. 8)
- C4: Without gradient clipping, the vanilla model's Jacobian norm explodes and its masks become
  degenerate; implicit slot attention keeps a flat norm and coherent masks
  [A2, A3] (Fig. 5, p. 8, Fig. 6a, p. 8, Fig. 12, p. 19, Fig. 13, p. 20, Sec. 5.4, p. 9)
- C5: Removing learning-rate warmup consistently destabilises vanilla but only affects the implicit
  model on 1 of 3 seeds; learning-rate decay keeps the Jacobian norm from exploding but
  hurts optimization for both models [A2, A3] (Fig. 5, p. 8, Sec. 5.4, p. 9)
- C6: Implicit slot attention is insensitive to the number of slot-attention iterations (1 to 11 tried),
  while vanilla trains worse with more iterations [A2, A3] (Fig. 6b, p. 8, Sec. 5.4, p. 9)
- C7: One iteration of vanilla slot attention trains stably but reconstructs about 2x worse (MSE) than
  implicit slot attention with 7 iterations on CLEVR; a single iteration also does not improve object
  property prediction [A2, A3, A5] (Fig. 6c, Fig. 7, Sec. 5.5, p. 9)
- C8: In the original Locatello et al. CLEVR setup (3 iterations), implicit differentiation improves
  supervised set property prediction (Fig. 7), and with the spatial broadcast decoder keeps similar
  segmentation masks (Fig. 8) [A5]
  (Fig. 7, Fig. 8, Sec. 5.5, Sec. 5.6, pp. 9-10)
- C9: A first-order Neumann approximation usually performs best; higher orders (3rd, 5th) are not
  better, and most orders still beat vanilla at the same iteration count (read off a plot, not
  tabulated) [A2, A3] (Fig. 11, p. 18)
- C10: Implicit slot attention has a stronger dependence among slots than vanilla: deleting slots
  one at a time gives cleaner compositions for vanilla with 1-3 slots left; attention masks of implicit
  SLATE look more smeared (e.g. attending to shadows); the cause is open [A2, A3] (Fig. 9, p. 16, Fig. 10, p. 17)
- C11: On COCO both variants reconstruct poorly and masks follow image patches rather than coherent
  objects [A2, A3] (Sec. 5.3, p. 8, Fig. 4, p. 7)
- C12: Backward time and space of implicit slot attention are O(1) in the number of iterations n
  (vanilla O(n)); forward time O(n) for both and forward space O(1) vs O(n), at one extra line of code
  [] (Abstract, p. 1, Table 1, Fig. 2, p. 5)
- C13: Validation loss in training is much lower for implicit than vanilla SLATE on the three datasets
  (the validation curves shown in Fig. 5, p. 8 are for the ablation setup only)
  [A2, A3] (Sec. 1, p. 2)

## Implementation notes

- Backward trick: run T iterations under no-grad, detach slots, then one more differentiable step
  with keys and values still attached (source: Fig. 2, p. 5).
- Training setup: SLATE ShapeStacks hyperparameters of Singh et al. Table 6, A100, 250k steps for the
  metrics, image 96x96 for CLEVR-Mirror, ShapeStacks and COCO, 64x64 for the solver comparison
  (source: Sec. 5.1, p. 6, Sec. 5.3, p. 7).
- Baseline iteration count 7 for SLATE; Locatello setup 3 (source: Sec. 5.2, p. 6, Sec. 5.5, p. 9).
- Seeds: 4 in Fig. 3, 3 in Sec. 5.4 ablations ("1 of 3 seeds"), 2 for Table 3's final evaluation
  (source: Sec. 5.3, p. 8).
- Slot initialisation is not given; the official SLATE code is at https://github.com/singhgautam/slate
  (source: footnote 2, p. 6, not read).

## Limitations / open questions

- No convergence or optimality theory for slot attention as a fixed-point or EM procedure (Sec. 4.2, p. 4).
- Attention-mask and slot-dependence differences between implicit and vanilla SLATE are unexplained
  (App. A, pp. 16-17); the objective still underspecifies what a good decomposition is.
- COCO remains poor for both methods (Sec. 5.3, p. 8).
- Open question: all evidence is on SLATE (and one set-prediction setup), static images, small
  scenes (about 12 slots in Fig. 9); nothing on many slots (K above 100) or video, and nothing here
  tests a slot state that fails to leave its symmetric initialisation. The stability claims concern
  exploding gradients, not symmetric collapse.
- Open question: the symmetry-breaking story rests on random z0; for a learned deterministic per-slot
  init the paper says nothing (Sec. 1, p. 1).

## Related

- extends [[locatello2020slot]]: reformulates its slot-attention training (unrolled BPTT) with an implicit gradient.
- related [[seitzer2023bridging]]: DINOSAUR, slot attention on frozen self-supervised features.
- related [[kipf2022conditional]]: video slot attention with conditioned initial slots; cited among refinement-based object-centric methods (Sec. 1, p. 1).
- related [[fan2024adaptive]]: adaptive slot count built on slot attention.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
