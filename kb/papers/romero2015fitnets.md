---
id: romero2015fitnets
title: "FitNets: Hints for Thin Deep Nets"
authors: [Adriana Romero, Nicolas Ballas, Samira Ebrahimi Kahou, Antoine Chassang, Carlo Gatta, Yoshua Bengio]
year: 2015
venue: ICLR 2015 conference paper
url: https://arxiv.org/abs/1412.6550
arxiv: 1412.6550
doi:
pdf_sha256: 584ff258c88dd5b992b1df7977d856189840cdf89b0ff93331a69054f5f5f9c7
tags: [distillation, model-compression, hint-training, intermediate-features, convolutional-network, image-classification]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# FitNets: Hints for Thin Deep Nets

<!-- Copy read: arXiv v4 (2015-03-27), all 13 PDF pages including the supplement (pp. 11-13).
Licence: arXiv's non-exclusive distribution licence; the note paraphrases and copies no figures. -->

## TL;DR

Distils a wide, shallow teacher into a thinner, deeper student: a middle student layer first regresses
a middle teacher layer (a "hint"), then the whole net is trained with soft-target distillation.
CIFAR-10: 91.61% at ~2.5M params vs the teacher's 90.18% at ~9M; the smallest student is 13x faster.

## Problem

Wide, deep top-performing nets are slow and memory-hungry (Sec. 1, p. 1). Earlier compression
trained students that were as deep as the teacher or shallower and wider (Sec. 1, p. 1). Deep, thin nets are hard
to optimise, and the paper says plain knowledge distillation (KD) still suffers from this as depth
grows (Sec. 1, p. 2; Sec. 2.1, p. 3).

## Method

- **KD loss** (Eq. 1-2, p. 3): cross-entropy of the student's output with the true labels, plus λ times
  the cross-entropy between teacher and student softmaxes of the logits divided by a temperature τ.
- **Hint loss** (Eq. 3, p. 3): half the squared L2 distance between the teacher's hint layer output
  and r(guided student layer output). The regressor r exists because the teacher layer is wider; it
  uses the same non-linearity as the hint layer. Hint and guided layers are the middle layers.
- **Convolutional regressor** (Sec. 2.2, pp. 3-4): kernel k1×k2 chosen so that N_g,i − k_i + 1 = N_h,i,
  to avoid the parameter cost of a fully connected regressor.
- **Two stages** (Sec. 2.3, Alg. 1, p. 4): (1) train the student up to the guided layer, with the
  regressor, on the hint loss only; (2) from that initialisation, train the whole student on the KD
  loss. The hint is not a term of stage 2.
- **Annealing** (Sec. 2.4, p. 5): λ decays linearly, so teacher-confident (easier) examples weigh
  more early on; the paper reads this as a form of curriculum learning.
- **What is matched**: one intermediate feature map (stage 1) and softened outputs (stage 2). No
  attention maps.

Reported tables (all recounted from the page images):

| CIFAR (Table 1-2, p. 5) | params | CIFAR-10 acc. | CIFAR-100 acc. |
|---|---|---|---|
| Teacher (maxout) | ~9M | 90.18% | 63.54% |
| FitNet | ~2.5M | 91.61% | 64.96% |

| Table 5, p. 8 (CIFAR-10) | layers | params | mults | acc. | speed-up | compression |
|---|---|---|---|---|---|---|
| Teacher | 5 | ~9M | ~725M | 90.18% | 1 | 1 |
| FitNet 1 | 11 | ~250K | ~30M | 89.01% | 13.36 | 36 |
| FitNet 2 | 11 | ~862K | ~108M | 91.06% | 4.64 | 10.44 |
| FitNet 3 | 13 | ~1.6M | ~392M | 91.10% | 1.37 | 5.62 |
| FitNet 4 | 19 | ~2.5M | ~382M | 91.61% | 1.52 | 3.60 |

## Assumptions

- A1: The task is classification with a softmax or sigmoid output, so teacher and student outputs are compared as class probabilities (reader's inference, Sec. 2.1, pp. 2-3)
- A2: A trained teacher is available, with the same training data and labels the student uses (reader's inference, Alg. 1, p. 4)
- A3: Teacher and student are feed-forward convolutional nets on small images (16×16 to 32×32 pixels) (reader's inference, Sec. 3, pp. 5-7)
- A4: The hint and guided layers have feature maps that a small regressor can map onto each other, the guided map being at least as large spatially (reader's inference, Sec. 2.2, pp. 3-4)

## Claims

- C1: On CIFAR-10 a 19-layer FitNet with ~2.5M parameters reaches 91.61%, above its ~9M-parameter maxout teacher (90.18%) and above Ba and Caruana's mimic nets (84.6-85.8%, 54-70M parameters) [A1, A2, A3, A4] (Table 1, Sec. 3.1, p. 5)
- C2: On CIFAR-100 the same architecture (~2.5M) reaches 64.96% against the ~9M teacher's 63.54% [A1, A2, A3, A4] (Table 2, p. 5, Sec. 3.1)
- C3: On SVHN a ~1.5M-parameter FitNet has 2.42% error against 2.38% for the ~4.9M teacher [A1, A2, A3, A4] (Table 3, Sec. 3.2, p. 6)
- C4: On MNIST one ~30K-parameter deep student has 1.9% error trained on labels, 0.65% with KD and 0.51% with hint training plus KD; the ~361K teacher has 0.55% [A1, A2, A3, A4] (Table 4, p. 6, Sec. 3.3, p. 7)
- C5: On AFLW face/non-face patches (teacher error 4.21%), a student with 15× fewer multiplications has 4.58% error with KD and 2.55% with hint training; one with 2.5× fewer has 1.95% and 1.85% [A1, A2, A3, A4] (Sec. 3.4, p. 7)
- C6: At a budget of ~30M multiplications on CIFAR-10, label-only backpropagation trains no net deeper than 5 layers, KD trains up to 7, and hint training also trains the deeper ones (the plot shows 9 and 11) [A1, A2, A3, A4] (Fig. 2a, Sec. 4.1, pp. 7-8)
- C7: At ~107M multiplications the 7-layer net goes from 89.45% with KD to 90.1% with hint training; read off the plot, KD and hint training are within about 0.2 points at 5 layers (KD ahead) and at 11 layers [A1, A2, A3, A4] (Fig. 2b, Sec. 4.1, p. 8)
- C8: At a fixed multiplication budget, hint-trained deeper nets beat shallower ones; the text gives 11 layers over 5 as +4.11 points at 107M and +3.4 at 30M [A1, A2, A3, A4] (Sec. 4.1, p. 8)
- C9: The smallest FitNet (~250K parameters, 36× fewer) runs 13.36× faster than the teacher on a GPU over the CIFAR-10 test set at 89.01% vs 90.18% [A1, A2, A3, A4] (Table 5, Sec. 4.2, pp. 8-9)
- C10: FitNet 2 (~862K, 10.44× fewer parameters) is 4.64× faster than the teacher and more accurate, 91.06% vs 90.18% [A1, A2, A3, A4] (Table 5, p. 8)
- C11: Replacing the teacher hint with the class labels at the middle layer (stage-wise with labels or then KD; joint with label or KD output loss) did not make the thin deep net learn in any of the four variants tried [A1, A2, A3] (Sec. 3.1, pp. 5-6)
- C12: Deep supervision (label losses at every layer) trains the 19-layer net to 88.2% on CIFAR-10, below hint training's 91.61% [A1, A3] (Sec. 3.1, p. 6, Table 1)
- C13: Hint training acts as a stronger regulariser than KD, giving better test performance for the same capacity and depth (authors' interpretation of Fig. 2) [A1, A2, A3, A4] (Sec. 4.1, p. 8)

## Implementation notes

- τ = 3; λ starts at 4 and decays linearly to 1 over 500 epochs (CIFAR), or over the first 150 epochs (MNIST) (source: App. A.1.2, p. 11, App. A.2, p. 13)
- CIFAR: weights uniform in [-0.005, 0.005]; RMSProp, learning rate 0.005, batch 128; each stage stops after 100 epochs without validation improvement, 500 at most; 40K/10K split, then retrain on 50K (source: App. A.1.2, p. 11)
- CIFAR-100 trains directly on the whole training set for the epoch count found on CIFAR-10 (source: App. A.1.2, p. 11)
- MNIST: learning rate 0.0005; hint is teacher layer 2 into student layer 4 (source: App. A.2, p. 13)
- AFLW: weights uniform in [-0.05, 0.05]; learning rate starts at 0.001 and is "decayed" over 100 epochs "until reaching 0.01" (as printed), momentum 0.1 to 0.9; teacher layer 3 into student layer 5 (source: App. A.4, p. 13)
- Student layers: 3×3 zero-padded convolutions with two-piece maxout, three max-pools; per-network widths and hint pairs (e.g. 11←2 for FitNet 4) are listed (source: Table 6-7, p. 12, App. A.1.2)
- Eq. 2 has no τ² factor on the soft term, unlike the common form of Hinton et al. (source: Eq. 2, p. 3)
- Initialise the regressor with small random values; it is discarded after stage 1 (source: Alg. 1, p. 4; discarding is assumption)
- Authors' code: github.com/adri-romsor/FitNets, not read (source: footnote 2, p. 5)

## Limitations / open questions

- Speed-ups are GPU inference times over the CIFAR-10 test set; the GPU and batch size aren't given (Sec. 4.2, p. 8). They don't track multiplication counts: 725M/30M is about 24× but the measured speed-up is 13.36× (reader's observation, Table 5).
- No ablation separates hint-initialisation followed by label-only training from the full two-stage method (reader's observation).
- Fig. 2 compares nets chosen by early stopping without retraining on validation data; Table 5 retrains (Sec. 4.1-4.2, pp. 7-8).
- Internal inconsistencies:
  - Sec. 4.1 says hint training trains 13-layer nets at 30M multiplications, but Fig. 2a and Table 6 stop at 11 layers (p. 8, p. 12).
  - The 11-vs-5-layer gains in the text (4.11 at 107M, 3.4 at 30M) don't match the plot, where both read about 3.7 (p. 8).
  - Sec. 4.2 gives FitNet 1's drop as 1.3 points, FitNet 2's gain as 0.9 and the best gain as 1.6; Table 5 gives 1.17, 0.88 and 1.43 (pp. 8-9).
  - SVHN: the main text describes a 13-layer student with 11 maxout convolutions (~1.5M); the supplement says FitNet 4 (19 layers, ~2.5M on CIFAR) (p. 6, p. 11, p. 13).
- Open question: how much of the gain is the hint and how much the longer two-stage schedule?

## Related

- related Hinton et al. 2015, "Distilling the Knowledge in a Neural Network" (hinton2014distilling, not on main yet): the soft-target loss FitNets uses in stage 2
- related [[he2016deep]]: a different answer, residual connections, to the difficulty of optimising deep nets

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
