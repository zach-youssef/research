---
id: hinton2014distilling
title: Distilling the Knowledge in a Neural Network
authors: [Geoffrey Hinton, Oriol Vinyals, Jeff Dean]
year: 2014
venue: NIPS 2014 Deep Learning Workshop
url: https://arxiv.org/abs/1503.02531
arxiv: 1503.02531
doi:
pdf_sha256: 74e6689115c539db499f9d6153edecb364059926fd45402454f8210442444c5a
tags: [distillation, model-compression, soft-targets, ensembles, specialists]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# Distilling the Knowledge in a Neural Network

<!-- Read: arXiv v1 (9 Mar 2015), all 9 pages. arXiv licence: nonexclusive-distrib 1.0; this note paraphrases. -->

## TL;DR

Trains a small model to match a large model's or ensemble's class probabilities, softened by a high
softmax temperature. On MNIST and a speech acoustic model, the student recovers most of the gain;
also ensembles a generalist with class-subset specialists.

## Problem

Ensembles and large regularised networks generalise well but can be too costly to deploy under
latency and compute limits; training does not have those limits (Sec. 1, p. 1). The relative
probabilities a trained model gives to wrong classes carry information about how it generalises,
which hard labels don't (Sec. 1, p. 2).

## Method

- Softmax with temperature `q_i = exp(z_i/T) / sum_j exp(z_j/T)`; T is normally 1 (Eq. 1, p. 2).
- What is distilled: the teacher's class probabilities at a high T, as soft targets on a transfer set;
  the student uses the same T in training and T = 1 afterwards (Sec. 2, p. 3). The transfer set may
  be unlabelled or the original training set (Sec. 1, p. 2). An ensemble's targets are the
  arithmetic or geometric mean of its members' distributions (Sec. 1, p. 2).
- With labels: a weighted average of (a) cross-entropy with the soft targets at high T and (b)
  cross-entropy with the true label at T = 1 on the same logits. A considerably lower weight on (b)
  generally gave the best results. Soft-target gradients scale as 1/T², so they are multiplied by T²
  when both terms are used (Sec. 2, p. 3).
- Logit matching (Caruana et al.'s squared difference of logits) is the high-temperature limit:
  with logits zero-meaned per case, the gradient is about `(z_i - v_i) / (N T²)` (Eq. 2-4, p. 3).
- Specialists (Sec. 5, pp. 5-7): one generalist trained on all data, plus models each initialised from
  it and trained on data half from a confusable class subset, half random from the rest, with all
  other classes merged into a "dustbin" class (Sec. 5.2, p. 6). Subsets come from online K-means on
  the covariance matrix of the generalist's predictions (Sec. 5.3, p. 6). Inference picks the
  specialists matching the generalist's top class (n = 1) and optimises a distribution minimising the
  summed KL divergences to generalist and active specialists, per image (Eq. 5, p. 6).

## Assumptions

- A1: The task is classification with a softmax over discrete classes, and the teacher's full output
  distribution is available on every transfer case (Sec. 2, pp. 2-3)
- A2: The transfer data comes from the same distribution as the data the models are evaluated on,
  apart from the deliberately omitted classes in the MNIST tests (reader's inference, Sec. 3, p. 4)
- A3: The student's inputs are not affected by its own outputs: this is i.i.d.-style supervised
  prediction, not sequential control (reader's inference)
- A4: Logits are zero-meaned per case and the temperature is high compared with their magnitude
  (Sec. 2.1, p. 3)
- A5: The teacher is better than the same student trained on hard labels alone
  (reader's inference, Sec. 1, p. 2)

## Claims

- C1: In the high-temperature limit, with zero-meaned logits, distillation is equivalent to
  minimising half the squared difference between student and teacher logits [A1, A4]
  (Sec. 2.1, Eq. 4, p. 3)
- C2: On MNIST, a 2×800 ReLU net without regularisation made 146 test errors; regularised only by
  matching soft targets (T = 20) from a 2×1200 net (dropout, weight constraints, inputs jittered by
  up to 2 pixels; 67 errors) it made 74, without the transfer set containing jittered images
  [A1, A2, A3, A5] (Sec. 3, pp. 3-4)
- C3: On MNIST, students with 300 or more units per hidden layer gave fairly similar results at all
  temperatures above 8; with 30 units per layer, T from 2.5 to 4 was significantly better than higher
  or lower [A1, A2, A3, A5] (Sec. 3, p. 4)
- C4: With every 3 removed from the MNIST transfer set, the student made 206 test errors, 133 of them
  on the 1010 test 3s; raising the class-3 bias by 3.5 (chosen on the test set) gave 109 errors, 14
  on 3s (98.6% of 3s correct) [A1, A3, A5] (Sec. 3, p. 4)
- C5: With only the 7s and 8s in the transfer set, the student made 47.3% test errors, 13.2% after
  reducing the 7 and 8 biases by 7.6 (chosen on the test set) [A1, A3, A5] (Sec. 3, p. 4)
- C6: Speech acoustic model (8×2560 ReLU, about 85M parameters, 14,000 HMM-state labels): baseline
  58.9% frame accuracy and 10.9% WER; 10-model ensemble 61.1% and 10.7%; a single distilled model of
  the same architecture 60.8% and 10.7% (T = 2 best of 1, 2, 5, 10; hard-target weight 0.5)
  [A1, A2, A3, A5] (Sec. 4.1, Table 1, p. 5)
- C7: With 3% of the speech data (about 20M examples), the 85M-parameter model reached 44.5% test
  frame accuracy with hard targets (early stopped; 67.3% train) and 57.0% with soft targets from a
  model trained on all data (no early stopping; 65.4% train), against 58.9% for the full-data
  baseline (63.4% train) [A1, A2, A3, A5] (Sec. 6, Table 5, pp. 7-8)
- C8: On JFT (100M images, 15,000 labels), adding 61 specialists of 300 classes each to the baseline
  raised top-1 accuracy from 25.0% to 26.1% (4.4% relative) and conditional accuracy from 43.1% to
  45.9% [A1, A2] (Sec. 5.5, Table 3, p. 7)
- C9: Specialists trained in a few days from the trained generalist, against many weeks for the full
  JFT model, and independently of each other [] (Sec. 5.5, p. 7)
- C10: Top-1 gains tend to be larger for classes covered by more specialists: relative change +3.4%
  with 1, +16.6% with 9, +14.1% with 10 or more (not monotonic at the top) [A1, A2]
  (Table 4, p. 7)

## Implementation notes

- Loss: `w_soft * T^2 * CE(p_teacher^T, q_student^T) + w_hard * CE(y, q_student^1)` (source: Sec. 2,
  p. 3, the symbols are the note's).
- MNIST hard-label weight, optimiser and training schedule are not given; the paper says the 800-unit
  student was regularised "solely" by the soft-target task (source: Sec. 3, p. 4).
- Parameter counts of the MNIST nets, computed for 784 inputs and 10 outputs with biases: about
  2.4M (2×1200) and 1.28M (2×800), a ratio of about 1.9. The paper gives no counts
  (source: assumption).
- Speech input: 26 frames of 40 Mel filterbank values at 10 ms steps, predicting the 21st frame's
  state; about 2000 hours, about 700M examples (source: Sec. 4, p. 4).
- Specialist bias correction: add to the dustbin logit the log of the oversampling proportion
  (source: Sec. 5.2, p. 6).

## Limitations / open questions

- The authors had not yet shown that specialists' knowledge can be distilled back into one large net
  (Sec. 8, p. 8); soft targets from the generalist to stop specialists overfitting were still being
  explored (Sec. 6.1, p. 8).
- The speech student has the teacher members' size: it compresses an ensemble of 10 into one, and
  shows no shrinking of a single model (Sec. 4.1, p. 5).
- Table 3 is captioned as the JFT development set and Table 4 as the test set (p. 7).
- Open question: all experiments are supervised classification; nothing here says how a student
  behaves when its own actions determine the states it sees.

## Related

- none

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
