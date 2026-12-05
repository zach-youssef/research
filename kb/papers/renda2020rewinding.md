---
id: renda2020rewinding
title: Comparing Rewinding and Fine-tuning in Neural Network Pruning
authors: [Alex Renda, Jonathan Frankle, Michael Carbin]
year: 2020
venue: ICLR 2020 (arXiv v1 read)
url: https://arxiv.org/abs/2003.02389
arxiv: 2003.02389
doi:
pdf_sha256: 8f3be48cb85654d0d747f79add0278a3ead4affe187c76256db07f4e0efd7abf
tags: [model-compression, pruning, unstructured-pruning, structured-pruning, rewinding, iterative-pruning, sparsity, baselines]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# Comparing Rewinding and Fine-tuning in Neural Network Pruning

## TL;DR

After pruning, retraining with the original learning rate schedule, from rewound weights or from the
final ones (learning rate rewinding), beats low-rate fine-tuning. Iterative 20% global magnitude
pruning with learning rate rewinding matches more complex methods, at a high retraining cost.

## Problem

Prune-after-training methods usually recover accuracy by fine-tuning at the final small learning rate.
Rewinding had been proposed to study lottery tickets but not evaluated as a retraining technique
(Sec. 1, pp. 1-2).

## Method

- Train for T epochs, prune, retrain for t epochs; one-shot, or iteratively at 20% of weights per round
  with t epochs per round (Sec. 1, p. 1, Sec. 2.4, p. 4).
- Unstructured: lowest magnitudes globally. Structured: convolution filters by L1 norm with
  [[li2017pruning]]'s per-layer rates (ResNet-56-B, ResNet-34-A in the main text), raised to powers 1-5
  for more sparsity levels (Sec. 2.2, p. 4, footnote 6).
- Fine-tuning: final weights, final learning rate, t epochs. Weight rewinding: weights and schedule
  both go back to epoch T−t (iterative rounds rewind to the same weights). Learning rate rewinding:
  final weights, the schedule of the last t epochs (Sec. 2.3-2.4, p. 4).
- Networks: ResNet-56 (CIFAR-10, 852K parameters, 93.46%), ResNet-34 and ResNet-50 (ImageNet, 73.60%
  and 76.17% top-1), GNMT (WMT16 En-De, 165M, 26.87 BLEU); ResNet-20 and ResNet-110 in the appendix
  (Table 1, p. 3, App. E, pp. 15-16).
- Ten retraining times from 0 to T per network; plots show median, min and max of three runs.
  Validation is 20% of the vision test sets, newstest2014 for WMT (Sec. 2.3, p. 4, Sec. 2.5, p. 5).
- Metrics: accuracy, compression ratio (parameters), search cost in retraining epochs
  (Sec. 2.5, p. 5).

## Assumptions

- A1: pruning happens after a full training run and follows a magnitude heuristic (weights, or filter
  L1 norm); regularisation and gradual pruning are only compared against (Sec. 2, pp. 2-4)
- A2: the original training schedule is a step-decayed one whose hyperparameters are reused for
  retraining (Sec. 6, p. 10, Table 1, p. 3)
- A3: efficiency means parameter count, not inference time (Sec. 2.5, p. 5, Sec. 6, p. 10)
- A4: the tasks are supervised image classification and machine translation with ResNets and GNMT
  (reader's inference, Sec. 2.1, p. 3)
- A5: the retraining time used for each technique and compression ratio is the one with the best
  validation accuracy (Sec. 3, p. 5)

## Claims

- C1: One-shot, best retraining time per technique: at low compression all three match the unpruned
  network (learning rate rewinding typically exceeds it); at high compression fine-tuning loses more,
  weight rewinding beats it in all scenarios and learning rate rewinding beats weight rewinding by a
  small margin (structured and unstructured) [A1, A2, A3, A4, A5] (Sec. 3, p. 5, Fig. 1, p. 6).
- C2: With iterative unstructured pruning the order is the same: learning rate rewinding matches or
  beats weight rewinding, which beats fine-tuning (ResNet-56, ResNet-50, GNMT)
  [A1, A2, A3, A4, A5] (Sec. 3, pp. 5-6, Fig. 2).
- C3: Iterative learning rate rewinding matches the accuracy against compression of the compared
  state-of-the-art methods on all three tasks; weight rewinding nearly does, except at high
  compression on GNMT [A1, A2, A3, A4, A5] (Sec. 3, pp. 5-6, Fig. 2).
- C4: ResNet-50 keeps the original ImageNet accuracy at 5.96x compression with iterative learning
  rate rewinding [A1, A2, A3, A4, A5] (Sec. 3, p. 5, Fig. 2, p. 6).
- C5: For equal retraining epochs, both rewinding techniques beat fine-tuning when retraining for 25%
  to 90% of the original training time, on all networks (one-shot, unstructured); outside that, the
  claim is "almost always" except weight rewinding for the full time [A1, A2, A3, A4]
  (Sec. 4, p. 7, Fig. 3, p. 8).
- C6: Weight rewinding all the way to the start loses accuracy after unstructured pruning but not
  after structured pruning [A1, A2, A4] (Sec. 4, p. 7, Fig. 3-4, p. 8).
- C7: Longer retraining almost always helps learning rate rewinding (and weight rewinding away from
  the start), but the gain saturates at about half the original training time on most networks and
  ratios [A1, A2, A4] (Sec. 4, p. 7).
- C8: Iterative 20% global magnitude pruning with learning rate rewinding for the full training time
  (Alg. 1) matches the compared methods without per-network pruning rates or schedules
  [A1, A2, A3, A4] (Sec. 5, p. 9, Alg. 1, Fig. 5).
- C9: Alg. 1 costs T(1+k) training epochs to reach compression 1/0.8^k; the compared methods report
  317 epochs (CIFAR-10, T=182), 376 (ImageNet, T=90, at 5.13x) and about 11 (WMT, T=5), not counting
  their hyperparameter search [A1, A3] (Sec. 6, p. 10).
- C10: Rewinding the weights but keeping the fine-tuning rate does much worse than the best technique
  and slightly worse than fine-tuning, and longer retraining does not always help it
  [A1, A2, A4] (App. E, pp. 15-16, Fig. 7, p. 17).
- C11: Reinitialising the pruned network and training it for T+t epochs does poorly after
  unstructured pruning, but after structured pruning roughly matches rewinding, and is best when
  retraining epochs are few [A1, A4] (App. E, pp. 15-16, Fig. 7, p. 17).
- C12: Iteratively pruned networks from either rewinding need fewer FLOPs than fine-tuned ones at the
  same compression; at unchanged accuracy ResNet-50 has a 4.8x theoretical FLOP speed-up with learning
  rate rewinding against 1.7x with fine-tuning [A1, A2, A4, A5] (App. F, pp. 30-31, Fig. 11-12).
- C13: Since weight-rewound networks get no more updates than the original training gave, yet stay
  competitive, the authors conclude that the mask is itself a valuable output of pruning
  [A1, A2, A4] (Sec. 6, p. 9).

## Implementation notes

- Training: ResNets use Nesterov SGD 0.9; CIFAR-10 batch 128, weight decay 0.0002, 182 epochs, rate
  0.1 then x0.1 at epochs 91 and 136; ImageNet batch 1024, decay 0.0001, 90 epochs, warm-up over 5 to
  0.4 then x0.1 at 30, 60, 80; GNMT uses Adam, batch 2048, 5 epochs (source: Table 1, p. 3).
- Fine-tuning uses the last learning rate of the original schedule (source: Sec. 2.3, p. 4).
- Compression 5.96x is 8 rounds of 20% (0.8^8 = 0.168), so 810 ImageNet epochs in total under Alg. 1
  (source: reader's arithmetic on Sec. 6, p. 10).
- Code and data: https://github.com/lottery-ticket/rewinding-iclr20-public, not read
  (source: Sec. 2, p. 3).

## Limitations / open questions

- Only magnitude heuristics, and retraining schedules tied to the original one (Sec. 2, p. 4,
  Sec. 6, p. 10).
- Why learning rate rewinding beats the fine-tuning schedule is not investigated (Sec. 6, pp. 9-10).
- Wall-clock inference speed is not measured; FLOP reductions need not give speed-ups
  (App. F, p. 30).
- One stated exception: ResNet-56-B at 30 retraining epochs shows learning rate rewinding below
  fine-tuning although the two are identical there, which the authors put down to noise
  (footnote 7, p. 7).
- Accuracy differences are mostly given as plots (change from the unpruned network), not tables.
- Open question: none of this is tested on depthwise-separable or very small networks, or with
  distillation during retraining.

## Related

- extends [[frankle2020connectivity]]: evaluates its weight rewinding as a retraining method and adds
  learning rate rewinding
- extends [[han2015connections]]: replaces the fine-tuning step of its iterative magnitude pruning
- uses [[li2017pruning]]: its per-layer filter pruning rates are the structured setting
- related [[liu2019rethinking]]: its reinitialisation baseline is rerun; both find reinitialisation
  competitive after structured pruning
- related [[frankle2019lottery]]: the lottery ticket hypothesis that rewinding comes from
- related [[zhu2018prune]]: its gradual pruning result on GNMT is a state-of-the-art baseline
- related [[gale2019sparsity]]: cited for magnitude pruning giving state-of-the-art trade-offs
- uses [[he2016deep]]: the ResNet architectures
- related [[han2016compression]]: cited for storage efficiency

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
