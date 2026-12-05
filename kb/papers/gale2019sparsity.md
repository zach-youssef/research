---
id: gale2019sparsity
title: The State of Sparsity in Deep Neural Networks
authors: [Trevor Gale, Erich Elsen, Sara Hooker]
year: 2019
venue: arXiv preprint (v1 read)
url: https://arxiv.org/abs/1902.09574
arxiv: 1902.09574
doi:
pdf_sha256: 8df010616a9b6648f13fe449d6439f82ed44a314229a7708e8dbd1f48637582e
tags: [model-compression, pruning, unstructured-pruning, gradual-pruning, sparsity, lottery-ticket, baselines, transformer]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# The State of Sparsity in Deep Neural Networks

## TL;DR

Compares magnitude pruning, variational dropout, L0 regularisation and random pruning on Transformer
and ResNet-50. Gradual magnitude pruning is as good or better than the complex methods apart from
some regimes; the sparse patterns it finds train worse from scratch, lottery initialisation included.

## Problem

Sparsity methods are mostly judged on small datasets and non-standard benchmarks, so their relative
merit at scale is unclear; two studies also claimed a learned sparse topology can be trained from
scratch to full performance, disagreeing on whether the original initialisation is needed
(Sec. 1, pp. 1-2).

## Method

- All sparsity is unstructured, expected to upper-bound what structured sparsity can achieve (Sec. 2, p. 2).
- Methods: magnitude pruning on [[zhu2018prune]]'s gradual schedule (TensorFlow `model_pruning`);
  variational dropout; L0 regularisation with hard-concrete gates; random pruning on the same
  schedule without reactivation, as a lower bound (Sec. 3, p. 3, App. A, pp. 11-12).
- Magnitude and random pruning use the same sparsity in every layer; the other two learn the
  distribution over layers (Sec. 4.1, p. 4).
- Transformer on WMT14 En-De: 500k steps, all FC layers and embeddings sparsified (99.87% of
  parameters), baseline BLEU 27.29 over 5 runs, no checkpoint averaging (Sec. 4, p. 4, Table 1, p. 3).
- ResNet-50 on ImageNet: 128k steps at batch 1024, all conv and FC layers sparsified (99.79%),
  baseline top-1 76.69% over 3 runs (Sec. 5, p. 5, Table 2, p. 5).
- Step counts are held equal across methods; over 4000 experiments, sparsity 50-98% (Sec. 3.5, p. 3).
- Scratch tests: take final magnitude-pruning masks and retrain with random weights for the same
  steps ("scratch-e") or up to 2x ("scratch-b"), with or without variance rescaled to the non-zero
  count, or with the original initial weights ("lottery ticket") (Sec. 6.1, pp. 7-8).

## Assumptions

- A1: sparsity is unstructured (individual weights) (Sec. 2, p. 2)
- A2: the tasks are large-scale supervised ones, Transformer on WMT14 and ResNet-50 on ImageNet;
  other architectures may rank methods differently (Sec. 7, p. 8)
- A3: results are the best over a large but finite hand-guided hyperparameter search (Sec. 7, p. 8)
- A4: training steps are the same across the methods compared, unless the claim says otherwise
  (Sec. 3.5, p. 3)

## Claims

- C1: On the Transformer, L0 and variational dropout give the best models at low-to-mid sparsity but
  magnitude pruning is best at high sparsity; L0 ranks above variational dropout, which magnitude
  pruning beats at 80% and above [A1, A2, A3, A4] (Sec. 4.1, p. 4, Sec. 5.1, p. 5, Fig. 1, p. 4).
- C2: All three methods beat random pruning on the Transformer, though random removal still gives
  surprisingly reasonable results [A1, A2, A3, A4] (Sec. 4.1, p. 4, Fig. 1).
- C3: L0 and variational dropout keep more weights in the embedding, FFN and attention output layers,
  yet this non-uniform allocation does not let them significantly beat uniform magnitude pruning
  (90% sparsity) [A1, A2, A3, A4] (Sec. 4.1, p. 4, Fig. 2).
- C4: At the same step count the Transformer trains 1.24x faster with magnitude pruning than with L0
  and 1.65x faster than with variational dropout [A2, A4] (Sec. 4.1, p. 4).
- C5: L0 regularisation produced no sparse ResNet-50 without severe damage in hundreds of settings:
  models were either fully accurate with no sparsity, or sparse and near random guessing [A1, A2, A3]
  (Sec. 5.1, p. 5, App. E.4, p. 15).
- C6: With uniform magnitude pruning, variational dropout is on par or better on ResNet-50, especially
  at high sparsity, keeping over 70% top-1 with under 4% of the parameters [A1, A2, A3, A4]
  (Sec. 5.1, pp. 5-6, Fig. 3, p. 5).
- C7: Variational dropout's gain in ResNet-50 comes with far less sparsity in the first conv and final
  FC layers than elsewhere (95% global sparsity) [A1, A2] (Sec. 5.1, p. 6, Fig. 4).
- C8: Variational dropout costs more than 2x the memory; ResNet-50 took 9.75 h on 32 accelerators
  against 12.50 h on 8 for magnitude pruning, which takes 3.15 h when scaled to 32 accelerators at
  batch 4096 [A2] (Sec. 5.1, p. 6).
- C9: Keeping the first conv dense, pruning the final FC to only 80% and training 1.5x longer (the
  extra steps in the third learning rate phase), magnitude pruning beats variational dropout at all
  but the highest sparsities [A1, A2, A3] (Sec. 5.2, p. 6, Fig. 5).
- C10: That scheme gives 76.52% top-1 at 80% sparsity, 0.17 points below the dense baseline and 0.41
  above AMC's reported result [A1, A2, A3] (Sec. 5.2, pp. 6-7).
- C11: Retraining a learned unstructured mask from scratch (scratch-e, or scratch-b at 2x steps) does
  not match magnitude pruning during training, on either model, at any sparsity from 50% to 98%; the
  gap grows with sparsity, and 2x steps narrows but does not close it [A1, A2, A3]
  (Sec. 6.2, p. 8, Fig. 6, p. 7).
- C12: The lottery-ticket initialisation did not reproduce at this scale: it does not reach the pruned
  model's performance either [A1, A2, A3, A4] (Sec. 6.2, p. 8, Fig. 6, p. 7).
- C13: Rescaling the initial weight variance to the number of non-zeros gave scratch training no
  benefit on either model [A1, A2, A3] (Sec. 6.2, p. 8).
- C14: The best ResNet-50 magnitude pruning runs always started and ended pruning in the third
  learning rate phase, before the second rate drop [A1, A2, A3] (Sec. 5.2, p. 6).
- C15: At 98% uniform sparsity ResNet-50 pruning is numerically unstable (one setting finished without
  NaNs; the first conv keeps 188 weights); leaving that layer dense removes the problem [A1, A2]
  (Sec. 5.1, p. 6, App. E.2, p. 14).

## Implementation notes

- ResNet-50 magnitude pruning grid: start at step 8k, 20k or 40k; end at 68k, 76k or 100k; frequency
  2k, 4k or 8k; with and without label smoothing; weight decay kept on, since removing it hurt
  (source: App. E.2, p. 14).
- ResNet-50 schedule: warm-up over 5 epochs to 0.4, then x0.1 at epochs 30, 60, 80
  (source: App. E.1, p. 14).
- Transformer grid: targets 50-98%, frequency 1k or 10k, end step 300k or later (best ends were near
  the end of training); reducing dropout and label smoothing helped at mid-to-high sparsity
  (source: App. D.1, p. 13).
- Random pruning does best when it starts and ends early (source: App. D.4, p. 14).
- Scratch-b on ResNet-50: stretching every learning rate phase to 2x length beat the three other
  schemes tried by a wide margin (source: App. E.6, p. 15).
- Variational dropout on ResNet-50: log sigma^2 initialised at -15 and log alpha threshold 0.5
  (source: App. E.3, pp. 14-15).
- Per-sparsity accuracy and BLEU values are only plotted (Fig. 1, 3, 5, 6); the authors released code,
  checkpoints and all results, not read here (source: Sec. 1, p. 2).

## Limitations / open questions

- Hyperparameter search cannot rule out better settings for some method (Sec. 7, p. 8).
- Only two architectures; other tasks may differ (Sec. 7, p. 8).
- The scratch result is for unstructured sparsity only; the authors say activation pruning appears to
  behave differently (Sec. 6.2, p. 8).
- No inference time, FLOPs-to-latency or on-device measurement; unstructured sparsity is noted to map
  poorly to parallel hardware (Sec. 2, p. 2).
- Open question: this paper says Zhu and Gupta's technique lets masked weights reactivate (Sec. 3.1,
  p. 3), while [[zhu2018prune]]'s text says masked weights are not updated in back-propagation
  (Sec. 3, p. 3). Which the `model_pruning` code does was not checked.
- Open question: do the rankings hold for CNNs of a few million parameters or fewer, as a per-game
  player would be?

## Related

- uses [[zhu2018prune]]: its gradual magnitude pruning is the method that holds up
- contradicts [[frankle2019lottery]]: the original initialisation does not recover performance on
  ResNet-50 or the Transformer
- contradicts [[liu2019rethinking]]: sparse masks do not train from scratch to the pruned model's
  level here; the authors note that paper's own ImageNet weight-pruning result agrees
- related [[han2015connections]]: iterative prune-and-retrain, which the gradual schedule is said to
  undercut in compute
- uses [[vaswani2017attention]]: the Transformer benchmark
- uses [[he2016deep]]: the ResNet-50 benchmark

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
