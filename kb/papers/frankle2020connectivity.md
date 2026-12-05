---
id: frankle2020connectivity
title: Linear Mode Connectivity and the Lottery Ticket Hypothesis
authors: [Jonathan Frankle, Gintare Karolina Dziugaite, Daniel M. Roy, Michael Carbin]
year: 2020
venue: ICML 2020 (arXiv v4 read)
url: https://arxiv.org/abs/1912.05671
arxiv: 1912.05671
doi:
pdf_sha256: 571122004882d47a2e01c4955eb66a8b07856dcc636a225a028899ee3ef5fd90
tags: [model-compression, pruning, unstructured-pruning, lottery-ticket, rewinding, sparsity, mode-connectivity]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# Linear Mode Connectivity and the Lottery Ticket Hypothesis

## TL;DR

Networks become stable to SGD noise (runs linearly connected) early in training. Magnitude-pruned
subnetworks match full accuracy only when stable: not from initialisation on standard CIFAR-10 and
ImageNet nets, but when rewound to weights from early in training. No speed is measured.

## Problem

Iterative magnitude pruning (IMP) finds sparse subnetworks that train from initialisation to full
accuracy on small tasks, but not on VGGs and ResNets in harder settings, where they do no better than
random ones; why was unexplained (Sec. 1, p. 2, Sec. 4.1, p. 5).

## Method

- Instability analysis: train a network to step k, copy it, finish both with different data order and
  augmentation, and measure the error barrier on the straight line between the two results (Alg. 1,
  Sec. 2, pp. 2-3). Instability below 2% counts as stable; 30 interpolation points, 3 initialisations
  times 3 runs (Sec. 2, p. 3).
- IMP with rewinding: train to completion, prune the smallest weights globally, reset survivors to
  their values at step k (k = 0 is the original lottery ticket); 20% per round, one-shot on ImageNet
  (Sec. 4.2, p. 5, Alg. 2, p. 4).
- Matching = the subnetwork reaches the full network's accuracy; a drop under 0.2% is allowed
  (Sec. 4.4, p. 8).
- Controls: random pruning in IMP's layer-wise proportions, and random reinitialisation (Fig. 21-22, p. 28).
- The arXiv listing says the paper subsumes arXiv 1903.01611, an earlier preprint (not read here).

## Assumptions

- A1: Supervised image classification: LeNet (MNIST), ResNet-20 and VGG-16 (CIFAR-10), ResNet-50 and Inception-v3 (ImageNet) (Table 1, p. 3).
- A2: SGD (Adam for LeNet) with the listed schedules; SGD noise is data order and augmentation (Sec. 2, p. 2, Table 1, p. 3).
- A3: Pruning is unstructured, by global weight magnitude, with the mask found by training the full network to completion, repeatedly except on ImageNet (Sec. 4.2, p. 5).
- A4: Results at "the extreme sparsity" are at one chosen density per network: the sparsest at which some rewinding step still matches (Sec. 4.2, p. 5, App. A, p. 12).
- A5: Weights of the full network from step k can be saved and restored (Alg. 2, p. 4).

## Claims

- C1: At initialisation only LeNet is stable: for ResNet-20, VGG-16, ResNet-50 and Inception-v3 the error on the line between two runs rises to random guessing [A1, A2] (Sec. 3, Fig. 2, p. 3).
- C2: Unpruned networks become stable early: ResNet-20 at iteration 2000 (3% of training), VGG-16 at 1000 (1.5%), ResNet-50 at epoch 18 (20%), Inception-v3 at epoch 28 (16%), by test error [A1, A2] (Sec. 3, p. 4, Fig. 3).
- C3: Training the copies for the full T steps with the schedule reset, instead of the remaining T-k, leaves instability indistinguishable (ResNet-20, VGG-16) [A1, A2] (Sec. 3, Fig. 4, p. 4).
- C4: Rewound to initialisation, IMP subnetworks match only for LeNet (3.5% of weights; 98.2 against 98.3) and the low-rate or warmup ResNet-20 (8.6%; 89.0 against 88.8, 89.6 against 89.7) and VGG-16 (5.5%, 1.5%; 91.6 against 91.7, 93.2 against 93.4) [A1, A2, A3, A4] (Table 2, p. 4).
- C5: Rewound to initialisation, standard-schedule subnetworks fall short: ResNet-20 (16.8%) 88.5 against 91.7, VGG-16 (1.5%) 90.9 against 93.7, ResNet-50 (30%) 73.7 against 76.1, Inception-v3 (30%) 75.7 against 78.1, close to random pruning and reinitialisation [A1, A2, A3, A4] (Table 2, p. 4, Sec. 4.3, p. 5).
- C6: The low-rate variants that match are measured against weaker full networks: ResNet-20 88.8 (low) and 89.7 (warmup) against 91.7 standard; VGG-16 91.7 (low) against 93.7 [A1, A2] (Table 1, p. 3).
- C7: At these densities IMP subnetworks are matching when they are stable; randomly pruned or reinitialised ones are neither at any rewinding step, except LeNet's, which are stable or nearly so but not matching [A1, A2, A3, A4] (Sec. 4.3, pp. 5-7, Fig. 5-7).
- C8: Rewinding later makes the unstable cases stable: at iteration 500 (ResNet-20), 1000 (VGG-16), epoch 5 (ResNet-50) and 6 (Inception-v3), earlier than or level with the unpruned networks, and they become matching at closely coinciding points [A1, A2, A3, A4, A5] (Sec. 4.3, p. 7, Fig. 6-7).
- C9: Where IMP fails at step 0, rewinding later also lowers train error, to 0% for ResNet-20 and VGG-16 subnetworks [A1, A2, A3, A5] (Sec. 4.3, p. 7, Fig. 8).
- C10: Across densities: random subnetworks match only above 80.0% (ResNet-20) and 16.8% (VGG-16) of weights; only IMP matches from there down to 13.4% and 1.2%; below that IMP does not match at any rewinding step tried [A1, A2, A3, A5] (Sec. 4.4, Fig. 9, p. 8).
- C11: Matching and stability arrive at about the same rewinding step for 51.2%-13.4% (ResNet-20) and 6.9%-1.5% (VGG-16) of weights remaining, not at every density [A1, A2, A3, A5] (Sec. 4.4, Fig. 9, p. 8).
- C12: At the stable step the networks have not fully converged but are much closer to their final errors than to random guessing: test error is about 25% against a final 8.3% (ResNet-20), 20% against 6.3% (VGG-16), 55% against 24% (ResNet-50), 33% against 22% (Inception-v3) [A1, A2] (App. B.2, p. 13).
- C13: With rewinding, matching sparse subnetworks exist at ImageNet scale, early in training rather than at initialisation, which suggests (not tested) that pruning could be done much earlier than current methods do [A1, A3, A5] (Sec. 5, pp. 8-9).

## Implementation notes

- ResNet-20: 274K parameters, 63K iterations, batch 128, momentum, rate 0.1 (low 0.01; warmup 0.03 over 30K), 10x drops at 32K and 48K (source: Table 1, p. 3)
- VGG-16: 14.7M parameters, same length and drops, rate 0.1 (low 0.01; warmup 0.1 over 30K) (source: Table 1, p. 3)
- ResNet-50: 90 epochs, batch 1024, rate 0.4, 5 warmup epochs; Inception-v3: 171 epochs, rate 0.03, linear decay (source: Table 1, p. 3)
- The paper's "ResNet-20" is what Frankle and Carbin called ResNet-18 (source: Table 1, p. 3)
- How batch-norm statistics are handled for interpolated weights is not said; check the authors' code before reproducing (source: assumption)
- Rewinding step is a thing to sweep, not a constant: it differs by network and density (source: Fig. 9, p. 8)

## Limitations / open questions

- ImageNet networks are pruned one-shot, and densities other than the chosen one were run only for ResNet-20 and VGG-16, for cost (Sec. 4.2, p. 5, App. D, p. 14).
- Internal inconsistency: Sec. 4.4 defines matching as a drop under 0.2%, Table 2 marks a 0.2 drop (VGG-16 warmup) as matching (p. 4, p. 8).
- The link between stability and matching is an observed coincidence, not a shown cause (reader's observation, Sec. 4.3, p. 7).
- No comparison with fine-tuning the inherited weights or with a longer scratch budget; Sec. 5 cites later work for the former (p. 9). So it does not answer [[liu2019rethinking]] on structured pruning (reader's observation).
- The standard VGG-16 hyperparameters are those of Liu et al. 2019, so C5's VGG-16 failure at step 0 is on their settings (Table 1, p. 3).
- No latency, FLOPs or memory is measured; finding a mask costs repeated full trainings (reader's observation, Alg. 2, p. 4).
- Open question: nothing on distillation targets or game policies (reader's question).

## Related

- extends [[frankle2019lottery]]: generalises reset-to-initialisation into rewinding to step k and reaches larger networks
- related [[liu2019rethinking]]: agrees that initialisation-time tickets fail in harder settings; rewinding is the way round it here
- related [[han2015connections]]: the magnitude pruning that IMP repeats, cited for it
- related [[li2017pruning]]: cited for sparse networks training worse from scratch

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
