---
id: frankle2019lottery
title: "The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks"
authors: [Jonathan Frankle, Michael Carbin]
year: 2019
venue: ICLR 2019 (arXiv v5 read)
url: https://arxiv.org/abs/1803.03635
arxiv: 1803.03635
doi:
pdf_sha256: e5fe9482538b6573b59382f058c6eaefd933a9941cf7c06baf5c7577c62f68ec
tags: [model-compression, pruning, unstructured-pruning, sparsity, lottery-ticket, initialization]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# The Lottery Ticket Hypothesis: Finding Sparse, Trainable Neural Networks

## TL;DR

Iterative magnitude pruning with surviving weights reset to their initial values finds sparse
subnetworks (often under 10-20% of weights) that train alone to the dense network's accuracy on MNIST
and CIFAR-10. It is about trainability; no inference or training speed is measured.

## Problem

Trained networks can be pruned by over 90%, but the resulting sparse architectures were found hard to
train from the start (Sec. 1, p. 1).

## Method

- Hypothesis: a randomly initialised dense feed-forward network contains a subnetwork that, trained
  alone, matches its test accuracy in at most the same number of iterations (Sec. 1, p. 2).
- Finding one: initialise, train, prune the smallest-magnitude weights, reset survivors to their
  initial values. Iterative pruning repeats this over rounds; one-shot does it once (Sec. 1, p. 2).
  Resetting before each round beats continuing training between rounds (App. B, p. 14, Fig. 9-10).
- Lenet and Conv-2/4/6: layer-wise rates, output layer at half rate; VGG-19 and ResNet-18: global
  magnitude pruning over conv weights (Sec. 2, p. 3, Sec. 4, p. 7).
- "Early-stopping iteration" = iteration of minimum validation loss, used as learning speed (App. C, p. 14).
- P_m is the fraction of weights remaining (Sec. 2, p. 4).

## Assumptions

- A1: Vision classification on small datasets, MNIST and CIFAR-10; ImageNet is not studied (Sec. 6, p. 9).
- A2: Dense feed-forward networks trained by SGD, momentum or Adam: Lenet-300-100, Conv-2/4/6, ResNet-18, VGG-19 (Fig. 2, p. 3, Sec. 1, p. 2).
- A3: Pruning is unstructured, by weight magnitude (Sec. 1, p. 2, Sec. 6, p. 9).
- A4: The original initialisation is saved and training can be repeated over many pruning rounds (Sec. 1, p. 2, Sec. 6, p. 9).
- A5: For VGG-19 and ResNet-18, the initial learning rate is low or uses linear warmup (Sec. 4, pp. 7-8).

## Claims

- C1: Lenet on MNIST, iterative pruning at 20% per round: early stopping comes 38% earlier at 21% of weights than for the dense net; test accuracy is more than 0.3 points higher at 13.5%; both return to the dense level at 3.6% [A1, A2, A3, A4] (Sec. 2, p. 4).
- C2: Conv-2/4/6 on CIFAR-10: winning tickets reach minimum validation loss at best 3.5x (at 8.8% of weights), 3.5x (9.2%) and 2.5x (15.1%) faster, gain at best 3.4 (4.6%), 3.5 (11.1%) and 3.3 (26.4%) test points, and stay above the dense accuracy while more than 2% of weights remain [A1, A2, A3, A4] (Sec. 3, pp. 5-6).
- C3: Randomly reinitialising a ticket's sparse structure learns slower and loses accuracy sooner: for Lenet at 21% the original ticket reaches minimum validation loss 2.51x sooner and is half a point more accurate [A1, A2, A3] (Sec. 2, p. 4).
- C4: For the Conv nets, reinitialised subnetworks still keep or improve early-stopping accuracy at moderate pruning (Conv-2, Conv-4), so structure alone helps somewhat there [A1, A2, A3] (Sec. 3, p. 6).
- C5: One-shot pruning also finds winning tickets on Lenet (earlier early stopping for 67.5% to 17.6% remaining, higher accuracy for 95.0% to 5.17%), but iterative pruning reaches smaller sizes with faster learning and higher accuracy [A1, A2, A3, A4] (Sec. 2, p. 5, Fig. 4).
- C6: With dropout 0.5 winning tickets still appear: dropout adds 2.1, 3.0, 2.4 test points to dense Conv-2/4/6 and pruning adds up to a further 2.3, 4.6, 4.7 [A1, A2, A3, A4] (Sec. 3, p. 6).
- C7: VGG-19 at learning rate 0.1 yields no winning tickets; at 0.01 subnetworks stay within 1 point of the original while at least 3.5% remain (not winning tickets); 0.1 with warmup over 10k iterations finds winning tickets down to 1.5% [A1, A2, A3, A4, A5] (Sec. 4, pp. 7-8).
- C8: ResNet-18: tickets are found at rate 0.01 but not 0.1, the best reaching 89.5% against 90.5% for the dense net at 0.1; rate 0.03 with 20k warmup reaches 90.5% at 27.1% remaining and gives tickets down to 11.8% [A1, A2, A3, A4, A5] (Sec. 4, p. 8).
- C9: In the introduction's example, randomly sampled sparse subnetworks learn more slowly and reach lower test accuracy the sparser they are [A1, A2] (Sec. 1, pp. 1-2, Fig. 1).
- C10: Reinitialised tickets beat random sparsity for Lenet but show no significant difference from it in the convolutional networks [A1, A2, A3] (App. E, p. 16, p. 18).
- C11: Magnitude pruning at iteration 0, before any training, does even worse than reinitialised iterative tickets on Lenet [A1, A2, A3] (App. F.4, p. 20, Fig. 18).
- C12: Winning-ticket weights move further during training than other weights, against the idea that they start near their final values [A1, A2, A3] (App. F.5, p. 21, Fig. 19).
- C13: Pruning only the conv layers of Conv-2/4/6 raises accuracy and learning speed more than pruning FC layers only, but removes few parameters since FC layers hold 99%, 89% and 35% of them [A1, A2, A3] (App. H.6, p. 36, Fig. 37).
- C14: The authors state that the sparse architectures found are not optimised for modern libraries or hardware; structured pruning is left to future work [A3] (Sec. 6, p. 9).

## Implementation notes

- Per-network settings (iterations, batch, optimiser, per-layer pruning rates) are in the architecture table (source: Fig. 2, p. 3)
- Adam rate 0.0012 for Lenet, 0.0002 (Conv-2), 0.0003 (Conv-4, Conv-6); Gaussian Glorot initialisation (source: App. G.2, App. H.2, pp. 24-31)
- The conv-net trials in the main body are averaged over five runs (source: App. H.1, p. 29)

## Limitations / open questions

- Iterative pruning needs 15 or more consecutive trainings per trial, so ImageNet was not tried (Sec. 6, p. 9).
- Deeper nets need warmup or low rates, unexplained (Sec. 6, p. 10).
- The conjecture that SGD seeks out and trains well-initialised subnetworks is untested (Sec. 1, p. 3, Sec. 5, p. 9).
- No wall-clock, FLOP or memory measurement: sparsity here is a parameter count only (reader's observation).
- Open question: nothing is tested on reinforcement learning or distillation targets (reader's question).

## Related

- related [[han2016compression]]: the magnitude pruning heuristic, there used for storage
- related [[li2017pruning]]: its from-scratch result is quoted here; tickets show sparse nets trainable with the original initialisation

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
