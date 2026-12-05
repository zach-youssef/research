---
id: han2015connections
title: Learning both Weights and Connections for Efficient Neural Networks
authors: [Song Han, Jeff Pool, John Tran, William J. Dally]
year: 2015
venue: NIPS 2015 (arXiv v3 read)
url: https://arxiv.org/abs/1506.02626
arxiv: 1506.02626
doi:
pdf_sha256: f098da6a7573c9ae620a724d7c14281bb408ad7a18b7c3ac186c5828cba9340f
tags: [model-compression, pruning, unstructured-pruning, iterative-pruning, sparsity, convolutional-network]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# Learning both Weights and Connections for Efficient Neural Networks

## TL;DR

Train, prune small-magnitude weights, retrain the survivors, and repeat: AlexNet keeps 1/9 and VGG-16
1/13 of its parameters with no ImageNet accuracy loss. Computation savings are counted (3x and 5x),
not timed: no inference speed or energy is measured.

## Problem

Large networks cost storage, memory bandwidth and energy, mostly through off-chip DRAM access, which
is too much for mobile devices; the architecture is also fixed before training (Sec. 1, pp. 1-2).

## Method

- Three steps: train to learn which connections matter, remove all weights below a threshold, retrain
  the sparse network; the last two may repeat (Fig. 2, Sec. 3, p. 3, Sec. 3.4, p. 4).
- L2 regularisation is used; the retraining dropout rate is scaled down as
  D_r = D_o sqrt(C_ir / C_io), with C the layer's connection count after and before pruning
  (Sec. 3.1-3.2, Eq. 2, p. 3).
- Survivors keep their trained values; when FC layers are pruned, conv layers are frozen during
  retraining, and the reverse (Sec. 3.3, pp. 3-4).
- Neurons left with no inputs or outputs end up fully disconnected during retraining (Sec. 3.5, p. 4).
- Caffe with a mask over pruned weights; threshold = a quality parameter times the standard deviation
  of the layer's weights; experiments on Titan X and GTX980 GPUs (Sec. 4, p. 4).
- Per-layer thresholds follow a layer-by-layer sensitivity analysis (Sec. 5, p. 7).

## Assumptions

- A1: The starting network is a trained image classifier of the LeNet (MNIST), AlexNet or VGG-16 (ImageNet) kind (Sec. 4, p. 4).
- A2: The network can be retrained on its training data after pruning, possibly over several rounds and for longer than the original training (Sec. 3.4, p. 4, Sec. 4.2, p. 5).
- A3: These networks hold most of their parameters in fully connected layers (reader's inference, Table 4-5, p. 6).
- A4: Counted operations can be skipped both for pruned weights and for zero activations, which needs software or hardware that exploits both (reader's inference, Table 2-4, pp. 5-6).

## Claims

- C1: Without accuracy loss: LeNet-300-100 267K to 22K parameters (12x; top-1 error 1.64% to 1.59%), LeNet-5 431K to 36K (12x; 0.80% to 0.77%), AlexNet 61M to 6.7M (9x; top-1 42.78% to 42.77%, top-5 19.73% to 19.67%), VGG-16 138M to 10.3M (13x; top-1 31.50% to 31.34%, top-5 11.32% to 10.88%) [A1, A2, A3] (Table 1, p. 4).
- C2: Counted floating-point operations fall less than parameters, except on LeNet-300-100: required FLOPs are 8% of the original for LeNet-300-100, 16% for LeNet-5, 30% for AlexNet (3x) and 21% for VGG-16 (5x) [A1, A2, A4] (Table 2-3, p. 5, Table 4-5, p. 6).
- C3: AlexNet conv layers keep 84%, 38%, 35%, 37%, 37% of their weights against 9%, 9%, 25% for the three FC layers; the 13 VGG-16 conv layers keep 22-58% against 4%, 4%, 23% [A1, A2] (Table 4-5, p. 6).
- C4: Conv layers are more sensitive to pruning than FC layers, and the first conv layer is the most sensitive (AlexNet, layer-by-layer pruning) [A1] (Sec. 5, Fig. 6, p. 7).
- C5: Retraining is essential: without it accuracy begins dropping with 1/3 of the connections left, against 1/10 with retraining; 2x can be removed without retraining at no loss (AlexNet, top-5) [A1, A2] (Sec. 5, p. 6, Fig. 5, p. 7).
- C6: L1 regularisation gives better accuracy right after pruning, L2 better after retraining; L1 for pruning then L2 for retraining does not beat L2 for both [A1, A2] (Sec. 3.1, p. 3, Sec. 5, p. 7).
- C7: Iterative pruning raises the loss-free compression of AlexNet from 5x (one aggressive step) to 9x; accuracy begins dropping sharply only at 10x [A1, A2] (Sec. 3.4, p. 4, Sec. 5, Fig. 5, p. 7).
- C8: Pruning each weight with a probability based on its magnitude gave worse results than thresholding [A1] (Sec. 3.4, p. 4).
- C9: Keeping the surviving weights for retraining is better than re-initialising the pruned layers [A1, A2] (Sec. 3.3, p. 3).
- C10: On AlexNet, 9x network pruning (top-1 error 42.77%) compresses more at lower error than data-free pruning (1.5x, 44.40%), Fastfood-16 (3.7x, 42.90%), a naive layer cut (4.4x, 47.18%) and SVD (5x, 44.02%); of the table's other methods Collins & Kohli (4x) has 44.40%, and only Fastfood-32-AD has lower error (41.93%), at 2x [A1, A2, A3] (Table 6, p. 8).
- C11: Storing the pruned layers as sparse matrices adds 15.6% storage overhead, with relative indices of 5 bits for FC and 8 bits for conv layers [A1] (Sec. 5, p. 7).
- C12: After pruning, AlexNet and VGG weights are small enough to be stored on chip instead of in off-chip DRAM (asserted, not measured) [A1, A3] (Sec. 5, p. 8).

## Implementation notes

- Retrain learning rate: 1/10 of the original for the LeNets, 1/100 of the original initial rate for AlexNet (source: Sec. 4.1, p. 4, Sec. 4.2, p. 5)
- VGG-16 used five prune-retrain iterations (source: Sec. 4.3, p. 6)
- AlexNet took 75 hours to train and 173 hours to retrain on a Titan X (source: Sec. 4.2, p. 5)
- The quality-parameter values, per-iteration pruning amounts and epoch counts are not given; tune them on held-out performance (source: assumption)
- The tables' FLOP% for a layer matches its weight% times the previous layer's non-zero activation share, so the 3x-5x figures assume activation sparsity is exploited too (source: assumption)

## Limitations / open questions

- The method targets fixed-function sparse hardware, "given the limitation of general purpose hardware on sparse computation" (Sec. 5, p. 8).
- No inference time or energy of a pruned network is measured; the energy figures are a 45 nm per-operation table (Fig. 1, p. 2).
- Internal inconsistency: Table 5's caption says VGG-16 weights fall 12x, while Table 1, the text and its 7.5% total give 13x (p. 4, p. 6).
- Internal inconsistency: the abstract says storage and computation fall by an order of magnitude; the counted computation on AlexNet and VGG-16 falls 3x and 5x (p. 1, p. 6).
- Open question: how much of the saving survives on networks without large FC layers (reader's question).

## Related

- related [[han2016compression]]: the follow-up that adds quantization and Huffman coding to this pruning, and times pruned FC layers (this paper cites its preprint, p. 2)

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
