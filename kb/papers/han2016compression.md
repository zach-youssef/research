---
id: han2016compression
title: "Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding"
authors: [Song Han, Huizi Mao, William J. Dally]
year: 2016
venue: ICLR 2016 (arXiv v5 read)
url: https://arxiv.org/abs/1510.00149
arxiv: 1510.00149
doi:
pdf_sha256: 248044bef68e27e22384583a39d0bee743fd614d00e88a8dda6b331b5fd218d3
tags: [model-compression, pruning, unstructured-pruning, quantization, weight-sharing, huffman-coding, sparsity, latency, on-device]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# Deep Compression: Compressing Deep Neural Networks with Pruning, Trained Quantization and Huffman Coding

## TL;DR

Magnitude pruning, k-means weight sharing with retraining, then Huffman coding shrink weight storage
35x (AlexNet) to 49x (VGG-16) with no accuracy loss. The 3-4x speed-up is for pruned FC layers alone
at batch size 1; the quantized model and conv layers were not timed.

## Problem

Large CNN weight files are too big for mobile apps (AlexNet over 200 MB, VGG-16 over 500 MB), and
fetching weights from off-chip DRAM dominates energy (Sec. 1, pp. 1-2). The goal is smaller storage
and energy at the original accuracy.

## Method

- Pruning: train, remove all connections with weights below a threshold, retrain the sparse network
  (Sec. 2, p. 2). Sparse matrices are stored in CSR or CSC with relative indices; a gap too large for
  the index width gets a filler zero (Fig. 2, Sec. 2, p. 3).
- Trained quantization: per layer, k-means on the surviving weights; each connection stores a
  codebook index. Centroids are fine-tuned with the summed gradients of their members (Sec. 3, pp. 3-5,
  Eq. 2, Eq. 3). Centroids are initialised linearly between min and max (Sec. 3.2, pp. 4-5).
- Huffman coding of the weight indices and sparse-position indices, offline, no retraining (Sec. 4, p. 5).
- Evaluation: LeNet-300-100 and LeNet-5 on MNIST, AlexNet and VGG-16 on ILSVRC-2012, in Caffe, with
  masks to freeze pruned weights (Sec. 5, p. 5).

## Assumptions

- A1: The starting network is a trained over-parameterised image classifier of the LeNet, AlexNet or VGG family, with most parameters in fully connected layers (reader's inference, Sec. 5, p. 5, Sec. 6.3, p. 9).
- A2: The network can be retrained after pruning and after quantization, on its training data (Sec. 2, p. 2, Sec. 5, p. 5).
- A3: Inference is latency-bound with batch size 1, so a layer is a matrix-vector product (Sec. 6.3, p. 9).
- A4: Timed layers are the fully connected FC6, FC7, FC8 of AlexNet and VGG-16 only (Sec. 6.3, p. 9).
- A5: Timing uses unquantized pruned weights in CSR with vendor sparse kernels (MKL SPBLAS, cuSPARSE) against dense BLAS (Sec. 6.3, p. 9).
- A6: Hardware is an Intel Core i7-5930K, an NVIDIA Titan X and an NVIDIA Tegra K1 (Sec. 6.3, p. 9).

## Claims

- C1: The three stages cut weight storage without accuracy loss: LeNet-300-100 1070 KB to 27 KB (40x; top-1 error 1.64% to 1.58%), LeNet-5 1720 KB to 44 KB (39x; 0.80% to 0.74%), AlexNet 240 MB to 6.9 MB (35x; top-1 42.78% to 42.78%, top-5 19.73% to 19.70%), VGG-16 552 MB to 11.3 MB (49x; top-1 31.50% to 31.17%, top-5 11.32% to 10.91%) [A1, A2] (Table 1, p. 6).
- C2: Pruning alone cuts connections 9x on AlexNet (11% of 61M weights kept) and 13x on VGG-16 (7.5% of 138M); both LeNets keep 8% (12x) [A1, A2] (Table 2-3, p. 6, Table 4-5, p. 7).
- C3: Conv layers prune much less than FC layers on ImageNet: AlexNet conv layers keep 35-84% of weights against 9%, 9% and 25% for fc6-fc8; VGG-16 conv layers keep 22-58% against 4%, 4% and 23% [A1, A2] (Table 4-5, p. 7).
- C4: Pruning plus quantization compresses 27x on AlexNet and 31x on VGG-16; Huffman coding raises this to 35x and 49x, and typically saves 20-30% of storage [A1, A2] (Table 4-5, p. 7, Sec. 4, p. 5).
- C5: AlexNet loses no accuracy with 8-bit conv and 5-bit FC shared weights; 8/4 bits adds 0.01% top-1 error; 4/2 bits adds 1.99% top-1 and 2.60% top-5 [A1, A2] (Table 6, p. 10).
- C6: Combined pruning and quantization reaches about 3% of original AlexNet size with no accuracy loss, while either alone degrades significantly below about 8%, and SVD compresses worse [A1, A2] (Sec. 6.1, p. 7, Fig. 6, p. 8).
- C7: Quantized accuracy starts to drop at the same bit width with or without pruning; conv layers drop significantly below 4 bits, FC layers only at 2 bits [A1, A2] (Sec. 6.1, p. 7, Fig. 7, p. 8).
- C8: Linear centroid initialisation beats density-based and random initialisation at all tested bit widths except 3 [A1, A2] (Sec. 6.2, Fig. 8, p. 8).
- C9: At batch size 1, pruned FC layers run about 3x (CPU), 3.5x (GPU) and 4.2x (mobile GPU) faster than dense on average (geometric mean over six layers) [A3, A4, A5, A6] (Fig. 9, p. 9).
- C10: Per layer the batch-1 speed-up varies widely: from none (VGG-16 FC8 on CPU, 774.2 us dense against 777.3 sparse) to about 9-10x (VGG-16 FC6, FC7 on CPU); on Tegra K1, VGG-16 FC6 goes from 35427 to 4377 us [A3, A4, A5, A6] (Table 8, p. 14).
- C11: With batch size 64 the advantage mostly reverses: sparse is slower than dense for all six layers on Titan X and on the CPU, and for four of six on Tegra K1 (faster only on the two FC7 layers) [A4, A5, A6] (Table 8, p. 14, Sec. 6.3, p. 10).
- C12: At batch size 1 pruned FC layers use less energy than dense ones; the text says 3x to 7x on average [A3, A4, A5, A6] (Sec. 6.3, p. 10, Fig. 10, p. 9).
- C13: The weight-shared, relative-indexed model was not benchmarked, because off-the-shelf BLAS has no indirect codebook lookup or relative indexing; using it needs custom kernels or an ASIC [A5] (Sec. 6.3, p. 9, Sec. 8, p. 12).
- C14: After quantization, storage is split roughly half weights and half sparse indices; codebook overhead is 0.1% for AlexNet and VGG and 1.5-5.2% for the LeNets [A1] (Sec. 6.4, Fig. 11, p. 10).

## Implementation notes

- Pruning threshold values, retraining schedules and learning rates are not given; take them from Han et al. 2015 "Learning both weights and connections" (source: assumption)
- Index width: 4 bits for AlexNet and 5 for the other nets in the tables (source: Table 2-5, pp. 6-7)
- Codebook gradient: sum member gradients per cluster, scaled by the learning rate (source: Fig. 3, Eq. 3, pp. 3-5)
- For a game player on a phone, the speed result does not transfer to conv layers or to runtimes without sparse kernels; measure on the target (source: assumption)

## Limitations / open questions

- No latency for conv layers or for whole networks, and none for the quantized model (Sec. 6.3, p. 9, Sec. 8, p. 12).
- Internal inconsistency: Sec. 2 says indices use 8 bits (conv) and 5 (FC), while Sec. 5.2 and Table 4 use 4 bits for AlexNet and Table 5 uses 5 for all VGG-16 layers (p. 3, p. 6, p. 7).
- Internal inconsistency: Sec. 5.3 says the two largest VGG-16 FC layers are pruned to less than 1.6% of original size; Table 5 shows 4% of weights kept, and 1.6% is the P+Q compression rate (p. 6, p. 7).
- Internal inconsistency: the abstract and Sec. 6.3 give 3-7x energy savings, the Fig. 10 caption gives 7x (CPU), 3.3x (GPU) and 4.2x (mobile GPU) (p. 1, p. 9).
- Open question: the timings are 2016 libraries and hardware; whether unstructured sparsity speeds up anything on a current phone is not answered here (reader's question).

## Related

- none

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
