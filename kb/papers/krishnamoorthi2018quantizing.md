---
id: krishnamoorthi2018quantizing
title: "Quantizing deep convolutional networks for efficient inference: A whitepaper"
authors: [Raghuraman Krishnamoorthi]
year: 2018
venue: arXiv preprint (v1 read)
url: https://arxiv.org/abs/1806.08342
arxiv: 1806.08342
doi:
pdf_sha256: 9ae4c5fa1c2267465870b6c7d64ec3c03787b0ae4a3bbf90a8ffdc1a63c3038a
tags: [model-compression, quantization, quantization-aware-training, post-training-quantization, latency, on-device]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# Quantizing deep convolutional networks for efficient inference: A whitepaper

## TL;DR

A practical guide to 8-bit quantization of CNNs: per-channel weights and per-layer activations work
after training, quantization-aware training closes most of the rest, and a Pixel 2 CPU core runs
integer models about 1.5-2.6x faster than float (a Qualcomm DSP about 7-10x).

## Problem

Edge devices need smaller, faster and lower-power models; the paper surveys quantization choices and
gives recommended practice (Sec. 1, pp. 3-4).

## Method

- Uniform affine (scale and zero-point) or symmetric quantizers; per tensor ("per-layer") or per
  conv kernel ("per-channel") for weights, per-layer only for activations (Sec. 2.1-2.6, pp. 4-8).
- Post-training: quantize weights only (no data), or weights and activations with calibration data,
  about 100 mini-batches (Sec. 3.1, pp. 8-10).
- Quantization-aware training: simulated quantization with a straight-through estimator, float weights
  updated, batch norm folded with a correction and later frozen (Sec. 2.4, p. 6, Sec. 3.2, pp. 13-20).
- Accuracy is ImageNet top-1 under simulated quantization (Sec. 3.1.3, p. 10).

## Assumptions

- A1: Convolutional image networks (MobileNet, NASNet-Mobile, Inception v3, ResNet), mostly ImageNet classification (Table 1, p. 10).
- A2: Accuracy comes from simulated quantization (Sec. 3.1.3, p. 10).
- A3: Latency is on one large core of a Google Pixel 2, or its Qualcomm DSP through Android NN-API, with integer kernels available (Sec. 6, p. 28, Table 7, p. 29).
- A4: Quantization-aware training fine-tunes a float checkpoint with SGD at step size 1e-5 (Sec. 3.2.3, p. 20).

## Claims

- C1: Quantizing weights to 8 bits cuts model size 4x with negligible accuracy loss and needs no data; the loss is small only with the right granularity (see C2) [A1, A2] (Sec. 1, p. 4, Sec. 3.1.1, p. 8).
- C2: After training, asymmetric per-layer weight quantization destroys MobileNets (top-1 0.001 for v1 and v2 against 0.709 and 0.719) while ResNets and Inception v3 stay near float [A1, A2] (Table 2-3, p. 11).
- C3: Post-training weights and activations at 8 bits with asymmetric per-channel weights are within 2.2 points of float on the 9 networks of Table 3 (MobileNet v1 0.703 against 0.709, v2 0.697 against 0.719); symmetric per-channel loses 11.8 points on MobileNet v1 (0.591) [A1, A2] (Table 3, p. 11).
- C4: Almost all the loss comes from weight quantization: activations alone at 8 bits stay close to float [A1, A2] (Sec. 3.1.3, p. 13, Table 3, p. 11).
- C5: Per-layer weight quantization fails mainly because folded batch norm gives kernels in one layer very different ranges [A1] (Sec. 3.1.3, p. 13, App. A, pp. 35-36).
- C6: Quantization-aware training brings even asymmetric per-layer 8-bit close to float (MobileNet v1 0.70 against 0.709; largest gap in Table 4 is 1.8 points, ResNet-v2-152) [A1, A2, A4] (Table 4, p. 21).
- C7: At 4-bit weights with 8-bit activations, per-channel fine-tuned networks reach 0.65 (MobileNet v1), 0.62 (v2), 0.732 (ResNet-v1-50), against 0.001, 0.001, 0.54 after training only [A1, A2, A4] (Table 5, p. 23).
- C8: 4-bit activations (8-bit weights) lose more than 4-bit weights: e.g. ResNet-v1-50 0.58 against 0.732, NASNet-Mobile 0.40 against 0.70, both fine-tuned; the granularities differ, so the author calls it not a fair comparison [A1, A2, A4] (Table 6, p. 23, Sec. 3.2.4, p. 22).
- C9: Fine-tuning a float checkpoint gives better quantized accuracy than quantized training from scratch (MobileNet v1 at width 0.5) [A1, A2] (Sec. 4, Fig. 13, pp. 24-25).
- C10: Stochastic quantization underperforms deterministic; exponential moving averages of weights can hurt quantized accuracy [A1, A2] (Sec. 4, Fig. 12, Fig. 15, pp. 24-27).
- C11: Replacing ReLU6 with ReLU in MobileNet v1 gains about 1-2 points at widths 0.25 and 0.5 but is about level or slightly worse at 0.75 and 1.0 [A1, A2] (Fig. 16, p. 28).
- C12: Moving to 4-bit per-channel weights on a wider MobileNet can cut model size a further 25% at almost the same accuracy [A1, A2] (Sec. 5, Fig. 17, pp. 28-29).
- C13: Pixel 2 single large core, float to 8-bit, ms: MobileNet v1 155 to 68, v2 105 to 63, v1 SSD 312 to 152, Inception v3 1391 to 536, ResNet-v1-50 874 to 440, v2-50 1667 to 1145, v1-152 2581 to 1274, v2-152 4885 to 3240 [A1, A3] (Table 7, p. 29).
- C14: On the Qualcomm DSP (HVX, NN-API) quantized MobileNet v1 and v2 take 16 and 15.5 ms [A1, A3] (Table 7, p. 29).

## Implementation notes

- Weight ranges are the actual min and max, activation ranges a moving average over batches (source: Sec. 2.5, p. 8)
- Model added and concatenated inputs' rescaling in training, and put no fake quantization between an add and its fused ReLU (source: Sec. 3.2.1, p. 15)
- Freeze batch-norm moving statistics after enough steps (about 200k and 300k in the two experiments) (source: Sec. 3.2.2, p. 20)
- The tf.contrib.quantize calls shown are TensorFlow 1; use the target runtime's current tools (source: assumption)

## Limitations / open questions

- Internal inconsistency: the summary says 2-3x CPU speed-up and almost 10x on DSPs; Table 7's ratios are 1.5-2.6x on CPU and 6.8x (v2) to 9.7x (v1) on the DSP (p. 28, p. 29).
- Internal inconsistency: the abstract gives within 2% of float after training and a 1% gap with training; Tables 3 and 4 have 2.2 and 1.8 points (p. 3, p. 11, p. 21).
- Internal inconsistency: Sec. 3.1.3 says asymmetric per-layer weight-only quantization is the most accurate; Table 2 shows per-channel is (pp. 10-11).
- The 4-bit and many comparisons are plots or simulated; no 4-bit latency is measured (reader's observation).
- Timings are 2018 kernels; nothing on current phone CPUs or GPUs (reader's observation).

## Related

- extends [[jacob2018quantization]]: same affine scheme, adds per-channel weights, more networks and revised batch-norm handling
- related [[han2016compression]]: cited for higher compression with k-means quantization
- uses [[howard2017mobilenets]]: MobileNet v1 is a main test network
- uses [[sandler2018mobilenetv2]]: MobileNet v2 is a main test network
- related [[hinton2014distilling]]: cited for training a larger model first as a teacher

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
