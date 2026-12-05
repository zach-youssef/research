---
id: jacob2018quantization
title: Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference
authors: [Benoit Jacob, Skirmantas Kligys, Bo Chen, Menglong Zhu, Matthew Tang, Andrew Howard, Hartwig Adam, Dmitry Kalenichenko]
year: 2018
venue: CVPR 2018 (arXiv v1 read)
url: https://arxiv.org/abs/1712.05877
arxiv: 1712.05877
doi:
pdf_sha256: 049f08b194f03bb401e96c841708da3b71ae0924261224bc34444ebdc41ff675
tags: [model-compression, quantization, quantization-aware-training, integer-inference, mobilenet, latency, on-device]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference

## TL;DR

8-bit weights and activations with integer-only inference, trained with simulated quantization. Models
are 4x smaller and, on phone CPUs, MobileNets get a better latency-accuracy trade-off than float
(face detection close to 2x faster for about 2 points of precision).

## Problem

Much quantization work compresses over-parameterised nets or does not show speed-ups on real hardware
(Sec. 1, p. 1).

## Method

- Affine scheme r = S(q - Z) with one scale and zero-point per array; uint8 weights and activations,
  int32 biases and accumulators; the float multiplier S1·S2/S3 becomes a fixed-point multiply and
  shift (Sec. 2, pp. 2-4, Eq. 1-11).
- Quantization-aware training: weights stay float, the forward pass simulates rounding ("fake
  quantization"); weight range is min/max, activation ranges are moving averages; activation
  quantization may be off for the first 50k to 2M steps (Sec. 3, p. 5, Alg. 1).
- Batch-norm parameters are folded into the weights before quantizing them (Sec. 3.2, p. 6, Eq. 14).
- Runtime: gemmlowp for 8-bit, Eigen for float; the scheme is TensorFlow Lite's (Sec. 4, p. 6, footnote 1).

## Assumptions

- A1: Latency is measured on ARM CPU cores of Qualcomm Snapdragon 835 and 821 phones, not GPU or NPU (Sec. 4.2, p. 7, App. D.4, p. 13).
- A2: The runtime has efficient integer matrix multiplication (gemmlowp, NEON) and the float baseline uses Eigen (Sec. 4, p. 6, App. B, p. 11).
- A3: Models are retrained with simulated quantization; they are not only converted after training (Sec. 3, p. 5).
- A4: The models are convolutional vision networks (ResNet, Inception v3, MobileNet) (Sec. 4, pp. 6-8).

## Claims

- C1: Simple post-training quantization works well enough for large models but causes significant accuracy drops for small ones, through per-channel weight ranges differing over 100x and outlier weights; no table quantifies this [A4] (Sec. 3, p. 5).
- C2: Integer-quantized ResNet-50/100/150 on ImageNet score 74.9%, 76.6%, 76.7% against float 76.4%, 78.0%, 78.8% [A3, A4] (Table 4.1, p. 6).
- C3: Inception v3 loses more: ReLU6 78.4% float, 75.4% 8-bit, 75.0% 7-bit; ReLU 78.3%, 74.2%, 73.7% [A3, A4] (Table 4.3, p. 7).
- C4: Integer MobileNets reach higher ImageNet accuracy than float ones at equal latency; on Snapdragon 835 LITTLE cores at the 33 ms real-time budget the gap is about 10% [A1, A2, A3, A4] (Sec. 4.2.1, p. 7, Fig. 1.1c, p. 2).
- C5: The benefit depends on how fast the chip's float arithmetic is: on Snapdragon 821 the latency reduction is less noticeable [A1, A2] (Sec. 4.2.1, p. 7, Fig. 4.2).
- C6: COCO MobileNet SSD, one thread on Snapdragon 835: at full width mAP 22.1 to 21.7, LITTLE 778 to 687 ms, big 370 to 272 ms; at half width 16.7 to 16.6, 270 to 146 ms, 121 to 61 ms [A1, A2, A3, A4] (Table 4.4, p. 8).
- C7: Face detection, one thread, float to 8-bit: LITTLE 711 to 372, 233 to 134, 100 to 67 ms and big 337 to 154, 106 to 56, 44 to 28 ms at width 100%, 50%, 25% [A1, A2, A3, A4] (Table 4.6, p. 8).
- C8: The face detector's precision falls from 68% to 66%, 65% to 62% and 56% to 54%, recall by at most 1 point [A3, A4] (Table 4.5, p. 8).
- C9: The 25% detector runs at 28 ms (about 36 fps) on one big core when quantized, against 44 ms (23 fps) in float [A1, A2, A3, A4] (Sec. 4.2.3, p. 8).
- C10: Four threads speed quantized face detection by 1.5x to 2.2x over one, more for larger models [A1, A2] (Sec. 4.2.3, Table 4.6, p. 8).
- C11: On face attributes, weights are more sensitive to low bit depth than activations, 8 and 7 bits are close to float (-0.3% to -1.8% relative), and equal weight and activation depths are preferable at equal total [A3, A4] (Table 4.7-4.8, p. 9).
- C12: The scheme gives 4x smaller models [] (Sec. 5, p. 9).

## Implementation notes

- Keep int8 weights in [-127, 127] so NEON can accumulate two products in int16 (source: Sec. 3.1, p. 5, App. B, p. 11)
- Use correctly rounding fixed-point multiply and round-half-away-from-zero shifts (source: App. B, p. 11)
- The training API shown (tf.contrib.quantize) is TensorFlow 1 and has since been replaced; use the target runtime's current tooling (source: assumption)

## Limitations / open questions

- Figures 1.1c, 4.1 and 4.2 give the MobileNet latency-accuracy points only as plots (p. 2, p. 7).
- Internal inconsistency: Sec. 4.1.1 says integer ResNets are within 2% of float, but ResNet-150 differs by 2.1 points (Table 4.1, p. 6).
- Sec. 4.2.3 summarises "close to 2x" latency reduction; Table 4.6 single-thread ratios run from about 1.5x (25% width) to 2.2x (p. 8).
- Fused activations are limited to clamps such as ReLU and ReLU6 (Sec. 2.4, p. 4).
- Open question: how this compares on current phones with fast float16 paths, GPUs or NPUs (reader's question).

## Related

- related [[han2016compression]]: quantizes weights for storage only

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
