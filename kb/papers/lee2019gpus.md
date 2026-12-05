---
id: lee2019gpus
title: "On-Device Neural Net Inference with Mobile GPUs"
authors: [Juhyun Lee, Nikolay Chirkov, Ekaterina Ignasheva, Yury Pisarchyk, Mogan Shieh, Fabio Riccardi, Raman Sarokin, Andrei Kulik, Matthias Grundmann]
year: 2019
venue: CVPR 2019 workshop (Efficient Deep Learning for Computer Vision)
url: https://arxiv.org/abs/1907.01989
arxiv: 1907.01989
doi:
pdf_sha256: 26f7c2e7c66f4c82ece76e84e537215ef3bd27c52ed7830b26553eb64ed90e63
tags: [mobile-gpu, inference-engine, tflite, mobile-latency, thermal-throttling, npu, on-device]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# On-Device Neural Net Inference with Mobile GPUs

<!-- Copy read: arXiv v1 (9 pages, no appendix). Licence: arXiv's non-exclusive distribution
licence (abstract page); the note paraphrases and copies no figures. -->

## TL;DR

Design of the TensorFlow Lite GPU delegate (OpenGL ES 3.1 compute shaders, Metal): 2.3 ms for
MobileNet v1 on an iPhone Xs and 12.5 ms on a Pixel 3, generally 2-9× faster than TFLite on CPU,
often memory-bandwidth bound, and slower on some phones once they heat up.

## Problem

CPU inference on phones competes with the app, drains the battery and throttles; NPUs were in only
a small share of devices, and vendor SDKs don't carry over between chips. A GPU engine on open
standards reaches nearly every phone (Abstract, Sec. 1, p. 1, Sec. 2, p. 2).

## Method

- A TFLite delegate runs the supported sub-graphs on the GPU; other operators fall back to the CPU.
  The graph is first cleaned (PAD merged, identity ops removed) (Sec. 3.1, p. 2, Fig. 1, p. 2).
- Needs OpenGL ES 3.1+ (Android) or Metal on iOS 9+, said to cover more than 52% of Android
  devices (Sec. 2, p. 2).
- Shaders: activations fused into convolutions, constants and uniforms baked into source,
  specialised shaders for cases such as 1×1 convolution and for some architectures (Sec. 3.2, p. 3).
- Layout PHWC4: channels in slices of 4, zero-padded, so neighbouring threads share a 64-byte cache
  line (Sec. 4, p. 3, Sec. 4.1, p. 4).
- Work-group sizes are chosen per Adreno GPU model for convolution and depthwise convolution
  (Sec. 4.2, p. 4, Table 2, p. 5).
- Intermediate tensors share buffers, assigned greedily (default) or by minimum-cost flow
  (Sec. 5, p. 5, p. 6, Alg. 1).
- Benchmarking: 10 warm-up runs skipped, mean of the next 100 (Sec. 6, p. 7).

## Assumptions

- A1: Timings are of the 2019 TFLite GPU engine (OpenGL ES on Android, Metal on iOS), which the
  authors call early-stage, against TFLite CPU (Sec. 2, p. 2, Sec. 7, p. 8)
- A2: The networks are the five convolutional vision models of Figure 7, with only
  GPU-supported operators mattering to speed (reader's inference, Sec. 6, p. 7)
- A3: The phones are the 2014-2018 models named; other GPUs and drivers may behave differently
  (reader's inference, Table 4-5, p. 7)
- A4: Latency is that of repeated inference after warm-up, excluding shader compilation (Sec. 6,
  p. 7, Sec. 3.1, p. 3)

## Claims

- C1: Peak compute, CPU (FP32) / GPU (FP16) in GFLOPS: Galaxy S5 79 / 300, S7 124 / 730, S9 270 /
  730 [A3] (Table 1, p. 1)
- C2: GPU inference is generally 2 to 9 times faster than TFLite CPU across networks and phones
  [A1, A2, A3, A4] (Sec. 6, p. 7)
- C3: MobileNet, TFLite CPU / GPU in ms: iPhone Xs 29.2 / 2.3, iPhone 7 31.8 / 6.1, iPhone 6 123 /
  32.3, Pixel 3 51.7 / 12.5, Pixel 2 75.7 / 18, Pixel 114 / 31.5 [A1, A3, A4] (Fig. 7, p. 7)
- C4: PoseNet, same phone order, CPU / GPU ms: 26.6 / 4.6, 37 / 7.4, 153 / 44.3, 62.7 / 19.6, 99.2
  / 36, 149 / 61.3. DeepLab v3: 38.4 / 6.1, 55.4 / 10.8, 203 / 69.5, 81.1 / 23.1, 125 / 36.4, 174 /
  65 [A1, A3, A4] (Fig. 7, p. 7)
- C5: MobileSSD, same order: 41.6 / 8.6, 62.4 / 13.8, 189 / 77, 106 / 27.1, 160 / 34.1, 206 / 52.4.
  Face Contours: 7.4 / 0.9, 12.2 / 2.4, 27.8 / 9.2, 11.3 / 3.1, 21 / 3, 16.7 / 3.4 [A1, A3, A4]
  (Fig. 7, p. 7)
- C6: MobileNet v1 on iOS, TFLite GPU / MPSCNN / CoreML ms: iPhone Xs 2.3 / 4.1 / 7.1, iPhone 7
  5.5 / 7.9 / 42, iPhone 6 31 / 92 / 116 [A1, A3, A4] (Table 4, p. 7)
- C7: MobileNet v1 on Android, TFLite GPU / MACE / SNPE ms: Galaxy S9 (Adreno 630) 13 / 12 / 6.9;
  Mi8 SE (Adreno 616) 35.9 / 29.6 / 20; P20 Pro (Mali G72-MP12) 13.5 / 45 / none; Pixel 2 (Adreno
  540) 18 / none / none; Pixel 3 (Adreno 630) 12.5 / none / none. SNPE doesn't run on Mali, and
  the OpenCL engines don't run on Pixels [A1, A3, A4] (Table 5, p. 7)
- C8: OpenCL engines may beat the OpenGL delegate on phones that ship OpenCL, which is not part of
  standard Android [A1] (Sec. 6, p. 7)
- C9: The GPU delegate is often bound by memory bandwidth, typically reaching only 20-40% ALU
  utilisation [A1, A3] (Sec. 6, p. 7)
- C10: iOS devices do better than the OpenGL backend, attributed to larger caches that cut memory
  I/O latency [A1, A3] (Sec. 6, p. 7)
- C11: Over about 200 s of repeated MobileNet v1 inference, thermal throttling slows some setups;
  read off the chart, iPhone Xs TFLite CPU goes from about 20 to 26-27 ms, Xs TFLite GPU from 2.4
  to 3.9, Xs MPS GPU from 4.2 to 5.6 and iPhone 7 GPU from 5.6 to 6.5-7 [A1, A3] (Fig. 8, p. 8,
  Sec. 6, p. 7)
- C12: In the same run Pixel 2 (about 18.5 ms) and Pixel 3 (about 13 ms) GPU times stay nearly flat,
  and iPhone Xs CoreML on the NPU stays at about 7-8 ms with more jitter (read off the chart)
  [A1, A3] (Fig. 8, p. 8)
- C13: Shader compilation at initialisation takes from a few milliseconds to seconds, paid once
  until the cache is invalidated (app update, reboot and the like) [A1] (Sec. 3.1, p. 3)
- C14: Work-group size matters by GPU: Mali gains typically under 5% from tuning, Adreno up to 30%,
  and a wrong choice can slow Adreno 5-7 times [A1, A3] (Sec. 4.2, p. 4, p. 5)
- C15: CONV_2D and DEPTHWISE_CONV make up nearly 90% of a convolutional network's workload [A2]
  (Sec. 4.2, p. 5)
- C16: Intermediate-tensor memory in MB, naive / greedy / min-cost flow: MobileNet 9.6 / 2.3 / 2.7,
  MobileNetV2 13.2 / 4.0 / 3.8, DeepLabV3 24.3 / 3.6 / 4.2; neither smart method always wins [A1]
  (Table 3, p. 6)
- C17: For GPU-friendly networks: RESHAPE costs far more on GPU than CPU; channel counts cost in
  steps of 4 (5 channels cost twice 4 and about the same as 8); RGBA input and output avoid
  copies [A1] (Sec. 7, p. 8)
- C18: Real-time pipelines should avoid CPU-GPU synchronisation and keep tensors in GPU textures or
  buffers; spin-waiting gets results soonest, suspending the thread saves most power [A1]
  (Sec. 3.2, p. 3, Sec. 6, p. 7)

## Implementation notes

- Adreno work groups (x, y, z), CONV_2D / depthwise: 630 (4,8,4) / (4,4,8); 540 (8,2,2) / (8,8,2);
  510 (8,4,4) / (8,4,4); 509 (8,4,8) / (8,4,2); 50X and 4XX (8,4,8) / (8,4,8). Said to give times
  in the top 10% (source: Sec. 4.2, Table 2, p. 5)
- The paper doesn't state, for any latency: precision (float or quantised, FP16 or FP32), CPU
  thread count, batch size, input resolution or model width (source: Sec. 6, p. 7)
- Treat MobileNet as 1.0 width at 224 input, float, batch 1 (source: assumption)
- Greedy allocation: walk operators in order, give each intermediate output the free buffer closest
  in size (growing it if needed), and free a buffer after its last consumer (source: Alg. 1, p. 5,
  Sec. 5, p. 6)
- SoCs of the iPhones and Pixels are not named (source: Table 4-5, p. 7)

## Limitations / open questions

- The engine was early-stage; OpenCL and Vulkan backends and more operators (recurrent networks)
  were future work (Sec. 7, p. 8)
- The text's 2-9× range doesn't cover Figure 7: iPhone Xs MobileNet is 29.2 / 2.3, about 12.7×
  (reader's computation, Fig. 7, p. 7)
- Figure 7 and Table 4 disagree for MobileNet on GPU: iPhone 7 6.1 vs 5.5 ms, iPhone 6 32.3 vs 31
  (Fig. 7, Table 4, p. 7)
- Figure 8 starts iPhone Xs TFLite CPU at about 20 ms for MobileNet v1, while Figure 7 gives 29.2
  ms for MobileNet on the same phone; the paper doesn't explain the gap (Fig. 7, p. 7, Fig. 8, p. 8)
- No FLOPs or parameter counts are given, so the paper says nothing about how well they predict
  GPU latency (reader's observation, Sec. 6, p. 7)
- The one NPU measurement is the Figure 8 CoreML curve; its precision and the share of operators
  actually on the NPU are not stated (reader's observation, Fig. 8, p. 8)
- Open question: how much of a 16.7 ms frame is left when the GPU also renders a game?

## Related

- related [[howard2017mobilenets]]: MobileNet v1 is the main benchmark network.
- related [[sandler2018mobilenetv2]]: cited, and measured for buffer memory.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
