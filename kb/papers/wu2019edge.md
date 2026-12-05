---
id: wu2019edge
title: "Machine Learning at Facebook: Understanding Inference at the Edge"
authors: [Carole-Jean Wu, David Brooks, Kevin Chen, Douglas Chen, Sy Choudhury, Marat Dukhan, Kim Hazelwood, Eldad Isaac, Yangqing Jia, Bill Jia, Tommer Leyvand, Hao Lu, Yang Lu, Lin Qiao, Brandon Reagen, Joe Spisak, Fei Sun, Andrew Tulloch, Peter Vajda, Xiaodong Wang, Yanghan Wang, Bram Wasti, Yiming Wu, Ran Xian, Sungjoo Yoo, Peizhao Zhang]
year: 2019
venue: HPCA 2019 (Facebook Research copy read)
url: https://research.facebook.com/publications/machine-learning-at-facebook-understanding-inference-at-the-edge/
arxiv:
doi:
pdf_sha256: bb5bc5dc88dd4419713f315da35aee8b4f9474e07436d9a944a6606be7e9b541
tags: [on-device, mobile-hardware, latency, performance-variability, quantization, digital-signal-processor, mobile-gpu, thermal-throttling, deployment]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# Machine Learning at Facebook: Understanding Inference at the Edge

<!-- Copy read: the open PDF "…-v2.pdf" linked from the Facebook (Meta) Research publication page
(14 pages: main text pp. 1-13, references from p. 13 to p. 14; no appendix). Licence: none stated
on the PDF; the note paraphrases and copies no figures. -->

## TL;DR

Facebook app data (about 2018): Android inference is nearly all on CPUs, mostly old A53/A7 cores;
median Android GPU peak FLOPS equals the CPU's. On one VR SoC the same int8 models average 1.91x
faster on the Hexagon DSP than the CPU; on pose estimation the CPU throttles, the DSP holds up.

## Problem

Moving inference onto phones and headsets has to cope with very diverse hardware and software,
which datacentre practice and lab benchmarks do not show (Sec. 1, p. 1, p. 2).

## Method

- Survey of the devices running the Facebook app: SoC shares, CPU core ages and clusters, CPU and
  GPU theoretical peak FLOPS, graphics API support (Sec. 2, pp. 2-5).
- Description of the stack: Caffe2 and PyTorch 1.0; backends NNPACK (fp32, NCHW, Winograd or FFT
  convolution) and QNNPACK (int8, NHWC, direct convolution) on CPU, fp16 on iOS GPU, int8 BoltNN on
  Android DSP (Sec. 3, Sec. 4, pp. 5-7, Fig. 6).
- Smartphone case study: int8 against fp32, and two models across phone tiers (Sec. 4, pp. 7-9).
- VR case study (Oculus): five int8 models on CPU and DSP of one SoC with 4 Cortex-A73, 4
  Cortex-A53 and a Hexagon 620 DSP; the four A73 cores run the models, CPU at maximum performance
  level (Sec. 5.1, p. 9).
- Production latency variability of one CNN layer across iPhone SoCs (Sec. 6, pp. 10-11).

## Assumptions

- A1: The device population is that of the Facebook app's users around 2018 (Sec. 2, p. 2, Fig. 3)
- A2: CPU against GPU comparisons across phones are of theoretical peak FLOPS, not measured
  inference (Sec. 2.3, p. 3, Fig. 4)
- A3: DSP results are for one headset-style SoC (4×A73 + 4×A53, Hexagon 620), int8 models,
  PyTorch 1.0 CPU backend and BoltNN DSP backend (Sec. 5.1, p. 9)
- A4: The models are vision and action-segmentation CNNs of Facebook's products (Sec. 4, p. 7,
  Sec. 5.1, p. 9, Table 1)
- A5: Mobile CPU kernels are NNPACK (fp32) and QNNPACK (int8) on ARM with NEON
  (Sec. 3.4, p. 7, footnote 4)
- A6: Variability data come from deployed iPhones (A6-A11), for the most time-consuming
  convolution layer of one key model (Sec. 6.1, p. 10, Sec. 6.2, p. 11)

## Claims

- C1: Over two thousand SoCs run the app; the commonest has under 4% share, only 30 have over 1%
  (51% together), and the top 50 cover 65% [A1] (Sec. 2.1, p. 2, Fig. 2, p. 3)
- C2: 72% of primary CPU cores in use were designed over six years earlier; Cortex-A53 is over 48%
  of mobile processors and Cortex-A7 over 15% [A1] (Sec. 2.2, p. 3, Fig. 3)
- C3: 99.9% of Android devices are multicore and 98% have at least 4 cores; about half the SoCs
  have two CPU clusters, with no cache shared between clusters, so Facebook targets the
  high-performance cluster [A1] (Sec. 2.2, p. 3)
- C4: On the median Android device the GPU's theoretical GFLOPS only equal the CPU's; 23% of SoCs
  have a GPU at least 2x the CPU and only 11% 3x [A1, A2] (Sec. 2.3, p. 3, p. 4, Fig. 4)
- C5: Realised mobile GPU performance is further limited by memory bandwidth: no dedicated
  high-bandwidth memory, and the controller is typically shared with the CPU [] (Sec. 2.3, p. 4)
- C6: On Android nearly all inference runs on CPUs, for GPU performance and programmability
  reasons; overall only a small fraction of inference uses mobile GPUs [A1] (Sec. 2.3, p. 3, Sec. 7, p. 12, Sec. 1, p. 2)
- C7: Compute DSPs are in only 5% of the Qualcomm-based SoCs the apps run on, most DSPs lack vector
  instructions, and few NPUs exist, fewer programmable by third parties [A1] (Sec. 2.4, p. 4)
- C8: Android GPU APIs are fragile: a notable share of devices ship a broken OpenCL driver (worst
  case 1% crash on loading it); OpenGL ES 3.0+ is on 83%, ES 3.1+ (compute shaders) on 52%,
  Vulkan on under 36% [A1] (Sec. 2.5, p. 4, p. 5, Fig. 5)
- C9: On iOS, 95% of devices support Metal and GPU peak is about 3-4x the CPU's; Facebook runs
  several models on iOS GPUs [A1, A2] (Sec. 2.5, p. 5)
- C10: Mobile SoCs span single-digit to a few hundred GFLOPS, against up to several TFLOPS for
  cloud server CPUs; peak performance varies by over an order of magnitude and is widely spread
  for every SoC release year 2013-2016 [A1, A2] (Sec. 3.3, p. 6, p. 1, Fig. 1)
- C11: QNNPACK outperforms other state-of-the-art implementations by about 2x on average over a
  variety of smartphones [A5] (Sec. 3.4, p. 7)
- C12: int8 does not speed up every model: a U-Net person segmentation model (small 3×3 spatial
  extent) is slower than fp32 on low- and high-end Android, since quantised code loses Winograd
  and needs 8-to-16-bit extension; style transfer (few channels, large resolution) "responds much
  better", reduced memory bandwidth compensating the loss of Winograd; a ShuffleNet-derived model
  (grouped 1×1, depthwise 3×3) improves substantially [A4, A5] (Sec. 4.1, p. 8)
- C13: A phone's performance tier does not always predict inference speed: the newest low-end
  generation is competitive with mid-end phones on both tested models [A4]
  (Sec. 4.3, p. 8, p. 9, Fig. 7)
- C14: Relative to the first low-end generation, the newest high-end one speeds Mask R-CNN 5.62x
  and the newest low-end 1.78x; the ShuffleNet classifier gains less on high-end phones
  [A4] (Sec. 4.3, p. 8, p. 9, Fig. 7)
- C15: DSP beats CPU on all five VR models, 1.91x on average (1.17x to 2.90x)
  [A3, A4] (Sec. 5.2, p. 9, p. 10, Fig. 8)
- C16: The DSP's gain shrinks for memory-bound layers (depthwise and grouped convolutions), which
  need layout transformations on wide (over 128B) vectors; remote calls also flush the L2 cache
  [A3] (Sec. 5.2, p. 10)
- C17: On the pose-estimation model the CPU draws twice the DSP's power at first; thermal
  throttling then lowers CPU FPS to 10, while it still draws 18% more power than the DSP
  [A3] (Sec. 5.2, p. 10, Fig. 9)
- C18: DSP use costs engineering: models must be quantised (possibly with substantial accuracy
  loss), operators ported to fixed point and layouts tuned, and code signed and whitelisted by
  vendors [] (Sec. 5.2, p. 10, Sec. 7, p. 12)
- C19: Accelerators are adopted mainly for power efficiency and predictable run time, speed being
  secondary [] (Sec. 1, p. 2, Sec. 7, p. 12)
- C20: Mobile GPUs and even DSPs are less than 9x faster than mobile CPUs, against a usual 60-100x
  server GPU-CPU gap [A1, A2] (Sec. 7, p. 12)
- C21: Latency varies widely in production, even on the same SoC generation with the same software,
  with many outliers; in the in-house phone lab variability is usually under 5%
  [A6] (Sec. 6.1, p. 10, p. 11, Fig. 10)
- C22: On A11 the layer's time is described as approximately Gaussian, mean 2.02 ms and standard
  deviation 1.92 ms [A6] (Sec. 6.2, p. 11, Fig. 11)
- C23: The much higher production variability is likely due to concurrent apps and background
  activity, ambient and surface temperature (throttling), process variation and battery ageing
  [A6] (Sec. 6.1, p. 11)
- C24: Mobile benchmarks should report the spread (average, maximum, minimum, standard deviation),
  not only the mean, and be backed by in-field studies [] (Sec. 6.2, p. 11)
- C25: VR needs a steady 30-60 FPS, several cameras and models, so on the order of many hundreds of
  inferences per second [] (Sec. 5, p. 9)
- C26: Because Facebook's focus is end-user usability, most mobile accelerators are unlikely to be used
  unless the performance gain is significant (e.g. 50x) and reached with better tools and
  infrastructure [] (Sec. 7, p. 12)
- C27: Minimising power consumption remains a major optimisation goal that only specialised
  hardware can address, even though mobile inference runs on CPUs while GPUs and DSPs are
  available [] (Sec. 7, p. 13)
- C28: Mid-end SoCs typically have CPUs 10-20% slower than high-end ones, while the gap between
  mobile GPUs of the performance tiers is 2-4x [A1] (Sec. 2.3, p. 4)

## Implementation notes

- VR models, relative MACs / weights: hand tracking (U-Net) 10x/1x; classification-1 (GoogLeNet)
  100x/1x; classification-2 (ShuffleNet) 10x/2x; pose (Mask R-CNN) 100x/4x; action segmentation
  (TCN) 1x/1.5x. Relative only: no absolute sizes or input resolutions (source: Table 1, p. 9)
- Inferences per second, CPU / DSP, read from the log-scale bar chart (approximate, about ±5%):
  hand tracking 210/610; classification-1 86/190; classification-2 67/79; pose 14/22; action
  segmentation 1300/2150. The ratios agree with C15 (source: Fig. 8, p. 9, reader's reading)
- Pose model over about 500 s, read from the plot: DSP stays near 20 FPS and 2.5 W; CPU starts
  near 13 FPS and 5 W, ending near 10 FPS (source: Fig. 9, p. 10, reader's reading)
- Mobile weights may be k-means quantised to 5 or 6 bits for download; some models run with 8-bit
  fixed point (source: Sec. 4.2, p. 8)
- Thread count is matched to the high-performance cluster's core count (source: Sec. 2.2, p. 3)
- cpuinfo library for reading SoC details (source: footnote 2, p. 2)

## Limitations / open questions

- A snapshot of 2018 hardware and drivers; the authors expect NPUs and programmable interfaces to
  spread (Sec. 7, p. 13).
- No NPU is timed. DSP numbers exist only as plotted bars for one SoC, and latency is not given in
  ms for any model (reader's observation).
- No accuracy figures for any quantised or deployed model.
- The introduction gives only a looser bound (under 20% of SoCs with a GPU 3x the CPU) than the
  11% of Sec. 2.3 and p. 2's bullet (p. 2, p. 4).
- The causes of production variability (C23) are not isolated experimentally (reader's
  observation) (p. 11).
- Fig. 10's axis reads 10^3-10^5 "ms" for one layer, while Fig. 11 gives 2.02 ms on A11; the
  Fig. 10 unit is probably wrong (reader's inference) (p. 11).
- A standard deviation (1.92 ms) close to the mean (2.02 ms) fits a skewed distribution better
  than a Gaussian, and Fig. 11 shows a long right tail (reader's observation) (p. 11).
- Open question: how much of this CPU-first picture still holds on current phones with NPUs?

## Related

- uses [[ronneberger2015unet]]: U-Net underlies the segmentation and hand-tracking models.
- uses [[han2016compression]]: a Deep Compression-like pipeline shrinks downloaded models.
- uses [[zhang2018shufflenet]]: ShuffleNet underlies one of its classification models.
- related [[jacob2018quantization]]: cited for quantisation-aware training.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
