---
id: ma2018shufflenet
title: "ShuffleNet V2: Practical Guidelines for Efficient CNN Architecture Design"
authors: [Ningning Ma, Xiangyu Zhang, Hai-Tao Zheng, Jian Sun]
year: 2018
venue: ECCV 2018 (arXiv v1 read)
url: https://arxiv.org/abs/1807.11164
arxiv: 1807.11164
doi:
pdf_sha256: 1708d600d74affb7fe3c10eec52d65e524cc5fec392421d78bdc6293d3137488
tags: [convolutional-network, efficient-architecture, on-device, latency, memory-access-cost, group-convolution, image-classification, object-detection]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# ShuffleNet V2: Practical Guidelines for Efficient CNN Architecture Design

<!-- Copy read: arXiv v1 (19 pages: main text pp. 1-14, references pp. 15-16, appendix pp. 17-19).
Licence: arXiv's non-exclusive distribution licence (abstract page); the note paraphrases and
copies no figures. -->

## TL;DR

FLOPs mispredict speed: memory access, fragmentation and element-wise ops also count. Four design
guidelines, measured on a GPU and an ARM core, give ShuffleNet V2 (channel split, concat, shuffle),
which at 146M FLOPs runs 24.4 images/s on one Snapdragon 810 thread at 30.6% top-1 error.

## Problem

Efficient networks are mostly designed by FLOPs (here multiply-adds), an indirect metric. Networks
with similar FLOPs run at different speeds, because FLOPs leave out memory access cost (MAC) and
the degree of parallelism, and the same operations cost differently across platforms and libraries.
So the paper proposes measuring speed itself, on the target platform (Sec. 1, p. 1, p. 2, p. 3).

## Method

- Setup (Sec. 2, p. 3, p. 4): GPU is one GTX 1080Ti with CUDNN 7.0; ARM is a Qualcomm Snapdragon
  810 with an in-house Neon library, single thread. All optimizations (such as tensor fusion) on;
  each network evaluated 100 times and averaged.
- Speed units are throughput: GPU batches per second, ARM images per second.
- G1 (Sec. 2, p. 4, p. 5): a 1×1 convolution on an `h×w` map from `c1` to `c2` channels has FLOPs
  `B = hwc1c2` and, if the cache holds everything, `MAC = hw(c1+c2) + c1c2 ≥ 2·sqrt(hwB) + B/(hw)`
  (Eq. 1), with equality when `c1 = c2`.
- G2 (Sec. 2, p. 5): with `g` groups, `MAC = hwc1 + Bg/c1 + B/(hw)` (Eq. 2), growing with `g` at
  fixed input shape and FLOPs.
- G3: splitting a block into many small operators ("fragments") costs parallelism and adds launch
  and synchronisation overhead (Sec. 2, p. 6).
- G4: element-wise operators (ReLU, tensor add) have few FLOPs but high MAC; depthwise convolution
  is counted among them for the same reason (Sec. 2, p. 7).
- ShuffleNet V2 unit (Sec. 3, p. 8, p. 9, Fig. 3, p. 7): split `c` channels into halves; one is the
  identity, the other goes through 1×1, 3×3 depthwise and 1×1 convolutions of equal width (batchnorm
  after each, ReLU after the 1×1s); concatenate and shuffle channels. No group convolution and no
  add. The downsampling unit drops the split, convolves both branches at stride 2 and doubles the
  channels.
- Network (Table 5, p. 8): 3×3 stride-2 convolution (24 channels) and max pool; stages 2-4 with 4,
  8 and 4 units; a 1×1 convolution; global pooling and classifier. Stage widths at 0.5x / 1x / 1.5x /
  2x: (48, 96, 192) / (116, 232, 464) / (176, 352, 704) / (244, 488, 976), last convolution 1024
  except 2048 at 2x; FLOPs 41 / 146 / 299 / 591M; weights 1.4 / 2.3 / 3.5 / 7.4M.

## Assumptions

- A1: The networks are convolutional, made of 1×1, depthwise, group and pooling operations
  (reader's inference, Sec. 2, p. 4)
- A2: ARM speed is single-thread on a Snapdragon 810 with the authors' Neon implementation
  (Sec. 2, p. 3)
- A3: GPU speed is on one GTX 1080Ti with CUDNN 7.0 (Sec. 2, p. 3)
- A4: Classification speed is at batch size 8 on GPU and 1 on ARM, 224×224 input unless stated
  (Table 8, p. 14)
- A5: The MAC formulas assume a cache large enough to hold the feature maps and weights
  (Sec. 2, p. 4)
- A6: Accuracy comes from supervised ImageNet 2012 training with ShuffleNet v1's protocol, scored
  with a single centre crop (Sec. 4, p. 10, Table 8, p. 14)
- A7: Detection uses Light-Head R-CNN on COCO at 800×1200, timed on GPU at batch size 4
  (Sec. 4, p. 12, Table 7, p. 13)

## Claims

- C1: FLOPs are not an adequate predictor of speed: networks with similar FLOPs differ in speed, and
  FLOPs count only convolution, while data I/O, shuffle and element-wise operations also take
  considerable time [A2, A3] (Sec. 1, p. 2, Sec. 2, p. 4, Fig. 2, p. 3)
- C2: Run time shares (convolution / other parts): ShuffleNet v1 on GPU 50% convolution, 20% data,
  15% element-wise, 5% shuffle, 10% other; MobileNetV2 on GPU 54%, 22% data, 23% element-wise, 1%
  other; on ARM convolution is 87% and 89% [A2, A3] (Fig. 2, p. 3)
- C3: G1, equal input and output channels minimise MAC and run fastest at fixed FLOPs: at ratios
  1:1, 1:2, 1:6, 1:12, ARM images/s at ×1 are 76.2, 72.9, 69.1, 57.6 and GPU batches/s 1480, 1296,
  876, 748, for 10 stacked blocks at 56×56 [A1, A2, A3, A5] (Table 1, p. 4, Sec. 2, p. 5)
- C4: G2, more groups at fixed FLOPs run slower: for 1, 2, 4, 8 groups, ARM images/s at ×1 are
  40.0, 35.0, 32.9, 27.8 and GPU batches/s 2451, 1725, 1026, 634, for 10 pointwise layers at 56×56
  [A1, A2, A3, A5] (Table 2, p. 5, Sec. 2, p. 6)
- C5: G3, fragmentation slows GPUs much and ARM little: for 1-fragment, 2-series, 4-series,
  2-parallel, 4-parallel, GPU batches/s at c=128 are 2446, 1790, 752, 1537, 691 and ARM images/s at
  c=64 are 40.2, 38.6, 38.4, 33.4, 35.0, at fixed FLOPs [A2, A3] (Table 3, p. 6, Sec. 2, p. 7)
- C6: G4, element-wise operations cost real time: for a ResNet bottleneck unit stacked 10 times,
  with ReLU and shortcut / ReLU only / shortcut only / neither, ARM images/s at c=64 are 16.9, 18.8,
  18.2, 20.2 and GPU batches/s 2066, 2256, 2121, 2376; the paper summarises "around 20%" speedup
  from removing both [A2, A3] (Table 4, p. 6, Sec. 2, p. 7)
- C7: ShuffleNet v1 violates G2 and G1 (group convolutions, bottlenecks), G3 (too many groups) and
  G4 (the element-wise add); MobileNetV2 violates G1 and G4, and searched networks violate G3
  [A1] (Sec. 2, Sec. 3, p. 7, p. 8)
- C8: About 40M FLOPs, top-1 error / GPU batches/s / ARM images/s: ShuffleNet V2 0.5x (41M) 39.7 /
  417 / 57.0; 0.25 MobileNetV1 49.4 / 502 / 36.4; 0.4 MobileNetV2 at 160 43.4 / 333 / 33.2;
  ShuffleNet v1 0.5x 43.2 / 347 / 56.8; Xception 0.5x 44.9 / 384 / 52.9 [A2, A3, A4, A6]
  (Table 8, p. 14)
- C9: About 140M, same columns: V2 1x (146M) 30.6 / 341 / 24.4; 0.5 MobileNetV1 36.3 / 382 / 16.5;
  0.75 MobileNetV2 at 192 32.1 / 235 / 15.9; 0.6 MobileNetV2 33.3 / 249 / 14.9; ShuffleNet v1 1x
  32.6 / 213 / 21.8 [A2, A3, A4, A6] (Table 8, p. 14)
- C10: About 300M, same columns: V2 1.5x (299M) 27.4 / 255 / 11.8; 0.75 MobileNetV1 31.6 / 314 /
  10.6; 1.0 MobileNetV2 28.0 / 180 / 8.9 (reimplementation 28.3); ShuffleNet v1 1.5x 28.5 / 164 /
  10.3; Xception 1.5x 29.4 / 219 / 10.5 [A2, A3, A4, A6] (Table 8, p. 14)
- C11: About 500-600M, same columns: V2 2x (591M) 25.1 / 217 / 6.7; 1.0 MobileNetV1 29.4 / 247 /
  6.5; 1.4 MobileNetV2 25.3 / 137 / 5.4 (reimplementation 26.7); ShuffleNet v1 2x 26.3 / 133 / 6.4;
  Xception 2x 27.6 / 174 / 6.7 [A2, A3, A4, A6] (Table 8, p. 14)
- C12: Searched networks are slow for their FLOPs: NASNet-A (564M) 26.0 / 130 / 4.6 and PNASNet-5
  (588M) 25.8 / 115 / 4.1, against V2 2x with SE (597M) 24.6 / 161 / 5.6 [A2, A3, A4, A6]
  (Table 8, p. 14, Sec. 4, p. 11)
- C13: SE lowers V2 2x error by 0.5 points (25.1 to 24.6) at a cost in speed (ARM 6.7 to 5.6
  images/s) [A2, A4, A6] (Sec. 4, p. 12, Table 8, p. 14)
- C14: At 40M FLOPs V2 is 3.5 and 3.7 points more accurate than ShuffleNet v1 and MobileNetV2
  [A6] (Sec. 1, p. 3, Table 8, p. 14)
- C15: On GPU at about 500M FLOPs V2 is 58% faster than MobileNetV2, 63% than ShuffleNet v1 and 25%
  than Xception; on ARM, V2, v1 and Xception are comparable and MobileNetV2 is much slower,
  especially at low FLOPs [A2, A3, A4] (Sec. 4, p. 11)
- C16: MobileNetV1 is less accurate but faster on GPU than all counterparts including V2, which the
  authors attribute to following most guidelines [A3, A4, A6] (Sec. 4, p. 11, Table 8, p. 14)
- C17: Large models, FLOPs / top-1 error: V2-50 2.3G / 22.8 against ShuffleNet v1-50 2.3G / 25.2 and
  ResNet-50 3.8G / 24.0; SE-V2-164 12.7G / 18.56 against SENet 20.7G / 18.68 [A6]
  (Table 6, p. 13, Sec. 4, p. 12)
- C18: COCO mmAP at backbone levels 40M / 140M / 300M / 500M: V2 22.5, 29.0, 31.8, 33.3; V2* (an
  extra 3×3 depthwise per unit) 23.7, 29.6, 32.2, 34.2; Xception 21.9, 29.0, 31.3, 32.9; ShuffleNet
  v1 20.9, 27.0, 29.9, 32.9; MobileNetV2 20.7, 24.4, 30.0, 30.6 [A7] (Table 7, p. 13)
- C19: Detection GPU images/s at the same levels: V2 188, 146, 109, 87; V2* 183, 138, 105, 83;
  Xception 178, 131, 101, 83; ShuffleNet v1 152, 85, 76, 60; MobileNetV2 146, 111, 94, 72
  [A3, A7] (Table 7, p. 13)
- C20: ARM images/s of the whole network at 40M / 140M / 300M / 500M falls steeply with input size
  (appendix Table 1): V2 28.1, 12.5, 6.1, 3.4 at 320×320; 9.3, 4.0, 1.9, 1.1 at 640×480; 3.5, 1.5,
  0.7, 0.4 at 1080×720 [A2] (p. 18)

## Implementation notes

- Training hyperparameters are not printed; they are "exactly the same as" ShuffleNet v1's
  (source: Sec. 4, p. 10)
- The branch split is `c' = c/2`; all guideline benchmarks use 56×56 inputs (source: Sec. 3, p. 9,
  Table 1, p. 4)
- With SE or a residual path the blocks are as in appendix Fig. 2; large models are in appendix
  Table 2 (source: App. Fig. 2, p. 17, App. Table 2, p. 19)
- Batch size for the guideline benchmarks (Tables 1-4) is not stated; numeric precision is not
  stated anywhere (source: Sec. 2, p. 3, p. 4)
- No code URL is given in the PDF (source: Sec. 5, p. 13)

## Limitations / open questions

- Speeds come from the authors' own CNN library, which they say is more efficient than most open
  ones; other runtimes may rank operators differently (Sec. 2, p. 3).
- Phone-class timing is one ARM chip on one thread; no phone GPU or NPU. ARM detection was
  not tested (Sec. 2, p. 3, Table 7, p. 13).
- The text says 8 groups are more than twice as slow as 1 on GPU; Table 2 gives 3.9x at ×1 and 1.9x
  at ×4. On ARM it is up to 30% slower (p. 5, p. 6).
- The "around 20%" of G4 ranges in Table 4 from 8% to 24% across widths and platforms
  (reader's arithmetic) (p. 6, p. 7).
- Table 2's caption and header call the ARM columns CPU; appendix Table 1's footnote on batch size
  does not say which platform it covers (p. 5, p. 18).
- The ARM advantage is not uniform: Xception 2x ties V2 2x at 6.7 images/s, and at 320×320 and 40M
  Xception is faster, 31.1 against 28.1 (p. 14, p. 18).
- The guidelines are validated by throughput on synthetic stacked blocks; their effect on accuracy
  is argued, not isolated (reader's observation).
- Open question (reader's arithmetic on Table 8): one Snapdragon 810 thread takes about 17.5 ms
  (0.5x), 41 ms (1x), 85 ms (1.5x) and 149 ms (2x) per 224×224 image, so none of the four fits a
  16.7 ms (60 Hz) frame.

## Related

- related [[sandler2018mobilenetv2]]: main baseline, argued to violate G1 and G4.
- related [[howard2017mobilenets]]: MobileNetV1 baseline, faster on GPU here though less accurate.
- related [[tan2019mnasnet]]: also puts measured speed in the design loop, by search rather than
  hand-derived guidelines (reader's link; not cited).
- related [[he2016deep]]: its bottleneck unit tests G4; ResNet-50 is a large-model baseline.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
