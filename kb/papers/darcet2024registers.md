---
id: darcet2024registers
title: Vision Transformers Need Registers
authors: [Timothée Darcet, Maxime Oquab, Julien Mairal, Piotr Bojanowski]
year: 2024
venue: ICLR 2024
url: https://arxiv.org/abs/2309.16588
arxiv: 2309.16588
doi:
pdf_sha256: e7b94bffc68d851322d799a8be387fc8b36d53f9e6cc757bac511305acd60776
tags: [vit, registers, artifacts, dense-features, dino, self-supervised, object-discovery]
area: representation-learning
area2:
status: read
read: 2026-11-28
---

# Vision Transformers Need Registers

## TL;DR

Several large ViTs (DINOv2 ViT-g, OpenCLIP, DeiT-III) put high-norm outlier tokens on redundant
background patches, which hurts dense features. A few learnable register tokens (4 in most runs)
remove them. DINOv2 ViT-L/14: LOST on VOC07 rises 35.3 to 55.4 corloc.

## Problem

DINOv2 gives strong frozen dense features, but its attention maps show artifacts, and it works
poorly with the LOST unsupervised object-discovery method, unlike DINO (Sec. 1, p. 2). The
paper asks what the artifacts are, when they appear, and how to remove them.

## Method

- Artifacts are tokens at the model output with roughly 10x the norm of others, about 2% of the
  sequence; for DINOv2 ViT-g the norm histogram is bimodal and tokens above 150 are called
  "high-norm" (Sec. 1, p. 2, Fig. 3, p. 3). The cutoff is hand-picked per model (Sec. 2.1, p. 3).
- Analysis of when they appear: layer ~15 of 40, after about a third of training, and only for
  ViT-L and larger (Fig. 4, p. 4). They sit on patches very similar to their neighbours (Fig. 5a,
  p. 4), and carry less local information (linear position prediction and pixel reconstruction
  worse) but more global information (linear classification on a single outlier token near the
  CLS-token accuracy) (Fig. 5b, Table 1, pp. 4-5).
- Hypothesis: big, well-trained models recycle uninformative patch tokens as places to store and
  retrieve global information (Sec. 2.2, p. 5).
- Fix: add N learnable tokens after the patch embedding; at the output only patch and [CLS]
  tokens are used, registers are discarded (Fig. 6, Sec. 2.2, p. 5). No positional embedding
  for registers is described.
- Setups: DeiT-III ViT-B on ImageNet-22k, OpenCLIP ViT-B/16 on Shutterstock image-text data,
  DINOv2 ViT-L on ImageNet-22k (Sec. 3.1, p. 6). The headline "DINOv2-g" maps are of the
  official model without registers (Fig. 2, p. 2).
- Object discovery: LOST on features (keys for DINOv2, values for DeiT and OpenCLIP), with a bias
  added to the feature gram matrix (Sec. 3.3, pp. 7-8).

## Assumptions

- A1: For DINOv2, outliers are present only in ViT-L, H and g and appear after about a third of training; the outlier analysis (C3-C5) is of those models (Sec. 2.1, p. 3, Fig. 4, p. 4).
- A2: Inputs are natural, mostly object-centric photographs (ImageNet-22k, Shutterstock) (Sec. 3.1, p. 6, App. D.3, p. 15).
- A3: Registers are trained from scratch with the model; they are not added to a trained model (reader's inference, Sec. 3.1, p. 6).
- A4: Evaluation is with frozen features and linear heads, or the LOST method (Sec. 3.2, p. 6, Sec. 3.3, p. 7).
- A5: Position embeddings are interpolated with antialiasing when training and evaluating DINOv2 (App. A, p. 12).

## Claims

- C1: Artifacts occur in DeiT-III, OpenCLIP and DINOv2 but not in DINO ViT-B/16, whose norm distribution has no high tail; for DINOv2 ViT-g/14 2.37% of tokens have norm above 150 [A2] (Fig. 2, p. 2, Fig. 3, p. 3).
- C2: In DINOv2 ViT-g the high-norm tokens appear around layer 15 of 40, after about one third of training, and only in ViT-L, H and g, not T, S, B [A2] (Fig. 4, p. 4, Sec. 2.1, p. 3).
- C3: High-norm patches are redundant ones: very similar to their 4 neighbours right after patch embedding, usually uniform background [A1, A2] (Fig. 5a, p. 4, Sec. 2.1, p. 4).
- C4: High-norm tokens hold less local information than normal ones (position top-1 22.8 vs 41.7; pixel reconstruction L2 error 25.23 vs 18.38) [A1, A2] (Fig. 5b, p. 4).
- C5: A single randomly chosen outlier token classifies images far better than a normal patch token (e.g. Aircraft 79.1 vs 17.1, ImageNet 69.0 vs 65.8; [CLS] 87.3 and 86.0), so outliers carry global information [A1, A2] (Table 1, p. 5, Table 6, p. 17).
- C6: Adding registers removes the norm outliers for DINOv2, OpenCLIP and DeiT-III; the high norms move to the registers themselves [A2, A3] (Fig. 7, p. 6, Fig. 15, p. 14, Table 4, p. 15).
- C7: Registers don't hurt, and often help, linear evaluation. DINOv2 ViT-L: ImageNet 84.3 to 84.8, ADE20k mIoU 46.6 to 47.9, NYUd RMSE 0.378 to 0.366; DeiT-III changes little and OpenCLIP's NYUd RMSE improves 0.702 to 0.661 (OpenCLIP zero-shot 59.9 to 60.1); these are the authors' own models (DINOv2 ViT-L on ImageNet-22k, ViT-B for the others), not released ones [A2, A3, A4, A5] (Table 2, p. 7).
- C8: One register is enough to remove the visible artifacts in DINOv2 ViT-L/14; adding one brings most of the benefit, and more registers keep improving ImageNet (to 16) while dense-task performance has an optimum at a few (segmentation peaks at 4 on average, depth best at 8); 4 were used throughout [A2, A3, A4] (Fig. 8, p. 7, Sec. 3.2, p. 7).
- C9: With the authors' own models, registers make LOST object discovery much better with DINOv2 (corloc VOC07 35.3 to 55.4, VOC12 40.2 to 60.0, COCO20k 26.9 to 42.0) and DeiT-III (11.7 to 27.1, 13.1 to 32.7, 10.7 to 25.1); OpenCLIP gets slightly worse with registers on all three (VOC07 38.8 to 37.1, VOC12 44.3 to 42.0, COCO20k 31.0 to 27.9). DINOv2+reg still trails DINO's 61.9 on VOC07 [A2, A3, A4, A5] (Table 3, p. 8, Sec. 3.3, p. 8).
- C10: Adding registers is cheap: parameter count change is negligible and FLOPs rise below 2% for 4 registers (up to 6% for 16) [] (Fig. 12, p. 13, App. B, p. 12).
- C11: With registers, some registers attend to distinct image regions (sometimes different objects), with average attention maps differing between registers (one on borders, others centred); unforced and qualitative [A2, A3] (Fig. 9, p. 8, Fig. 16, p. 15, Sec. 3.4, p. 8).
- C12: Non-outlier patches hold the same local information with and without registers (position top-1 66.3 vs 65.8; reconstruction L2 15.9 vs 16.0) [A2, A3] (Table 5, p. 15).
- C13: In the official DINOv2 code, position embeddings were bicubically interpolated from 16x16 to 7x7 without antialiasing in training, giving a striped pattern in where outliers appear (up to over 20% of tokens at some positions); with antialiasing the pattern disappears, and outliers concentrate nearer the border [] (Fig. 10, Fig. 11, App. A, p. 12).
- C14: MAE ViT-L shows no artifacts in its PCA maps; the authors attribute it to MAE's purely local patch loss, but note its frozen linear-probe performance is weak (about 75% ImageNet) [A2] (Fig. 17, App. E, p. 16).
- C15: Size is not the only factor: OpenCLIP and DeiT-III exhibit outliers at both ViT-B and ViT-L, and the authors say the pretraining paradigm plays a role; unlike DINOv2, whose ViT-B shows none (C2), these models have artifacts at ViT-B too [A2] (Fig. 2, p. 2, Sec. 2.2, p. 5)

## Implementation notes

- 4 register tokens, learnable, appended after patch embedding and dropped at the output (source: Sec. 2.2, p. 5, Sec. 3.2, p. 7).
- The outlier cutoff (150 for DINOv2-g) is hand-picked and varies by model (source: Sec. 2.1, p. 3).
- Use antialiased interpolation when resizing position embeddings for DINOv2 (source: App. A, p. 12).
- LOST: DINOv2 uses keys, DeiT and OpenCLIP use values, with a manual bias added to the feature gram matrix; the bias value is not given (source: Sec. 3.3, p. 8; value is unstated).
- Register initialisation, positional embeddings for registers and training schedule are not stated; the base methods' official repositories are listed in Sec. 3.1, p. 6, but registers are not described as being in them (source: assumption).
- Released-weights note: the paper's register models are ViT-L/14 DINOv2 trained on ImageNet-22k; this paper doesn't mention a ViT-S/14 register model (source: Sec. 3.1, p. 6).

## Limitations / open questions

- The authors haven't fully determined what in training causes artifacts (Sec. 2.2, p. 5).
- OpenCLIP's LOST result is not improved, partly since its value projection already filters outliers (App. C, p. 13).
- Registers' norms are quantised and unexplained; register regularisation is left to future work (App. D.1, p. 14, Sec. 3.4, p. 8).
- Open question: all results are on ImageNet-scale photos and ViT-B/L; for DINOv2 the small models (T, S, B) show no outliers (Fig. 4c, p. 4), but OpenCLIP and DeiT-III show them at ViT-B (Fig. 2, p. 2), so whether a small DINOv2-style ViT needs registers is not settled by size alone. Whether the benefit transfers to non-photographic or small-object images is untested.
- Open question: do artifacts and registers matter for features reconstructed as targets (as in slot-based object discovery), rather than for linear probes and LOST? Not tested.

## Related

- extends [[oquab2024dinov2]]: diagnoses and fixes the artifact tokens in DINOv2 patch features.
- related [[he2021masked]]: MAE shows no artifacts (App. E, p. 16).
- related [[seitzer2023bridging]]: reconstructs frozen DINO patch features; artifact tokens in the target would corrupt such a target.
- related [[locatello2020slot]]: registers sometimes attend to different objects "similarly to slot attention" (Sec. 3.4, p. 8).

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
