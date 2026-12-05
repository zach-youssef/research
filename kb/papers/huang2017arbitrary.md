---
id: huang2017arbitrary
title: Arbitrary Style Transfer in Real-time with Adaptive Instance Normalization
authors: [Xun Huang, Serge Belongie]
year: 2017
venue: ICCV 2017
url: https://arxiv.org/abs/1703.06868
arxiv: 1703.06868
doi:
pdf_sha256: 31290e56ec08b58f7297ffef87dd0f1a62a88935fb61836b4a31d7eb6b7ae258
tags: [style-transfer, normalization, adain, encoder-decoder, cnn]
area: representation-learning
area2: graphics
status: read
read: 2026-12-05
---

# Arbitrary Style Transfer in Real-time with Adaptive Instance Normalization

<!-- Read: arXiv v2 (30 Jul 2017), 11 pages. -->

## TL;DR

AdaIN gives content features the per-channel mean and standard deviation of style features; a fixed
VGG-19 encoder (to relu4_1) plus a trained decoder then does arbitrary style transfer in one pass,
at 56 FPS for 256 px (style encoding excluded), with losses a bit above a single-style network's.

## Problem

Optimisation-based transfer ([[gatys2016style]]) takes any style but is slow; feed-forward networks
are fast but tied to one style or a fixed set; the patch-based arbitrary method of Chen and Schmidt
spends over 95% of its time in a style-swap layer at 512 px (Sec. 1, p. 1, Sec. 2, p. 2). Why
instance normalisation (IN) helps stylisation was unclear (Sec. 4, p. 3).

## Method

- **AdaIN:** σ(y) · (x − μ(x)) / σ(x) + μ(y), with μ, σ per channel and per sample over spatial
  positions; x content features, y style features; no learned affine parameters (Eq. 5-6, Eq. 8,
  pp. 2-4).
- **Network:** T(c, s) = g(AdaIN(f(c), f(s))). Encoder f: pretrained VGG-19 up to relu4_1, fixed.
  Decoder g: randomly initialised, mostly mirrors f, pooling replaced by nearest-neighbour
  upsampling, reflection padding in f and g, **no normalisation layers** (Eq. 9-10, Sec. 6.1, p. 4,
  Fig. 2, p. 4). No skip connections from encoder to decoder (listed as future work, Sec. 8, p. 8).
- **Data:** MS-COCO content and paintings mostly from WikiArt, roughly 80,000 each; Adam, batch of
  8 pairs; shorter side resized to 512, random 256 × 256 crops; fully convolutional, so any size at
  test time (Sec. 6.2, p. 5).
- **Loss:** L = L_c + λ L_s. L_c = ‖f(g(t)) − t‖₂ with t the AdaIN output (not the content image's
  features). L_s = Σ_i ‖μ(φ_i(g(t))) − μ(φ_i(s))‖₂ + Σ_i ‖σ(φ_i(g(t))) − σ(φ_i(s))‖₂ over VGG-19
  relu1_1, relu2_1, relu3_1, relu4_1, equal weights (Eq. 11-13, Sec. 6.2, p. 5).
- **Where style is:** the per-channel mean and standard deviation of features; content is the
  spatial structure left in the normalised content features (Sec. 5, p. 4).
- **Run-time controls:** α interpolates between f(c) and the AdaIN output; convex mixes of several
  styles; colour preservation by first matching the style image's colour distribution to the
  content's; different styles per masked region (Eq. 14-15, Sec. 7.3, pp. 7-8).

## Assumptions

- A1: The encoder and the loss network are a VGG-19 pretrained on image classification and kept fixed
  (reader's inference, Sec. 6.1, p. 4)
- A2: The decoder is trained on MS-COCO photographs as content and about 80,000 mostly WikiArt
  paintings as style (Sec. 6.2, p. 5)
- A3: Style is taken to be channel-wise feature statistics, and style and content quality are
  measured by feature-space losses or by eye (reader's inference, Sec. 5, p. 4, Sec. 7.1, p. 5)
- A4: Timings are on a Pascal Titan X GPU at 256 × 256 or 512 × 512 (Table 1, p. 7)
- A5: In the normalisation experiment, networks are trained for a single target style with the
  improved texture networks code on MS-COCO (Sec. 4, p. 3, Fig. 1, p. 3)
- A6: In the loss comparison, the Gatys and Ulyanov baselines are run with their style loss replaced
  by the same mean and standard deviation loss AdaIN is trained on, on 512 × 512 test images
  (Sec. 7.1, p. 5)

## Claims

- C1: In single-style transfer the IN model converges faster (lower style loss) than the batch-norm
  model, and still does when all training images are contrast-normalised by luminance histogram
  equalisation, so contrast invariance does not fully explain IN [A1, A5] (Sec. 4, p. 3, Fig. 1, p. 3)
- C2: When training images are first style-normalised to one style (a different one from the
  target), IN's advantage becomes much smaller, and batch norm then converges as fast as IN does on
  original images; the authors conclude IN performs style normalisation through the feature mean and
  variance [A1, A5] (Sec. 4, pp. 3-4, Fig. 1, p. 3)
- C3: Swapping channel-wise mean and variance in relu4_1 features and decoding transfers the style
  of an arbitrary image, including styles unseen in training, while keeping the content's spatial
  structure [A1, A2, A3] (Sec. 5, p. 4, Sec. 7.1, p. 5, Fig. 4, p. 6)
- C4: Matching IN statistics is conceptually cleaner than, and gives results similar to, the Gram
  matrix style loss [A1, A3] (Sec. 6.2, p. 5)
- C5: Targeting the AdaIN output t in the content loss converges slightly faster than targeting the
  content image's features [A1, A2] (Sec. 6.2, p. 5)
- C6: Averaged over 10 style and 50 content images at 512 × 512, with the baselines' style loss
  replaced by the same mean/std loss (Gatys run for 500 iterations), content and style losses are
  slightly higher than, but comparable to, a single-style network trained on each test style
  (Ulyanov et al.); both reach the style loss of 50-100 iterations of Gatys optimisation, far below
  the content image's [A1, A2, A3, A6] (Sec. 7.1, pp. 5-6, Fig. 3, p. 5, footnote 1)
- C7: Image quality is competitive with the single-style and optimisation methods for many images
  and slightly behind in some; the authors believe in a speed-flexibility-quality trade-off
  [A1, A2, A3] (Sec. 7.1, p. 5, Fig. 4, p. 6)
- C8: Seconds per image at 256 / 512 px, excluding (including) style encoding: ours 0.018 (0.027) /
  0.065 (0.098); Gatys 14.17 (14.19) / 46.75 (46.79); Chen and Schmidt 0.171 (0.407) / 3.214 (4.144);
  Ulyanov (1 style) and Dumoulin (32 styles) 0.011 / 0.038, with no inclusive figure [A4] (Table 1, p. 7)
- C9: Excluding style encoding the method runs at 56 FPS (256 px) and 15 FPS (512 px); content
  encoding, style encoding and decoding each take roughly a third of the time; AdaIN adds almost no
  cost [A4] (Sec. 7.1, p. 6, Sec. 5, p. 4)
- C10: Replacing AdaIN with concatenation of content and style features reaches low style loss but
  fails to lower content loss, and the style image's object contours show in the output
  [A1, A2, A3] (Sec. 7.2, p. 7, Fig. 5, p. 7, Fig. 6, p. 7)
- C11: Batch or instance norm layers in the decoder give worse images and consistently higher losses,
  IN especially, because they pull outputs towards a single style [A1, A2, A3] (Sec. 7.2, p. 7,
  Fig. 5, p. 7, Fig. 6, p. 7)
- C12: α from 0 (reconstructs the content) to 1 (most stylised) gives a smooth content-style
  transition at test time, and weighted mixes of AdaIN outputs interpolate between styles, with no
  retraining [A1, A2, A3] (Sec. 7.3, p. 7, Fig. 7, p. 8, Fig. 8, p. 8)
- C13: Applying AdaIN per region with different style statistics works although the decoder was
  trained only on spatially uniform styles [A1, A2, A3] (Sec. 7.3, p. 8, Fig. 10, p. 8)

## Implementation notes

- Style weight λ, learning rate and iteration count are not stated; the training curves run to
  30,000 iterations (source: Fig. 6, p. 7); λ: take it from the authors' code, not read here
  (source: assumption)
- Authors' code (Torch 7) and models: https://github.com/xunhuang1995/AdaIN-style; licence not
  stated in the paper (source: Sec. 6, p. 4)
- Fig. 3 values read off the plot, approximate: ln style loss ours ≈ 2.6, Ulyanov ≈ 2.2, content
  image ≈ 5.1, Gatys at 500 iterations ≈ 1.1; ln content loss ours ≈ 2.2, Ulyanov ≈ 2.15 (source:
  Fig. 3, p. 5)
- relu4_1 has 512 channels at 1/8 resolution with a 68 px receptive field, with VGG-19's 3×3
  convolutions and 2×2 pooling ([[simonyan2015very]]); a 256 px input then gives a 32 × 32 × 512 code, more numbers than
  the image, so it is not a compressing bottleneck (source: assumption, the reader's calculation)
- Parameter counts and FLOPs are not given (source: assumption: measure before planning)
- Paper licence: arXiv non-exclusive distribution licence 1.0 (source: assumption: the arXiv
  abstract page's licence link, read 2026-12-05, not part of the paper)

## Limitations / open questions

- Only mean and variance are aligned; correlation alignment or histogram matching might improve
  quality (Sec. 8, p. 8)
- Architecture is simple; residual or skip connections and incremental training are future work
  (Sec. 8, p. 8)
- Evaluation is by the training-style losses and by eye; no user study (source of the observation:
  reader, over Sec. 7, pp. 5-8)
- Open question: is the normalised relu4_1 feature map style-free enough to feed a policy? The paper
  never tests it as a representation; style could remain in channel correlations or local patterns
- Open question: in game frames, colour and per-channel statistics can carry state (team colours,
  danger cues) that normalising would remove

## Related

- uses [[simonyan2015very]]: the first layers of its pretrained VGG-19 are the fixed encoder and the
  loss network
- extends [[gatys2016style]]: replaces its per-image optimisation with one forward pass, and Gram
  matching with mean and standard deviation matching

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
