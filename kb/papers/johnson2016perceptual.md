---
id: johnson2016perceptual
title: Perceptual Losses for Real-Time Style Transfer and Super-Resolution
authors: [Justin Johnson, Alexandre Alahi, Li Fei-Fei]
year: 2016
venue: ECCV 2016
url: https://arxiv.org/abs/1603.08155
arxiv: 1603.08155
doi:
pdf_sha256: 6211443c2f4c92881759b850bee824b1660f53c61315d69e8f9486222bac2a87
tags: [perceptual-loss, style-transfer, super-resolution, convolutional-network, encoder-decoder, vgg, gram-matrix, content-style]
area: representation-learning
area2: graphics
status: read
read: 2026-12-05
---

# Perceptual Losses for Real-Time Style Transfer and Super-Resolution

<!-- Read from arXiv v1 (2016-03-27), all 18 PDF pages: pp. 1-14 text, pp. 15-18 references. The supplementary material (exact layer-by-layer architectures, more results) is not in this PDF and was not read. arXiv licence: non-exclusive distribution 1.0 (PDF kept local, note paraphrases). -->

## TL;DR

Trains small feed-forward conv nets for style transfer and super-resolution with losses on features of
a fixed ImageNet VGG-16 instead of pixels. Stylisation matches 50-100 optimisation iterations of Gatys
et al. at about 1000× less time than 500; super-resolution gets sharper detail but lower PSNR.

## Problem

Per-pixel losses miss perceptual differences (a one-pixel shift scores as very different), while
optimising images against CNN-feature losses gives good results but is slow (Sec. 1, pp. 1-2).

## Method

- **Two networks** (Sec. 3, Eq. 1, Fig. 2, pp. 4-5): a trained transformation net f_W and a frozen
  loss net φ (VGG-16 pretrained on ImageNet, Sec. 3.2, p. 6). One f_W per style or per upscaling factor.
- **Architecture** (Sec. 3.1, pp. 5-6): no pooling; strided convolutions down, fractionally strided
  up; body of five residual blocks (two 3×3 convolutions each); spatial batch norm and ReLU after
  non-residual convolutions, except a scaled-tanh output in [0, 255]. First and last kernels 9×9, others
  3×3. Style transfer: two stride-2 convolutions, residual blocks, two stride-1/2 convolutions
  (256×256 in and out). Super-resolution by f: residual blocks, then log2 f stride-1/2 convolutions
  (288×288 output). No long encoder-to-decoder skips are described. Channel widths are only in the
  supplement.
- **Why downsample** (Sec. 3.1, p. 6): a 3×3 convolution with C filters on C×H×W costs 9HWC²
  multiply-adds, the same as DC filters at DC×H/D×W/D, so the net can be wider at equal cost; each
  3×3 layer then grows the effective receptive field by 2D instead of 2.
- **Feature reconstruction loss** (Eq. 2, p. 7): squared distance between φ_j activations of output
  and target, normalised by C·H·W.
- **Style reconstruction loss** (Eq. 3-4, pp. 7-8): squared Frobenius distance between Gram matrices
  (channel co-activations, normalised by C·H·W), summed over a layer set J.
- **Other terms** (Sec. 3.3, p. 8): pixel MSE (needs ground truth) and total-variation regularisation.
- **Style transfer training** (Sec. 4.1, p. 9): MS-COCO, 80k images at 256×256, batch 4, 40,000
  iterations (about 2 epochs), Adam 1e-3; TV weight 1e-6 to 1e-4 cross-validated per style; content
  loss at relu2_2, style at relu1_2, relu2_2, relu3_3, relu4_3; about 4 h on one GTX Titan X.
- **Super-resolution training** (Sec. 4.2, pp. 12-13): 288×288 patches from 10k COCO images; inputs
  blurred (Gaussian σ = 1.0) and bicubically downsampled; feature loss at relu2_2, or pixel loss with
  identical data and architecture; batch 4, 200k iterations, Adam 1e-3; outputs histogram-matched to
  the input.

## Assumptions

- A1: The loss network is a VGG-16 pretrained on ImageNet classification and kept fixed (Sec. 3.2, p. 6).
- A2: One transformation network is trained per style target and per upscaling factor (Sec. 3, p. 5).
- A3: Training images are MS-COCO photographs, and test images are photographs from COCO validation, Set5, Set14 or BSD100 (Sec. 4.1, p. 9, Sec. 4.2, pp. 12-13).
- A4: Style targets are hand-picked, and TV strength is tuned per style (Sec. 4.1, p. 8, p. 9).
- A5: The comparison with optimisation uses the same objective (Eq. 5) and weights, with the baseline's pixels clipped to [0, 255] by projected L-BFGS (Sec. 4.1, p. 9).
- A6: Timings are on a GTX Titan X (Table 1, p. 12).
- A7: Super-resolution inputs are Gaussian-blurred and bicubically downsampled; PSNR and SSIM are on the Y channel only (Sec. 4.2, pp. 12-13).

## Claims

- C1: On 50 COCO validation images with The Muse as style, one forward pass reaches an objective value comparable to 50-100 L-BFGS iterations of the optimisation baseline [A1, A2, A3, A5] (Sec. 4.1, p. 11, Fig. 5, p. 9).
- C2: The 256×256-trained network does comparably (50-100 iterations) on 512×512 and 1024×1024 images [A1, A2, A3, A5] (Sec. 4.1, p. 11, Fig. 5, p. 9).
- C3: Runtime is 0.015 s, 0.05 s and 0.21 s at 256, 512 and 1024 pixels square, vs 15.86 s, 54.85 s and 214.44 s for 500 baseline iterations (1060×, 1026×, 1042×); 205-212× vs 100 iterations; 20 FPS at 512×512 [A5, A6] (Table 1, Sec. 4.1, p. 12).
- C4: Stylised results are qualitatively similar to optimisation-based Gatys et al. across six styles, including a sketch and The Simpsons [A1, A2, A3, A4, A5] (Sec. 4.1, p. 9, Fig. 6, p. 10).
- C5: Reconstructing from higher VGG-16 layers keeps image content and overall spatial structure but not colour, texture or exact shape; early layers give images visually indistinguishable from the target [A1] (Sec. 3.2, p. 7, Fig. 3, p. 6).
- C6: Matching Gram matrices preserves stylistic features but not spatial structure; higher layers transfer larger-scale structure [A1] (Sec. 3.2, p. 8, Fig. 4, p. 7).
- C7: The stylisation net preserves people and animals more recognisably than background objects, which the paper suggests (as one explanation) is because VGG-16's features are selective for classes in its training data [A1, A2, A3] (Sec. 4.1, p. 11, Fig. 7).
- C8: ×4 PSNR/SSIM means, feature-loss net: Set5 27.09/0.7680, Set14 24.99/0.6731, BSD100 24.95/0.6317, below the pixel-loss net (28.40/0.8205, 25.75/0.6994, 25.91/0.6680), SRCNN (30.48/0.8628, 27.49/0.7503, 26.90/0.7101) and, on all six numbers, bicubic (28.43/0.8114, 25.99/0.7301, 25.96/0.682) [A1, A2, A3, A7] (Fig. 8, p. 13).
- C9: ×8 PSNR/SSIM means, feature vs pixel vs bicubic: Set5 23.26/0.7058, 24.77/0.6864, 23.80/0.6455; Set14 21.64/0.5837, 23.02/0.5787, 22.37/0.5518; BSD100 21.35/0.5474, 22.54/0.5526, 22.11/0.5322 [A1, A2, A3, A7] (Fig. 9, p. 14).
- C10: With architecture, data and training equal, the feature loss reconstructs sharp edges and fine detail better than the pixel loss (visual judgement), while the pixel loss gives fewer artifacts and higher PSNR; the feature loss leaves a slight cross-hatch pattern [A1, A3, A7] (Sec. 4.2, pp. 13-14).
- C11: Perceptual losses transfer semantic knowledge from the loss network to the transformation network (argued, e.g. from the feature-loss ×8 net sharpening horse and rider but not background trees) [A1] (Sec. 1, p. 3, Sec. 4.2, p. 14).

## Implementation notes

- Channel widths, residual-block details, padding and the stride-1/2 implementation are in the supplementary material, not read; the block design follows Gross and Wilber's ResNet variant (source: Sec. 3.1, pp. 5-6).
- The weights λc, λs, λTV of Eq. 5 are not stated for the style experiments (source: Sec. 4.1, p. 9).
- Fig. 8 prints the BSD100 SSIM of the feature-loss net as "63.17"; read as 0.6317 (source: assumption).
- Bottleneck features at 1/4 resolution see about 95 input pixels (9×9, two 3×3 stride 2, ten 3×3) (source: assumption: reader's calculation from Sec. 3.1, not in the paper).
- At 320×224 (about 1.09× the pixels of 256×256) a forward pass should take about as long as the 0.015-0.016 s class of Table 1 on the same GPU (source: assumption: reader's scaling, not measured in the paper).

## Limitations / open questions

- Style transfer is evaluated by eye and by the objective value only; PSNR and SSIM are said to correlate poorly with human judgement and no user study is run (Sec. 4.1, p. 11, Sec. 4.2, p. 12).
- No ablation of loss layers, residual blocks, downsampling or normalisation; other loss networks are future work (Sec. 5, p. 14).
- Fig. 2 draws the content loss at relu3_3, the training details say relu2_2 (p. 4, p. 9); the text cites Fig. 5 for the style reconstructions shown in Fig. 4 (p. 8).
- Only resolution changes between training and test; no change of image domain is tested.
- Open question: the loss keeps what an ImageNet classifier encodes (C7), so on game frames, small sprites or HUD elements unlike ImageNet classes might be dropped or distorted; not tested.
- Open question: the net maps photos toward one style; the reverse (many art styles to one neutral rendering or a style-free code) is not studied, and no intermediate code is claimed to be style-free.

## Related

- uses [[gatys2016style]]: its optimisation is the baseline, and its objective is what the style net minimises (Sec. 4.1, p. 9); the paper cites the arXiv preprint, the note reads the CVPR version.
- uses [[simonyan2015very]]: its ImageNet-pretrained VGG-16 is the fixed loss network (Sec. 3.2, p. 6).
- uses [[he2016deep]]: the transformation net's body is five residual blocks, in the Gross and Wilber block design (Sec. 3.1, p. 5).
- related [[ronneberger2015unet]]: another downsample-upsample conv net, with long skips and a per-pixel loss.
- related [[vandenoord2017discrete]]: trains its image decoder with pixel MSE and names a perceptual loss as future work.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
