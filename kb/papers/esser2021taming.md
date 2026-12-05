---
id: esser2021taming
title: Taming Transformers for High-Resolution Image Synthesis
authors: [Patrick Esser, Robin Rombach, Björn Ommer]
year: 2021
venue: CVPR 2021
url: https://arxiv.org/abs/2012.09841
arxiv: 2012.09841
doi:
pdf_sha256: 07fe77d79d07feb4ef0ca81a497ff6eb02a10c584418d0e7d0d89ae36349fdae
tags: [vqgan, vector-quantization, autoencoder, convolutional-network, transformer, perceptual-loss, adversarial-loss, image-synthesis, discrete-latents]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# Taming Transformers for High-Resolution Image Synthesis

<!-- Read from arXiv v3 (2021-06-23), all 52 PDF pages: pp. 1-9 main text, pp. 10-14 supplement text (Secs. A-F), pp. 15-48 supplement figures, pp. 49-52 references (only looked up). v3 changes numbers against v2 (Sec. A). arXiv licence: non-exclusive distribution 1.0 (PDF kept local, note paraphrases). -->

## TL;DR

VQGAN: a conv VQ autoencoder trained with perceptual and patch-adversarial losses turns an image into
a short grid of codebook indices (16×16 for 256×256), which a GPT-2-style transformer models. It beats
PixelSNAIL on the same codes, makes up to megapixel images; ImageNet FID 15.78 (5.20 with rejection).

## Problem

Transformers' attention cost grows quadratically with sequence length, so pixel-level transformers were
limited to small images; CNNs are efficient but their locality bias is restrictive. Earlier two-stage
work used shallow, small-receptive-field codes (Sec. 1, Sec. 2, Sec. 3, pp. 1-3).

## Method

- **Stage 1** (Sec. 3.1, Eq. 2-7, pp. 3-4): encoder E and decoder G with a codebook of |Z| vectors of
  size n_z; each of h×w = H/f × W/f positions takes its nearest entry, with straight-through gradients
  and codebook and commitment terms. VQ-VAE's L2 reconstruction is replaced by a perceptual loss, and a
  patch-based discriminator adds an adversarial loss weighted by λ = ratio of the two losses'
  gradient norms at the decoder's last layer (δ = 1e-6).
- **Architecture** (Table 7, p. 11): encoder: convolution, m × (residual block, downsample), residual
  block, non-local (attention) block, residual block, GroupNorm, Swish, convolution to n_z; decoder
  mirrors it with upsampling. f = 2^m. No skip connections. One attention layer at the lowest
  resolution gathers global context (p. 4). λ is zero in an initial warm-up; at least one epoch is recommended as a rule of thumb (Sec. B, p. 11).
- **Bottleneck** (Table 8, p. 12): discrete indices. Typically m = 4 (f = 16), |Z| = 1024, n_z = 256;
  class-conditional ImageNet uses |Z| = 16384.
- **Stage 2** (Sec. 3.2, Eq. 8-10, p. 4, Sec. B, p. 11): the index grid, in raster order, is a sequence
  for a GPT-2 transformer that predicts the next index. A class label is a prepended token; spatial
  conditions (segmentation, depth, edges, pose, low resolution) get their own VQGAN whose indices are
  prepended, with the loss only on image indices.
- **High resolution** (Sec. 3.2, pp. 4-5, Sec. 4.3, p. 6): train on 16f×16f crops (16×16 codes), sample
  with a sliding attention window; needs roughly spatially invariant data or spatial conditioning
  (else condition on coordinates).
- **Cost limits** (Sec. 4, p. 5): 256 tokens is the longest sequence for GPT-2 medium (307M) on a 12 GB
  GPU. The 1.4B ImageNet model trained 2.4M steps (batch 16 × 8 accumulation), 45.8 days on one A100
  (Sec. A, p. 10).

## Assumptions

- A1: The first stage is a VQGAN trained on the dataset (or domain) being modelled and then frozen for the transformer (Sec. 3.2, p. 4, Sec. 4.1, p. 5).
- A2: Data are natural images or their label maps: ImageNet and subsets, LSUN, faces, Flickr landscapes, ADE20K, COCO-Stuff, DeepFashion, CIFAR-10 (Sec. 4, pp. 5-6, Table 8, p. 12).
- A3: The transformer sees at most 16×16 image codes at a time, with f chosen per experiment (Sec. 4, p. 5, Sec. 4.3, p. 6).
- A4: Sliding-window synthesis needs approximately spatially invariant statistics or spatial conditioning (Sec. 3.2, p. 5).
- A5: Samples use top-k or top-p decoding with k or p chosen per table, and some results use ResNet-101 classifier rejection (Sec. 4.4, p. 8).
- A6: FID and IS protocols as stated: for ImageNet, 50k samples against the whole training split with torch-fidelity; numbers for most competing methods are quoted from their papers, not recomputed (Sec. A, p. 10).

## Claims

- C1: On the same VQGAN codes the transformer has lower NLL than PixelSNAIL at equal training time and at equal steps (PixelSNAIL trains about 2× faster): equal steps / equal time / PixelSNAIL: RIN 4.78/4.84/4.96, LSUN-CT 4.63/4.69/4.89, ImageNet 4.78/4.83/4.96, depth-conditioned RIN 4.70/4.78/4.88, S-FLCKR 4.49/4.57/4.64 [A1, A2, A3] (Table 1, Sec. 4.1, p. 5).
- C2: Against a transformer on pixels (512-colour k-means) at a fixed budget on CIFAR-10, the transformer on f = 2 VQGAN codes (16×16) improves FID by 18.63% and samples 14.08× faster [A1, A2, A3] (Sec. 4.3, p. 7).
- C3: Context-rich codes are needed for global coherence: with 256 tokens on faces, f = 1 and 2 fail to form coherent structure, f = 8 gets overall structure with inconsistencies, only f = 16 gives high-fidelity samples; sampling is 3.86×, 65.81× and 280.68× faster than f = 1 (7258 s per sample on a GTX Titan X) for f = 2, 8, 16 [A1, A2, A3] (Sec. 4.3, pp. 6-7, Fig. 7, p. 8).
- C4: On faces, reconstruction error (LPIPS) rises with f: f2 0.11, f4 0.20, f8 0.23, f16 0.38, f32 0.63, f64 0.66; beyond f = 16 reconstructions are severely wrong, bounding sample quality however low the NLL [A1, A2, A3] (Fig. 11, p. 15, Sec. C, p. 11).
- C5: The critical f depends on the data: on S-FLCKR landscapes f = 32 still reconstructs faithfully, which the paper suggests may reflect greater perceptual sensitivity to faces than to textures [A1, A2] (Sec. C, p. 12, Fig. 13, p. 15).
- C6: At f = 8 with 8192 entries both DALL-E's VAE and VQGAN keep global structure, but the VAE's textures are blurry and VQGAN's crisp; at f = 16 some parts are no longer aligned with the input though they still look realistic, especially with slightly larger codebooks (visual) [A1, A2] (Sec. C, pp. 11-12, Fig. 12, p. 15).
- C7: ImageNet reconstruction FID (val / train): DALL-E 32×32, 8192: 32.01/33.88; VQGAN 16×16, 1024: 7.94/10.54; 16×16, 16384: 4.98/7.41; 32×32, 8192 (Gumbel): 1.49/3.24; 64×64 & 32×32, 512: 1.45/2.78; VQ-VAE-2 (same hierarchy): n/a / about 10 [A1, A2, A6] (Table 5, Sec. 4.4, p. 9).
- C8: Class-conditional ImageNet 256 (1.4B transformer, 16×16 codes): FID/IS without rejection 15.78/74.3 (k = 973, p = 0.88), 15.98/78.6 (k = 250, p = 1), 17.04/70.6 (mixed k) and 29.20/47.3 (k = 973, p = 1); with rejection 5.20/280.3 (k = 600, acceptance 0.05) [A1, A2, A3, A5, A6] (Table 4, p. 8).
- C9: The paper says it beats other autoregressive models (VQ-VAE-2 about 31 FID, DCTransformer 36.5) with about 10× fewer parameters than VQ-VAE-2 (estimated 13.5B), and surpasses BigGAN (7.53) and IDDPM (12.3) even at low rejection rates (but by Table 4 it is below BigGAN's FID only at acceptance 0.25 or lower, and below IDDPM's from acceptance 0.5); ADM-G reaches 4.59 [A1, A2, A3, A5, A6] (Sec. 4.4, Table 4, p. 8).
- C10: Semantic synthesis at 256 FID: COCO-Stuff 22.4 vs SPADE 22.6 (23.9 recalculated); ADE20K 35.5 vs SPADE 33.9 (35.7 recalculated) [A1, A2, A5, A6] (Table 2, p. 7).
- C11: Face synthesis at 256 FID: CelebA-HQ 10.2 (k = 400) vs PGGAN 8.0 and DC-VAE 15.8; FFHQ 9.6 (k = 300) vs StyleGAN2 3.8 and VQGAN + PixelSNAIL 21.9 [A1, A2, A5, A6] (Table 3, p. 8).
- C12: One recipe covers semantic, depth and edge-to-image, pose-guided, super-resolution and class-conditional synthesis, up to the megapixel range, with a VQGAN reusable across tasks (qualitative) [A1, A2, A3, A4] (Sec. 4.2, pp. 5-6).
- C13: Drastically overfit face transformers reproduce training images yet score better FID (3.86 CelebA-HQ, 2.68 FFHQ) than the best-validation-NLL checkpoints (10.2, 9.6): FID misses memorisation, validation NLL catches it [A1, A2, A6] (Sec. E, p. 13, Fig. 45, p. 45).
- C14: Token order matters: ImageNet NLL row-major 4.767, z-curve 4.810, alternate 4.812, spiral-out 4.889, spiral-in 4.901, subsample 5.015, at fixed initialisation and compute [A1, A2, A3] (Sec. F, pp. 13-14, Fig. 47, p. 47).
- C15: Only about 973 of the 16384 codebook entries of the ImageNet VQGAN are actually used [A1, A2] (Fig. 18, p. 20).

## Implementation notes

- The perceptual reconstruction loss L_rec is LPIPS, ref. [81]; its backbone is not stated, take it from the
  LPIPS paper or the authors' code, not read (source: p. 4).
- Channel widths C', C'', residual-block counts per level and discriminator depth are not stated; the design follows the DDPM U-Net without skips and a PatchGAN discriminator (source: Table 7, p. 11; take them from github.com/CompVis/taming-transformers, not read).
- The commitment weight is 1.0: v2 listed β = 0.25 but a bug meant it was never used (source: Sec. A, p. 10).
- Adversarial warm-up: λ = 0 for at least one epoch; longer warm-ups reconstruct better (source: Sec. B, p. 11; it names Eq. 5, the weight is in Eq. 6).
- A 320×224 frame at f = 16 is a 20×14 grid, 280 tokens (160×112 = 17,920 at f = 2); the paper gives no encoder or decoder FLOPs or latency (source: assumption: reader's arithmetic).

## Limitations / open questions

- Reconstruction quality degrades past a data-dependent f (Sec. 3.2, p. 5, Sec. C, p. 11).
- Some task-specific GANs have better FID (Sec. 4.4, p. 7).
- No ablation isolates the perceptual loss, the adversarial loss, the attention layer or the adaptive λ; the VQ-VAE and DALL-E comparisons also differ in architecture and codes.
- Inconsistencies: Sec. C says reconstruction error "decreases with f" though Fig. 11 shows it rising (p. 11, p. 15). Sec. 4.4's claim to beat non-adversarial models with more
  compression holds for the 16×16, 16384-entry model (train FID 7.41 vs VQ-VAE-2's about 10) but not the
  1024-entry one (10.54) (p. 9). "Surpasses BigGAN even for low rejection rates": at acceptance 1.0 its FIDs (15.78-29.20) are worse than BigGAN's 7.53, at 0.5 10.26 still is, at 0.25 7.35 is better (Table 4, p. 8).
- No train/test domain shift is tested for the first stage.
- Open question: the codes are trained to reconstruct appearance, including texture (perceptual and patch-adversarial terms), so nothing pushes art style out of them; a style-independent code would need a different objective or side input.
- Open question: whether small, exact game details (HUD digits, thin sprites) survive f = 16 given the misalignment in C6.

## Related

- extends [[vandenoord2017discrete]]: VQ autoencoder plus code prior, with perceptual and adversarial losses and a transformer prior.
- related [[johnson2016perceptual]]: cited among the sources for discriminator and perceptual losses; the loss used is LPIPS.
- uses [[he2016deep]]: a ResNet-101 classifier does the rejection sampling of class-conditional ImageNet samples (Sec. 4.4, p. 8).
- related [[ronneberger2015unet]]: its conv stacks drop the encoder-decoder skips so that all information passes through the codes.
- related [[yu2024tokenizer]]: later VQ-GAN-style tokenizer work with lookup-free quantisation.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
