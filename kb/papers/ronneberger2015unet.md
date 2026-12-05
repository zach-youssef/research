---
id: ronneberger2015unet
title: "U-Net: Convolutional Networks for Biomedical Image Segmentation"
authors: [Olaf Ronneberger, Philipp Fischer, Thomas Brox]
year: 2015
venue: MICCAI 2015
url: https://arxiv.org/abs/1505.04597
arxiv: 1505.04597
doi:
pdf_sha256: a3172b2124f38e260dc2c7ed968d87c31bc94dbc19a42a7ab3dcbd7534319c44
tags: [u-net, convolutional-network, encoder-decoder, skip-connections, semantic-segmentation, data-augmentation, biomedical-imaging]
area: segmentation
area2:
status: read
read: 2026-12-05
---

# U-Net: Convolutional Networks for Biomedical Image Segmentation

<!-- Read from arXiv v1 (2015-05-18), all 8 PDF pages. The supplementary material on the authors' page was not read. arXiv licence: non-exclusive distribution 1.0 (PDF kept local, note paraphrases). -->

## TL;DR

U-Net: a contracting conv path and a symmetric expanding path joined by copy-and-crop skips, trained
from a few dozen annotated images with strong elastic-deformation augmentation. It topped the ISBI EM
warping-error ranking and won two 2015 cell-tracking segmentation sets (IOU 0.92 and 0.78).

## Problem

Deep nets were thought to need thousands of annotated samples, and biomedical tasks need a label per
pixel (Sec. 1, p. 1). The prior sliding-window CNN (Ciresan et al.) ran once per patch, so was slow and
redundant, and traded localisation accuracy against context through patch size (Sec. 1, p. 2).

## Method

- **Contracting path** (Sec. 2, Fig. 1, p. 2, p. 4): repeated blocks of two unpadded 3×3 convolutions,
  each with ReLU, then 2×2 max pooling with stride 2; channels double at each downsampling:
  64, 128, 256, 512, then 1024 at the bottom after four poolings.
- **Expanding path** (Sec. 2, p. 4): each step upsamples, applies a 2×2 "up-convolution" that halves
  the channels, concatenates the cropped feature map of the same level from the contracting path, then
  two 3×3 convolutions with ReLU. A final 1×1 convolution maps 64 features to the classes. 23
  convolutional layers in total; no fully connected layers.
- **Sizes** (Fig. 1, p. 2): a 572×572×1 input gives a 388×388×2 output; the lowest resolution is
  28×28×1024 (the bottom block's input is 32×32). The input size must keep every pooled map even
  (Sec. 2, p. 4).
- **Valid convolutions and tiling** (Sec. 1, Fig. 2, p. 3): only pixels with full context are output;
  large images are segmented in overlapping tiles, with border context extrapolated by mirroring.
- **Loss** (Sec. 3, Eq. 1-2, pp. 4-5): pixel-wise softmax with cross entropy, weighted per pixel by a
  precomputed map w = w_c + w0 · exp(-(d1 + d2)² / (2σ²)): w_c balances class frequencies, d1 and d2
  are distances to the nearest and second nearest cell border; w0 = 10, σ ≈ 5 pixels. This
  up-weights the thin background borders added between touching cells.
- **Training** (Sec. 3, pp. 4-5): Caffe SGD, batch of one large tile, momentum 0.99; weights drawn from
  a Gaussian with standard deviation sqrt(2/N), N the incoming connections.
- **Augmentation** (Sec. 3.1, pp. 5-6): the network needs shift and rotation invariance and robustness
  to deformation and grey-value variation. Elastic deformations come from random displacements on a
  3×3 grid (Gaussian, 10 px standard deviation), bicubically interpolated. Dropout layers at the end
  of the contracting path.
- **Normalisation:** the paper describes no normalisation layer (Sec. 2-3, pp. 4-5).

## Assumptions

- A1: The task is supervised per-pixel classification, with annotated segmentation maps (Sec. 3, p. 4).
- A2: Deformation is a common, realistically simulatable variation in the data, so elastic augmentation teaches a useful invariance (Sec. 1, p. 3, Sec. 3.1, p. 6).
- A3: Test images come from the same imaging modality and specimen type as the training images; each task is trained and tested within one dataset (reader's inference, Sec. 4, pp. 6-7).
- A4: Images are grayscale microscopy (electron, phase contrast, DIC) (Sec. 4, pp. 6-7).
- A5: The EM result averages predictions over 7 rotated versions of the input, with no other pre- or post-processing (Sec. 4, p. 6).
- A6: Scores are the challenge rankings and metrics as of the paper's date (EM table dated 2015-03-06; test labels secret for EM) (Sec. 4, Table 1, p. 6, Table 2, p. 7).

## Claims

- C1: The network can be trained end-to-end from very few annotated images when strong augmentation is used; the three tasks have 30 (EM, 512×512), 35 and 20 (partially annotated) training images [A1, A2, A3, A4] (Abstract, p. 1, Sec. 4, pp. 6-7).
- C2: EM neuronal-structure segmentation: warping error 0.000353, rank 1, vs DIVE-SCI 0.000355, the sliding-window IDSIA 0.000420, DIVE 0.000430 and IDSIA-SCI (rank 10) 0.000653; human values 0.000005 [A1, A3, A4, A5, A6] (Table 1, Sec. 4, p. 6).
- C3: On the same EM ranking u-net's Rand error is 0.0382 and pixel error 0.0611: better than IDSIA (0.0504, 0.0613) but behind DIVE-SCI (0.0305, 0.0584) on both, with IDSIA-SCI lowest on Rand error (0.0189) and DIVE lowest on pixel error (0.0582) [A1, A3, A4, A5, A6] (Table 1, p. 6).
- C4: PhC-U373 (35 partially annotated training images): IOU 0.9203, vs second-best 2015 entry 0.83, KTH-SE (2014) 0.7953, HOUS-US 0.5323, IMCB-SG 0.2669 [A1, A3, A4, A6] (Table 2, Sec. 4, p. 7).
- C5: DIC-HeLa (20 partially annotated training images): IOU 0.7756, vs second-best 2015 entry 0.46, KTH-SE 0.4607, IMCB-SG 0.2935 [A1, A3, A4, A6] (Table 2, Sec. 4, p. 7).
- C6: Segmenting a 512×512 image takes less than a second on a recent GPU [] (Abstract, p. 1).
- C7: Training takes 10 hours on an NVidia Titan GPU (6 GB) [] (Sec. 5, p. 8).
- C8: The valid-convolution design with overlap-tiling segments arbitrarily large images seamlessly, without GPU memory limiting the resolution [] (Sec. 1, Fig. 2, p. 3).
- C9: The expanding path with many feature channels propagates context to high-resolution layers, and combining it with high-resolution contracting-path features allows precise localisation (an architectural argument; no ablation) [A1] (Sec. 1, pp. 2-3).
- C10: Random elastic deformations "seem to be the key concept" for training with very few annotated images (stated without an ablation) [A1, A2] (Sec. 3.1, p. 6).

## Implementation notes

- Learning rate, number of iterations, dropout rate and placement within the last contracting level, and grey-value and rotation augmentation ranges are not given (source: assumption: take them from the authors' released Caffe files, not read).
- Eq. 1 is printed without a minus sign; minimise the weighted negative log likelihood (source: assumption).
- The up-convolution is "upsampling followed by a 2×2 convolution"; the upsampling kind is not stated (source: Sec. 2, p. 4).
- Border per side between input and output is (572 - 388) / 2 = 92 px (source: Fig. 1, p. 2). The bottom feature's theoretical receptive field is 140×140 input pixels (source: assumption: reader's calculation from the layer stack; not in the paper).
- Parameters about 31.0M for 1 input channel and 2 classes. Convolution multiply-adds: about 167 G for a 572 tile (388 out), 33 G for 316 (132 out), 123 G for 508 (324 out); with padded convolutions instead (a variant, not this paper's), about 85 G for a square 320×320 input and 42 G for 224×224 (about 60 G for a 320×224 frame) (source: assumption: reader's calculation from Fig. 1, not in the paper).
- Under the paper's valid convolutions a 316 input yields only a 132×132 output, so covering a 320-wide frame needs mirrored context (a 508 tile gives 324) (source: assumption: reader's arithmetic from Fig. 1).

## Limitations / open questions

- No ablations: neither the skips, the wide expanding path, the weight map nor the augmentation is removed in any experiment (Sec. 4, pp. 6-7).
- The text gives DIC-HeLa IOU as 77.5%, Table 2 as 0.7756 (p. 7).
- The text says the only methods with better Rand error use dataset-specific post-processing of Ciresan et al.'s maps (Sec. 4, pp. 6-7); Table 1 shows only excerpted ranks, so this can't be checked beyond the two better rows shown.
- "Same network" across microscopy tasks means the architecture and recipe; no experiment applies weights trained on one domain to another (reader's reading, Sec. 4, pp. 6-7).
- Open question: for style-independent features, the skips carry full-resolution appearance past the bottom of the U, so the 1024-channel bottom map is not on its own a sufficient code of the image, and it is not trained to be one; the paper studies neither representation content nor style.
- Open question: there is no image decoder here: the output is a 2-class map, so reuse for image-to-image needs a different loss.

## Related

- related [[alonso2024diffusion]]: uses a 2D U-Net as the denoiser of a pixel-space world model.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
