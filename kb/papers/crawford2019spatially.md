---
id: crawford2019spatially
title: Spatially Invariant Unsupervised Object Detection with Convolutional Neural Networks
authors: [Eric Crawford, Joelle Pineau]
year: 2019
venue: AAAI 2019 conference paper
url: https://ojs.aaai.org/index.php/AAAI/article/view/4216
arxiv:
doi: 10.1609/aaai.v33i01.33013412
pdf_sha256: 47a7ade0a417d70e6ecc28c4ef1ac70bcbc9b49cecddb0f9cdcd495aca7f6298
tags: [object-discovery, unsupervised, vae, grid-cells, spair, many-objects, scaling, atari]
area: object-centric
area2:
status: read
read: 2026-11-28
---

# Spatially Invariant Unsupervised Object Detection with Convolutional Neural Networks

## TL;DR

SPAIR makes AIR's object detector convolutional: one object per grid cell, boxes relative to the
cell, so cost and difficulty don't grow with object count. On scattered MNIST AP is about 78 at 1
digit and 62 at 9 (AIR about 6), and a crop-trained net generalises to 84x84 images, up to 20 digits.

## Problem

Attend-Infer-Repeat (AIR) finds objects one per recurrent step, which becomes a hard exploration
problem with many objects, and its rendering step costs O(mno) per image, i.e. O(m^2 n^2) at fixed
density; AIR's largest reported experiments had at most 3 objects per image (Sec. 2, p. 2). The
paper wants unsupervised object detection for large images with many objects, without
bounding-box labels (Sec. 1, p. 1).

## Method

- A VAE whose latent is a set of objects, one per cell of an (H, W) grid, H = ceil(H_img / c_h),
  W = ceil(W_img / c_w) with fixed integer cell size (Sec. 4.1, p. 3). Per cell: z_what in R^A,
  z_depth, binary z_pres, and z_where = (y, x, h, w) (Sec. 4.1, p. 3).
- Box centre is the cell origin plus sigmoid(z) scaled between fixed bounds b^min and b^max (so an
  object centre lies near its cell); box size is sigmoid(z) times fixed anchor-like constants a_h,
  a_w, so the values mean the same whatever the image size (Eq. 2-6, Fig. 1, pp. 3-4). One object
  per cell is assumed; multiple per cell is called a straightforward extension (Sec. 4.1, p. 3).
- Prior: independent Normals on where/what/depth; z_pres prior puts a truncated Geometric
  distribution on the number of present objects, uniform over arrangements with that count, to
  push towards few objects (Sec. 4.2, p. 4). Details are in an online supplement.
- Encoder: a CNN maps the image to an (H, W) feature volume; cells are then processed in raster
  order (top-left to bottom-right). An MLP e^lat takes the cell's features plus already-sampled
  latents from nearby cells ("lateral connections", default reach 1 cell) and outputs the
  distributions of z_where, z_depth, z_pres; a spatial transformer extracts a glimpse at z_where and
  an object encoder gives z_what (Sec. 4.3, p. 4).
- Decoder: an object decoder gives an RGB patch plus transparency per cell; patches are placed
  with a spatial transformer, multiplied by z_pres, and composited using z_depth as a convex-
  combination weight; a monochrome background (mode of a few training images, or an MLP)
  (Sec. 4.4, p. 4).
- Training: ELBO with one sample, reparameterisation, z_pres as Concrete variables, rounded at
  validation and test (Sec. 4.5, p. 4). Because the encoder is convolutional, training can use small
  random crops while testing runs on whole images; this sidesteps the O(mno) rendering cost
  (Sec. 4.6, pp. 4-5).

## Assumptions

- A1: Objects are small relative to a grid cell neighbourhood, so each fits a local image region and there is at most one object centre per cell (Sec. 4.1, Sec. 4.6, pp. 3-5).
- A2: Backgrounds are monochrome (a single colour or a per-image MLP output) (Sec. 4.4, p. 4).
- A3: Test objects have a similar scale to training objects, since the box size is fixed anchors times a sigmoid (reader's inference, Eq. 6, p. 3).
- A4: Experiments use synthetic or simple scenes (scattered MNIST, SET cards, Space Invaders frames), with ground-truth boxes only for evaluation (Sec. 5, pp. 5-8).

## Claims

- C1: On 48x48 scattered MNIST (14x14 digits), with AIR and DAIR told the true object count, SPAIR's AP (IoU 0.1:0.1:0.9) degrades gently from about 78 at 1 digit to about 62 at 9 digits, while AIR falls to under 10 beyond 5 digits and DAIR to about 5; read off the plot [A1, A2, A4] (Sec. 5.1, Fig. 2, p. 5).
- C2: A simple connected-components baseline (ConnComp) beats SPAIR at 1 digit (about 98 AP) and is about equal at 3 digits (both about 69), read off the plot; but drops below SPAIR from about 5 digits (about 50 vs 67) and to about 37 at 9 digits, since it cannot separate overlapping digits [A1, A2, A4] (Sec. 5.1, Fig. 2, p. 5).
- C3: SPAIR trained only on 48x48 random crops of 84x84 images, run on full 84x84 images, generalises to more digits than seen in training: AP stays about 60 out to 20 digits for models trained on 6-10 or 11-15 digits (no significant difference between those two) [A1, A2, A4] (Sec. 5.2, Fig. 3, p. 6).
- C4: The 1-5-digit-trained model degrades more on crowded test images, and count absolute error grows with test digit count for all models, remaining below about 1 up to 20 digits for the 6-10 and 11-15 models; ConnComp's count error reaches about 2.8 [A1, A2, A4] (Sec. 5.2, Fig. 3, p. 6).
- C5: Replacing the lateral connections by none lowers AP in the 11-15 digit condition from about 60 to about 48 and greatly raises count error (absolute error about 3 vs under 1 at 20 digits, 0-1 error near 0.95 vs about 0.55); the authors call them crucial, which may, for instance, help the network avoid detecting the same object multiple times; this run used a slightly different architecture and tuning, so it is not comparable to Fig. 3 [A1, A2, A4] (Sec. 5.5, Fig. 7, p. 8).
- C6: As a front-end for downstream tasks, SPAIR's objects support summing five digits, with both Fixed and Unfixed encoder variants well above ConvNet, ConnComp and AIR from about 16k training examples on (at 1-4k all methods except TrueBB are at about 0.05-0.1, read off the plot) (Unfixed about 0.69 accuracy at 128k training examples vs TrueBB about 0.86) but below the ground-truth-box upper bound TrueBB [A1, A2, A4] (Sec. 5.3, Fig. 4, p. 7).
- C7: On the SET card task (7 overlapping cards, three backgrounds, 128k training examples) SPAIR features give 57.9% test accuracy, close to TrueBB (57.7%) and above a plain ConvNet (50.1%) [A1, A4] (Sec. 5.3, Table 1, Fig. 5, p. 7).
- C8: Trained on random 48x48 crops of Space Invaders frames from a random policy and run on full 210x160 frames, SPAIR yields bounding boxes on the sprites; shown qualitatively only [A1, A2, A4] (Sec. 5.4, Fig. 6, pp. 7-8).

## Implementation notes

- Cell sizes, bounds b^min/b^max, a_h, a_w, glimpse and object-patch sizes, the Geometric parameter, learning rate and network sizes are not in the main text; the paper points to an online supplement and code (source: Sec. 5, p. 5, github.com/e2crawfo/auto_yolo, e2crawfo.github.io/misc/aaai_2019_supplementary.pdf, not read).
- Downstream classifier: LSTM with 128 hidden units (256 for SET) over the detected objects (source: Sec. 5.3, pp. 6-7).
- Average Precision is the COCO-style AP over IoU 0.1 to 0.9 in steps of 0.1 (source: Sec. 5.1, footnote 3, p. 5).
- ConnComp threshold tau is a model parameter, its value unstated (source: Sec. 5.1, p. 5).

## Limitations / open questions

- The paper's scenes are synthetic digits, cards and one Atari game; Space Invaders is shown only as qualitative figures, no AP (Sec. 5.4, p. 8).
- At most 20 digits per image, objects of one scale and monochrome backgrounds; no objects of size 2-6 px.
- Open question: with one object per cell and a cell larger than the object, do very small, densely packed objects (several centres per cell) break the one-per-cell assumption? The paper only calls multiple per cell an extension.
- Open question: the decoder compositing still costs O(cells) patches per image, so full-image training cost at 100+ objects is unmeasured here (Sec. 4.6, p. 4).
- No wall-clock compute numbers are reported.

## Related

- related [[lin2020space]]: SPACE later combined this grid-cell foreground design with a spatially parallel formulation and a slot-based background.
- related [[locatello2020slot]]: the slot-based alternative to per-cell object latents.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
