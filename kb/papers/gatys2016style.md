---
id: gatys2016style
title: Image Style Transfer Using Convolutional Neural Networks
authors: [Leon A. Gatys, Alexander S. Ecker, Matthias Bethge]
year: 2016
venue: CVPR 2016
url: https://openaccess.thecvf.com/content_cvpr_2016/html/Gatys_Image_Style_Transfer_CVPR_2016_paper.html
arxiv: 1508.06576
doi:
pdf_sha256: 75db9bdc40cdfc7ecf76d3d459dca783a1728ad0393fd147b464300d6575c8cf
tags: [style-transfer, texture, cnn, gram-matrix, image-synthesis]
area: representation-learning
area2: graphics
status: read
read: 2026-12-05
---

# Image Style Transfer Using Convolutional Neural Networks

<!-- Read: the CVPR 2016 open access PDF (CVF, 10 pages), the version pdf_sha256 and all page
numbers refer to. arXiv 1508.06576 ("A Neural Algorithm of Artistic Style", v2) is the earlier
preprint, with a different title; it was not read. -->

## TL;DR

Optimises an image's pixels so that a frozen VGG-19 sees one photo's deep features (content) and an
artwork's multi-layer Gram matrices (style). Shows the two are largely, not completely, separable;
results are qualitative, and a ~512 px image can take up to an hour on a K40.

## Problem

Earlier texture-transfer methods constrain a (mostly non-parametric) texture synthesis with
low-level features of the target image only; separating semantic content from style needs image
representations that model the two independently, shown before only for restricted data such as
faces, fonts and digits (Sec. 1, pp. 1-2).

## Method

- **Network:** the 16 convolutional and 5 pooling layers of VGG-19, trained for ImageNet object
  recognition and localisation, no fully connected layers, ReLU only, no normalisation layers.
  Weights are rescaled so each filter's mean activation over images and positions is 1, which
  leaves the output unchanged. Average pooling replaces max pooling for synthesis (Sec. 2, p. 3).
- Feature maps per block, from the diagram: conv1 (2 layers) 64, conv2 (2) 128, conv3 (4) 256,
  conv4 (4) 512, conv5 (4) 512, with pooling between blocks (Fig. 2, p. 4).
- **Content:** layer l's responses F^l (N_l filters × M_l positions); loss ½ Σ (F^l − P^l)²
  against the photo's responses P^l (Eq. 1, Sec. 2.1, p. 3).
- **Style:** Gram matrix G^l_ij = Σ_k F^l_ik F^l_jk, correlations between filters summed over
  positions (Eq. 3, p. 3). Layer loss E_l = Σ (G^l − A^l)² / (4 N_l² M_l²); style loss Σ w_l E_l
  (Eq. 4-5, p. 4).
- **Transfer:** minimise α L_content + β L_style over the pixels of an image started from white
  noise, with L-BFGS; the style image is first resized to the content image's size; no image prior
  (Eq. 7, pp. 4-6).
- **Defaults:** content on conv4_2; style on conv1_1, conv2_1, conv3_1, conv4_1, conv5_1 with
  w_l = 1/5 (Sec. 3, p. 6).
- Nothing is trained: there is no encoder-decoder, no embedding bottleneck and no learned decoder;
  the "decoder" is gradient descent on pixels (Sec. 2.3, pp. 4-6).

## Assumptions

- A1: Features come from a VGG-19 pretrained with labels on ImageNet object recognition and
  localisation (normalised weights) (Sec. 2, p. 3)
- A2: The image is synthesised by iterative per-image pixel optimisation against that network (Eq. 7,
  Sec. 2.3, pp. 4-6)
- A3: Style is taken to be what multi-layer Gram matrices capture, and success is judged by eye: the
  output "looks like" the style image and shows the content image's objects and scenery (Sec. 4, p. 8)
- A4: Images are natural photographs and paintings, synthesised at about 512 × 512 pixels
  (Sec. 4, p. 8)
- A5: Average pooling is used in place of max pooling (Sec. 2, p. 3)

## Claims

- C1: Reconstructions from conv1_2, conv2_2 and conv3_2 responses reproduce the input almost
  perfectly; from conv4_2 and conv5_2 detailed pixel information is lost while objects and their
  arrangement are preserved [A1, A2] (Fig. 1, p. 2, Sec. 2.1, p. 3)
- C2: Gram matrices over several layers give a stationary, multi-scale representation that captures
  texture but discards the global arrangement of the scene; adding higher layers matches style
  structures at increasing scale [A1, A2, A3] (Sec. 2.2, pp. 3-4, Fig. 1, p. 2)
- C3: Content and style representations are "well separable": each can be manipulated independently
  to produce perceptually meaningful images mixing a photo's content with an artwork's style
  [A1, A2, A3, A4, A5] (Sec. 3, p. 6, Fig. 3, p. 5)
- C4: Separation is not complete: usually no image matches both constraints perfectly, and α/β
  trades them off smoothly, from a texturised version of the artwork with hardly any photo content
  (α/β = 10⁻⁴) to a clearly identifiable photo with weakly matched style (10⁻¹)
  [A1, A2, A3, A5] (Sec. 3.1, p. 6, Fig. 4, p. 6)
- C5: Matching style up to higher layers preserves local structures at larger scales and usually
  gives the visually most appealing, smoother images [A1, A2, A3, A5] (Sec. 3.2, p. 6)
- C6: Content matched on conv2_2 keeps much fine pixel structure, so the artwork's texture looks
  merely blended over the photo; on conv4_2 edges and colour map change to agree with the style
  while the content stays displayed (both at α/β = 10⁻³) [A1, A2, A3, A5] (Sec. 3.2, p. 7, Fig. 5, p. 7)
- C7: Initialising from the content or style image biases the result somewhat towards its spatial
  structure but has no strong effect; only noise initialisation yields arbitrarily many different
  outputs [A1, A2, A3, A5] (Sec. 3.3, p. 7, Fig. 6, p. 7)
- C8: Photo-to-photo transfer (New York by night onto London by day, content initialisation,
  α/β = 10⁻²) takes over much of the colour and lighting, but photorealism is not fully preserved
  [A1, A2, A3, A5] (Sec. 3.4, p. 7, Fig. 7, p. 8)
- C9: The unit count and the optimisation dimension grow linearly with pixel count; at about
  512 × 512 synthesis could take up to an hour on an Nvidia K40, depending on size and stopping
  criteria, which rules out online or interactive use [A2, A4] (Sec. 4, p. 8)
- C10: Outputs sometimes carry low-level noise resembling the network's filters, most visible when
  both inputs are photographs [A1, A2, A5] (Sec. 4, p. 8)

## Implementation notes

- Values per figure: α/β = 1e-3 (Fig. 3B), 8e-4 (3C), 5e-3 (3D), 5e-4 (3E, 3F) (source: Sec. 3, p. 6)
- Kernel sizes and strides are not stated; VGG-19 uses 3×3 stride-1 convolutions with padding and
  2×2 stride-2 pooling (source: [[simonyan2015very]])
- With those layers conv4_2 sits at 1/8 resolution with an 84 px receptive field and conv5_1 at
  1/16 with 156 px, so on a 224-320 px game frame the style layers see a large part of the frame
  (source: assumption, the reader's calculation)
- No timing or operation count is given below 512 px; the up-to-an-hour figure is for the whole
  optimisation, not one forward pass (source: Sec. 4, p. 8)
- L-BFGS iteration count and stopping rule are not stated (source: assumption: choose and record)
- Licence of the copy read: CVF open access version, "identical to the version available on IEEE
  Xplore" apart from the watermark; no reuse licence printed (source: p. 1)

## Limitations / open questions

- Resolution and speed, and low-level noise (Sec. 4, p. 8)
- Style is not well defined (brush strokes, colour map, shapes, composition, subject), so complete
  separation may be impossible; the success criterion is "neither mathematically precise nor
  universally agreed upon" (Sec. 4, p. 8)
- No quantitative evaluation, user study or baseline comparison (source of the observation: reader,
  over Sec. 3, pp. 6-7)
- Inconsistency: the Fig. 2 diagram writes E_L and L_content as unnormalised sums and its caption
  says "mean squared difference", while Eq. 1 uses ½ Σ and Eq. 4 divides by 4 N² M² (Fig. 2, p. 4)
- Authors' speculation, not tested: object-recognition training forces invariance to identity-
  preserving variation, which would favour factorising content from appearance (Sec. 4, p. 8)
- Open question: whether this split holds for game art (flat colours, sprites, pixel art), where
  ImageNet features are further from their training domain; nothing here tests it

## Related

- uses [[simonyan2015very]]: its pretrained VGG-19 supplies both the content and the style features
- related [[hansen2023pretraining]]: its frozen pretrained encoders are fragile to visual shift
  (random colours, video backgrounds), the problem a content/appearance split would have to solve

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
