---
id: zhu2017unpaired
title: "Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks"
authors: [Jun-Yan Zhu, Taesung Park, Phillip Isola, Alexei A. Efros]
year: 2017
venue: ICCV 2017 (read as the extended arXiv v7)
url: https://arxiv.org/abs/1703.10593
arxiv: 1703.10593
doi:
pdf_sha256: 4f0b004c8f9dce3baa15606283c4410fef452ea9f597acb78e45a9f86532d34c
tags: [cyclegan, image-translation, adversarial-training, cycle-consistency, unpaired-data, style-transfer, convolutional-encoder, domain-adaptation]
area: cross-domain-transfer
area2: graphics
status: read
read: 2026-12-05
---

# Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks

<!-- Read arXiv v7 (2020-08-24), 18 PDF pages, all read including App. 7 (p. 18); references pp. 16-17
skimmed. arXiv licence: non-exclusive distribution licence 1.0; this note paraphrases and copies no figures.
The project website and code were not read. -->

## TL;DR

CycleGAN learns image translators between two unpaired image sets: adversarial losses in both
directions plus an L1 cycle loss F(G(x)) ≈ x. It beats unpaired baselines on Cityscapes and maps,
stays below paired pix2pix on Cityscapes, handles colour and texture changes and rarely geometry.

## Problem

Image-to-image translation methods needed aligned input-output pairs, which are costly or undefined
(artistic style, zebra↔horse) (Sec. 1, p. 2). An adversarial loss alone only matches output
distributions: it does not pair an input with a meaningful output, and often mode-collapses (p. 2).

## Method

- Two generators G: X→Y and F: Y→X and discriminators D_Y, D_X (Sec. 3, p. 4, Fig. 3, p. 3).
- Objective: L_GAN(G, D_Y) + L_GAN(F, D_X) + λ L_cyc, with L_cyc = E||F(G(x)) - x||_1 +
  E||G(F(y)) - y||_1 (Eq. 1-4, pp. 4-5). The authors view it as two autoencoders, F∘G and G∘F,
  whose intermediate representation is an image in the other domain (Sec. 3.3, p. 5).
- In training the log-likelihood GAN loss is replaced by least squares; D trains on a buffer of 50
  past generated images; λ = 10; Adam, batch 1, from scratch, lr 2e-4 for 100 epochs then linear
  decay to 0 over 100 more (Sec. 4, p. 5). D's objective is halved; weights from N(0, 0.02) (p. 18).
- Optional identity loss ||G(y) - y||_1 + ||F(x) - x||_1, used for painting→photo to keep colour
  composition (Sec. 5.2, pp. 8-9), weight 0.5λ for Monet→photo and flower enhancement (p. 18).
- **Generator** (from Johnson et al. 2016; App. 7.2, p. 18): 7x7 conv 64 stride 1; 3x3 conv 128 and
  256, stride 2; 9 residual blocks (256 px and up) or 6 (128 px), each two 3x3 conv 256; two 3x3
  fractionally strided convs (stride 1/2) with 128 and 64 filters; 7x7 conv to 3 channels. Layers are
  conv-InstanceNorm-ReLU, with reflection padding. Downsampling is 4x, upsampling 4x. The listed
  layers have residual connections inside blocks and no encoder-to-decoder skips.
- **Discriminator** (p. 18, Sec. 4, p. 5): 70x70 PatchGAN, 4x4 conv-InstanceNorm-LeakyReLU(0.2)
  layers C64-C128-C256-C512, no InstanceNorm on the first, then a conv to a 1-channel output.
- Data (p. 18): Cityscapes 2975 images at 128x128; maps 1096 at 256x256; facades 400; edges→shoes
  about 50,000 (5 epochs); horse 939, zebra 1177, apple 996, orange 1020; Yosemite summer 1273,
  winter 854; art sets and 6853 photos at 256x256; iPhone 1813 vs DSLR 3326 flowers.
- Evaluation (Sec. 5.1.1, pp. 5-6): AMT real-vs-fake (25 participants per algorithm), FCN score
  (a segmenter run on generated photos) and Cityscapes segmentation metrics for photo→labels.

## Assumptions

- A1: Two image collections without paired examples, with some underlying relationship between the domains, for example two renderings of one scene (Sec. 1, p. 2).
- A2: The two mappings should be near-inverses of each other, ideally bijections (Sec. 1, p. 2).
- A3: Exactly two domains per trained model, one generator per direction (Sec. 3, p. 4).
- A4: The translation is mainly a change of colour and texture rather than geometry (Sec. 6, p. 9).
- A5: Test images come from the distribution of the training collections (Sec. 6, p. 9).
- A6: Quantitative results are on paired benchmarks (Cityscapes at 128x128, Google Maps at 256x256) with pairs used only for evaluation (Sec. 5.1, p. 5, App. 7.1, p. 18).
- A7: The generator and discriminator architectures and training settings of Sec. 4 (Sec. 4, p. 5, App. 7, p. 18).

## Claims

- C1: On AMT real-vs-fake at 256x256, CycleGAN fools participants on 26.8% ± 2.8% (map→aerial photo) and 23.2% ± 3.4% (photo→map) of trials, while CoGAN, BiGAN/ALI, SimGAN and feature loss + GAN stay at or below 2.6% [A1, A6, A7] (Table 1, p. 7).
- C2: On Cityscapes labels→photo FCN score (per-pixel / per-class / IOU), CycleGAN gets 0.52 / 0.17 / 0.11, above the best unpaired baseline per column (0.40 / 0.10 / 0.06) and below paired pix2pix (0.71 / 0.25 / 0.18) [A1, A6, A7] (Table 2, p. 7).
- C3: On Cityscapes photo→labels, CycleGAN gets 0.58 / 0.22 / 0.16, above the best unpaired baseline per column (0.50 / 0.13 / 0.08) and below pix2pix (0.85 / 0.40 / 0.32) [A1, A6, A7] (Table 3, p. 7).
- C4: Loss ablation, labels→photo FCN (per-pixel / per-class / IOU): cycle alone 0.22 / 0.07 / 0.02, GAN alone 0.51 / 0.11 / 0.08, GAN + forward cycle 0.55 / 0.18 / 0.12, GAN + backward cycle 0.39 / 0.14 / 0.06, full 0.52 / 0.17 / 0.11; on this direction GAN + forward cycle scores slightly above the full loss [A1, A6, A7] (Table 4, p. 7).
- C5: Loss ablation, photo→labels: cycle alone 0.10 / 0.05 / 0.02, GAN alone 0.53 / 0.11 / 0.07, GAN + forward 0.49 / 0.11 / 0.07, GAN + backward 0.01 / 0.06 / 0.01, full 0.58 / 0.22 / 0.16 [A1, A6, A7] (Table 5, p. 7).
- C6: A cycle loss in one direction only often causes training instability and mode collapse, especially for the removed direction; the authors conclude both the GAN and cycle terms are critical [A1, A2, A6, A7] (Sec. 5.1.4, p. 7, Fig. 7, p. 8).
- C7: Reconstructions F(G(x)) are often close to x at training and test time, even where one domain carries much more diverse information, as in map↔aerial photo [A1, A2, A7] (Sec. 5.1.5, p. 7, Fig. 4, p. 4).
- C8: Replacing the L1 cycle loss with an adversarial loss on the reconstructions did not improve performance in preliminary experiments [A1, A7] (Sec. 3.2, p. 4).
- C9: Without the identity loss, generators may change tint needlessly (daytime Monet paintings become sunset photos); the loss helps preserve input colour, shown qualitatively [A1, A7] (Sec. 5.2, pp. 8-9, Fig. 9, p. 9).
- C10: Colour and texture translations often succeed; geometric changes have had little success, e.g. dog→cat degenerates into minimal changes to the input, which the authors suggest may come from generator architectures tailored to appearance changes [A1, A7] (Sec. 6, p. 9, Fig. 17, p. 15).
- C11: Failures follow the training distribution: horse→zebra fails on a rider because the ImageNet wild horse and zebra sets hold no riding images [A1, A5, A7] (Sec. 6, p. 9, Fig. 17, p. 15).
- C12: The method sometimes permutes semantic classes (tree and building in photo→labels); a gap to paired training remains that may be very hard or impossible to close without weak semantic supervision [A1, A6, A7] (Sec. 6, p. 9).
- C13: Collection style transfer imitates a whole artist's collection rather than one artwork; compared qualitatively with Gatys et al., which needs style images close to the desired output and often fails to look photorealistic [A1, A4, A7] (Sec. 5.2, pp. 8-9, Fig. 15, p. 14, Fig. 16, p. 15).
- C14: At 512x512, CycleGAN's AMT fooling rates are 37.5% ± 3.6% (map→aerial) and 16.5% ± 4.1% (aerial→map), against pix2pix's 33.9% ± 3.1% and 8.5% ± 2.6% [A1, A6, A7] (footnote 3, p. 7).

## Implementation notes

- Bottleneck size: at 256x256 the residual blocks run on 64x64x256 maps, over 5 times as many values as the 256x256x3 input, so this generator has no compact embedding; the only constraint through an image is the translated image itself (source: assumption: reader's computation from App. 7.2, p. 18).
- Receptive field at the end of the residual stack: 157 pixels with 9 blocks, 109 with 6 (source: assumption: reader's computation from App. 7.2).
- Size and cost of one 9-block generator: about 11.4M conv weights; about 50G multiply-accumulates at 256x256, 38G at 224x224, 58G at 320x240; the 6-block net has about 7.8M and 35G at 256x256 (source: assumption: reader's computation; the paper reports no parameter, FLOP or timing figures for these).
- With stride 2 in all four C layers as App. 7.2 says, the discriminator's receptive field would be 94, not 70; stride 1 in C512 and in the output conv gives 70 (source: assumption: reader's computation).
- Least-squares losses: G minimises E[(D(G(x)) - 1)^2]; D minimises E[(D(y) - 1)^2] + E[D(G(x))^2] (source: Sec. 4, p. 5).
- Monet→photo trains on random square crops and runs on width-512 images (source: App. 7.1, p. 18).
- Output activation and the residual blocks' exact layer order are not stated; see the authors' code, linked from the paper and not read (source: assumption).

## Limitations / open questions

- Geometry, unseen content and class permutations fail (Sec. 6, p. 9); photo enhancement's average result is "considerably worse" than the shown successes (Fig. 14, p. 14).
- Translations on training data are often more appealing than on test data; most application results are qualitative and selected (Sec. 5.2, p. 8, Fig. 13, p. 13).
- Internal inconsistency: art set sizes are 526, 1073, 400, 563 (Cezanne, Monet, Van Gogh, Ukiyo-e) in Sec. 5.2 (p. 8) but 584, 1074, 401, 1433 in App. 7.1 (p. 18).
- Open question (reader's): close reconstruction through a poorer domain (C7) suggests G can hide source information in its output, so cycle consistency alone may not show that visible content is preserved.
- Open question (reader's): the model maps pixels to pixels per domain pair; it trains no shared style-free embedding, and N art styles would need further models.

## Related

- uses [[johnson2016perceptual]]: the generator architecture is adopted from it (Sec. 4, p. 5, App. 7.2, p. 18).
- uses [[he2016deep]]: the generator's residual blocks (Sec. 4, p. 5).
- uses [[simonyan2015very]]: VGG-16 relu4_2 features in the feature loss + GAN baseline (Sec. 5.1.2, p. 7).
- related [[ganin2016domain]]: also adversarial, but aligns feature distributions for a labelled task instead of translating images.
- related [[zhang2020correspondence]]: unpaired cross-domain maps for control from adversarial and cycle-consistency losses.
- related [[gatys2016style]]: single-image neural style transfer, which this paper compares with qualitatively (Sec. 5.2, pp. 8-9).
- related [[huang2018multimodal]]: the later MUNIT, with separate content and style codes; it uses CycleGAN as a baseline ([[huang2018multimodal#C5]]).

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
