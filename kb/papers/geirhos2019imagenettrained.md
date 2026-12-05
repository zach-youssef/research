---
id: geirhos2019imagenettrained
title: ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness
authors: [Robert Geirhos, Patricia Rubisch, Claudio Michaelis, Matthias Bethge, Felix A. Wichmann, Wieland Brendel]
year: 2019
venue: ICLR 2019
url: https://arxiv.org/abs/1811.12231
arxiv: 1811.12231
doi:
pdf_sha256: 758c0fa11cbba89947e69e3ba4963961e1483a5013916b0b6afbe6f6ff2b56b8
tags: [texture-bias, shape-bias, robustness, data-augmentation, style-transfer, cnn]
area: generalization
area2: representation-learning
status: read
read: 2026-12-05
---

# ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness

<!-- Read: arXiv v3 (9 Nov 2022, the ICLR 2019 paper), 22 pages with appendix. -->

## TL;DR

On texture-versus-shape conflict images humans choose shape (95.9%), ImageNet CNNs mostly texture.
Training ResNet-50 on Stylized-ImageNet (AdaIN-restyled ImageNet) raises its shape choices from 22%
to 81%; adding it to ImageNet data improves accuracy, detection and ImageNet-C robustness.

## Problem

It was commonly assumed that CNNs recognise objects through increasingly complex shapes, while other
findings (texturised or patch-only inputs still classified, sketches failing) suggested local texture
suffices; the two had not been tested against each other quantitatively (Sec. 1, p. 2).

## Method

- **Psychophysics:** 48,560 trials, 97 observers, 16 entry-level classes, 224 × 224 stimuli shown for
  200 ms then a noise mask; CNN 1000-class outputs mapped to the 16 classes with WordNet
  (Sec. 2.1, p. 3, App. A.3, p. 12, Table 3, p. 13).
- **Stimuli:** original (160), greyscale, silhouette, edges, texture (48) and 1280 cue-conflict images
  made with [[gatys2016style]] transfer (one image's shape, another's texture); object and texture
  images are ones all four CNNs classified correctly (Sec. 2.2, pp. 3-4, App. A.6, pp. 14-15).
- **Definitions:** texture is an image region with spatially stationary statistics; shape is the
  contours describing the object's 3-D form, broader than the silhouette (Sec. 2.2, p. 4).
- **Stylized-ImageNet (SIN):** each ImageNet image (train and validation) stylised once with
  [[huang2017arbitrary]] AdaIN, α = 1.0, with a random painting from Painter by Numbers (79,434)
  (Sec. 2.3, p. 5, App. A.7, p. 17).
- **Models:** torchvision ResNet-50 (also ResNet-152, AlexNet, VGG-16) and BagNets, which are
  ResNet-50 variants with receptive fields limited to 9, 17 or 33 px (Sec. 3.2, pp. 5-6,
  App. A.5, pp. 13-14). Layer stack, normalisation and skips are those of the stock architectures;
  nothing here is an encoder-decoder, and the objective is ImageNet classification.
- **Training:** SIN: 60 epochs SGD, momentum 0.9, weight decay 1e-4, lr 0.1 cut ×0.1 at epochs 20
  and 40, batch 256. SIN+IN: both sets as one, 45 epochs, cuts at 15 and 30. Shape-ResNet: that model
  fine-tuned 60 epochs on IN, lr 0.01 cut at 30. All start from ImageNet-pretrained weights, which
  did better than from scratch (App. A.5, pp. 13-14).
- **Transfer test:** Faster R-CNN with each backbone on Pascal VOC 2007 and MS COCO
  (Sec. 3.3, p. 7, App. A.5, p. 14).

## Assumptions

- A1: Classification is evaluated on 16 entry-level object classes with CNN outputs mapped from the 1000 ImageNet classes
  as Sec. 2.1 describes; the 224 × 224 image size is from App. A.6 (Sec. 2.1, p. 3, App. A.6, p. 14)
- A2: Human data come from brief 200 ms presentations with a backward mask in a lab
  (Sec. 2.1, p. 3)
- A3: The networks are supervised ImageNet classifiers; SIN-trained ones are initialised from
  ImageNet-pretrained weights (App. A.5, pp. 13-14)
- A4: SIN is ImageNet restyled once per image by AdaIN at α = 1 with Painter by Numbers paintings
  (Sec. 2.3, p. 5, App. A.7, p. 17)
- A5: The task is object recognition or detection on natural images, where class labels survive
  restyling because global shape is retained (reader's inference, Fig. 3, p. 4)
- A6: Shape or texture bias is the share of each among the responses that match either the shape or
  the texture class of a cue-conflict image (Fig. 4, p. 6)
- A7: Distortion robustness uses the parametric distortions, images and human data of Geirhos et al.
  2018, in 16 classes (App. A.6, p. 17, footnote 4, p. 7)
- A8: Cue-conflict images are made by iterative style transfer between a single-object image and a
  texture image (Sec. 2.2, p. 4)

## Claims

- C1: Without cue conflict, CNNs and humans both recognise original, greyscale and texture images
  almost perfectly, but CNNs are much worse on silhouettes (AlexNet 44, GoogLeNet 49, VGG-16 48,
  ResNet-50 54%, humans 75%) and edges (40, 28, 24, 18%, humans 87%); the authors note domain shift
  as a confound [A1, A2, A3] (Fig. 2, p. 3, Sec. 3.1, p. 5)
- C2: On cue-conflict images humans pick the shape class in 95.9% of correct decisions; ImageNet
  CNNs lean to texture, shape / texture: VGG-16 17.2 / 82.8, GoogLeNet 31.2 / 68.8, AlexNet
  42.9 / 57.1, ResNet-50 22.1 / 77.9% [A1, A2, A3, A6, A8] (Sec. 3.1, p. 5, Fig. 4, p. 6)
- C3: Instructing humans to follow shape changes almost nothing; instructed to follow texture they
  still show a substantial shape bias [A1, A2, A6, A8] (App. A.8, pp. 17-19, Fig. 10, p. 19)
- C4: With texture filled into silhouettes instead of style transfer, humans still lean to shape and
  CNNs lean to texture less strongly; SIN ResNet-50 still picks shape more than IN ResNet-50. The
  authors call these harder to interpret [A1, A2, A3, A4, A6] (App. A.9, pp. 19-20, Fig. 12, p. 21)
- C5: Texture bias is not specific to ImageNet or one architecture: it appears in ResNet-101 trained
  on Open Images V2 and in ImageNet ResNet-152, DenseNet-121 and SqueezeNet1_1
  [A1, A6, A8] (Fig. 13, p. 22)
- C6: ResNet-50 top-5, train→test: IN→IN 92.9, IN→SIN 16.4, SIN→SIN 79.0, SIN→IN 82.6% without
  fine-tuning [A3, A4, A5] (Table 1, p. 6, Sec. 3.2, p. 5)
- C7: SIN cannot be solved from local texture: BagNet-33 / 17 / 9 top-5 IN→IN 86.4 / 80.3 / 70.0%
  but SIN→SIN 48.9 / 29.3 / 10.0% [A3, A4] (Table 1, p. 6)
- C8: SIN training raises ResNet-50's cue-conflict shape bias from 22% to 81%, near human level in
  many categories; the authors conclude texture bias comes from the training data, not the
  architecture [A1, A3, A4, A6, A8] (Sec. 3.2, p. 6, Fig. 5, p. 7, Sec. 4, p. 9)
- C9: ResNet-50 ImageNet top-1 / top-5: IN 76.13 / 92.86, SIN 60.18 / 82.62, SIN+IN 74.59 / 92.14,
  Shape-ResNet (SIN+IN then IN fine-tune) 76.72 / 93.28% [A3, A4, A5] (Table 2, p. 7)
- C10: Detection mAP50 (VOC 2007 / COCO): IN 70.7 / 52.3, SIN 70.6 / 51.9, SIN+IN 74.0 / 53.8,
  Shape-ResNet 75.1 / 55.2 [A3, A4, A5] (Table 2, p. 7)
- C11: ResNet-152 follows the pattern: top-1 / VOC mAP50 IN 78.31 / 76.9, SIN 65.26 / 75.0, SIN+IN
  77.62 / 77.3, fine-tuned 78.87 / 78.3 [A3, A4, A5] (Table 4, p. 18)
- C12: SIN-trained ResNet-50 is a few percent worse on clean images but better than IN-trained on
  almost all of 8 parametric distortions (noise, contrast, high-pass, eidolon, phase noise),
  approaching human robustness without seeing them in training; low-pass filtering (blur) is the
  exception [A3, A4, A7] (Sec. 3.3, pp. 7-8, Fig. 6, p. 8)
- C13: On those five clean-condition sets, IN / SIN / human accuracy is original 100 / 96 / 99,
  greyscale 100 / 98 / 98, silhouette 54 / 44 / 75, edges 18 / 49 / 87, texture 100 / 98 / 90%
  [A1, A2, A3, A4] (Fig. 9, p. 19)
- C14: ImageNet-C mean corruption error (lower is better), ResNet-50: IN 76.7, SIN 77.3, SIN+IN 69.3,
  SIN+IN fine-tuned on IN 73.8. SIN+IN without fine-tuning beats IN on 13 of 15 corruptions (not
  zoom blur 80.5 vs 79.9, brightness 57.8 vs 56.6) [A3, A4, A5] (Table 5, p. 18, Sec. 3.3, p. 8)
- C15: SIN alone does not lower mean corruption error (77.3 vs 76.7): it is better on 10
  corruptions and worse on defocus (88.8 vs 74.7), motion and zoom blur, brightness (79.0 vs 56.6)
  and JPEG (89.3 vs 76.8) [A3, A4, A5] (Table 5, p. 18)
- C16: Trained on SIN, AlexNet and VGG-16 also shift towards shape on cue-conflict images
  [A1, A3, A4, A6, A8] (Fig. 11, p. 20, App. A.5, p. 14)

## Implementation notes

- SIN was generated with github.com/naoto0804/pytorch-AdaIN at commit
  31e769c159d4c8639019f7db7e035a7f938a6a46; paintings at least 224 px, largest square crop
  downsampled (source: App. A.7, p. 17)
- Code, weights and behavioural data: github.com/rgeirhos/texture-vs-shape; SIN code:
  github.com/rgeirhos/Stylized-ImageNet; their licences are not stated in the paper
  (source: p. 3, p. 5, p. 12)
- AlexNet and VGG-16 SIN training used lr 0.001 and 0.01 (source: App. A.5, p. 14)
- No compute cost is reported; for scale, the ResNet paper gives 3.8G multiply-adds for its
  ResNet-50 at 224 × 224, not measured on the torchvision model used here (source: [[he2016deep]])
- Paper licence: arXiv non-exclusive distribution licence 1.0 (source: assumption: the arXiv
  abstract page's licence link, read 2026-12-05, not part of the paper); the appendix lists the
  licences of the example images (source: App. A.10, p. 20)

## Limitations / open questions

- Silhouette and edge results are confounded with domain shift (Sec. 3.1, p. 5)
- Many cue-conflict images were hard for both humans and CNNs (footnote 3, p. 5)
- SIN is more susceptible to blur, which the authors suggest may come from high frequencies in the
  paintings and reliance on sharp edges (Sec. 3.3, pp. 7-8)
- SIN lowers silhouette accuracy (54 to 44%) while raising edge accuracy: more shape bias on
  cue-conflict images is not better on every shape-only input (source of the observation: reader,
  over Fig. 9, p. 19)
- The 70.7 to 75.1 detection gain is Shape-ResNet's; SIN-only gives 70.6 (VOC) and 51.9 (COCO), so
  the gain needs IN data too (source of the observation: reader, over Table 2, p. 7)
- The gains of Table 2 are for the SIN+IN mixtures; the paper does not separate SIN's effect from
  the extra training epochs (source of the observation: reader, over App. A.5, pp. 13-14)
- C16's shift is read against Fig. 4's ImageNet-trained AlexNet and VGG-16, which are Caffe models,
  while the SIN-trained ones use torchvision architectures, so the two differ in more than training
  data (source of the observation: reader, over App. A.5, p. 14, Fig. 4, p. 6, Fig. 11, p. 20)
- Open question: in games, texture and colour often are the identity cue (tiles, teams); a shape
  bias could discard state. Not tested; the study is natural images only
- Open question: restyling frames as augmentation for a policy or encoder is the natural game
  analogue; this paper tests it only for classification and detection

## Related

- uses [[he2016deep]]: ResNet-50 and ResNet-152 are the architectures trained and compared
- uses [[simonyan2015very]]: VGG-16 is one of the networks whose bias is measured
- uses [[krizhevsky2012imagenet]]: AlexNet is one of the networks whose bias is measured
- uses [[gatys2016style]]: builds the cue-conflict stimuli with its optimisation-based transfer
- uses [[huang2017arbitrary]]: AdaIN transfer generates Stylized-ImageNet
- related [[khosla2020supervised]]: also reports ImageNet-C corruption error, from a training-loss
  change rather than a data change
- related [[hansen2023pretraining]]: frozen pretrained encoders there are fragile to colour and
  background shifts, where strong augmentation of training data helps

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
