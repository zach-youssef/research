---
id: krizhevsky2012imagenet
title: ImageNet Classification with Deep Convolutional Neural Networks
authors: [Alex Krizhevsky, Ilya Sutskever, Geoffrey E. Hinton]
year: 2012
venue: NIPS 2012
url: https://papers.nips.cc/paper_files/paper/2012/hash/c399862d3b9d6b76c8436e924a68c45b-Abstract.html
arxiv:
doi:
pdf_sha256: 90137160c57217953d5f61857e64ca58e85f06e1b13b4f475c918b1b582b9771
tags: [convolutional-network, alexnet, image-classification, imagenet, data-augmentation, dropout, supervised-pretraining]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# ImageNet Classification with Deep Convolutional Neural Networks

<!-- Copy read: the NeurIPS open proceedings PDF (9 pages). Neither the paper nor its proceedings
landing page was seen to state a licence; the note paraphrases and copies no figures. The
proceedings' supplementary zip was not fetched. -->

## TL;DR

AlexNet: five convolutional and three fully connected layers (60M parameters), trained supervised on
ImageNet on two GPUs with ReLUs, augmentation and dropout. 37.5/17.0% top-1/top-5 error on
ILSVRC-2010 and a winning 15.3% top-5 on ILSVRC-2012, against 26.2% for the next entry.

## Problem

Labelled image sets had been small (tens of thousands of images); recognising objects in realistic
settings needs far more data and a high-capacity model with the right priors. CNNs have those priors
(stationary statistics, local pixel dependencies) but had been too expensive to apply at scale to
high-resolution images (Sec. 1, pp. 1-2).

## Method

- Objective: 1000-way softmax, multinomial logistic regression on class labels (Sec. 3.5, p. 4).
- Data: ILSVRC subset of ImageNet (about 1.2M train, 50K validation, 150K test). Shorter side
  resized to 256, central 256×256 crop, per-pixel training-set mean subtracted (Sec. 2, p. 2).
- Layer stack on a 224×224×3 crop (Sec. 3.5, Fig. 2, pp. 4-5):
  - conv1: 96 kernels 11×11, stride 4 (55×55 maps); local response norm; max pool;
  - conv2: 256 kernels 5×5×48; response norm; max pool (27×27 before pooling);
  - conv3: 384 kernels 3×3×256; conv4: 384 kernels 3×3×192; conv5: 256 kernels 3×3×192, with no
    pooling or normalisation between them (13×13 maps); max pool after conv5;
  - FC 4096, FC 4096, 1000-way softmax. ReLU after every conv and FC layer.
- Downsampling is the stride-4 first layer plus three overlapping max pools (size 3, stride 2)
  (Sec. 3.4, Sec. 3.5, p. 4). There is no upsampling path or decoder and no skip connection.
- Normalisation: local response normalisation across 5 adjacent kernel maps at one position (k=2,
  n=5, α=1e-4, β=0.75), after ReLU; the authors call it brightness normalisation since no mean is
  subtracted (Sec. 3.3, p. 4). No batch or layer normalisation.
- Two-GPU split: half the kernels per GPU; conv2, conv4 and conv5 see only same-GPU maps, conv3
  and the FC layers see both (Sec. 3.2, Sec. 3.5, pp. 3-4).
- Augmentation: random 224×224 crops and horizontal flips of the 256×256 image; PCA-based RGB
  intensity jitter (Gaussian coefficients, std 0.1) (Sec. 4.1, pp. 5-6). Test: average the softmax
  over 4 corner crops, the centre crop and their mirrors (Sec. 4.1, p. 5).
- Dropout 0.5 on the first two FC layers; outputs scaled by 0.5 at test (Sec. 4.2, p. 6).
- SGD: batch 128, momentum 0.9, weight decay 5e-4; weights from N(0, 0.01²); biases 1 in conv2,
  conv4, conv5 and the hidden FC layers, else 0; learning rate 0.01, divided by 10 when validation
  error stalls (three times); about 90 epochs, five to six days on two GTX 580 3GB (Sec. 5, pp. 6-7).

## Assumptions

- A1: Training is supervised classification with labels, on the ILSVRC subset (1000 classes, about
  1.2M images) or, where said, on larger ImageNet releases (Sec. 2, p. 2, Sec. 3.5, p. 4, Sec. 6, p. 7)
- A2: Inputs are natural web photographs reduced to 224×224 crops of a 256×256 mean-subtracted RGB
  image (Sec. 2, p. 2, Sec. 4.1, p. 5)
- A3: Test images come from the same distribution and label set as the training or fine-tuning data
  (reader's inference, Sec. 2, p. 2)
- A4: Predictions are averaged over ten crops and mirrors at test time (Sec. 4.1, p. 5, footnote 5)
- A5: Component effects are measured within this large architecture and training recipe, which
  overfits substantially without augmentation and dropout (reader's inference, Sec. 4, p. 5)
- A6: Object identity is unchanged by translation, horizontal reflection and changes in the intensity
  and colour of illumination (Sec. 4.1, pp. 5-6)
- A7: The ReLU speed comparison is a four-layer CNN on CIFAR-10 with no regularisation and a learning
  rate chosen separately for each nonlinearity (Fig. 1, p. 3)
- A8: Hardware is GPUs with 3GB memory, which forces the network to be split across two (Sec. 3.2, p. 3)
- A9: The CIFAR-10 normalisation check uses a four-layer CNN that the paper does not describe, pointing
  to its code instead (Sec. 3.3, footnote 3, p. 4)

## Claims

- C1: On the ILSVRC-2010 test set the network reaches 37.5% top-1 and 17.0% top-5 error, against
  47.1/28.2% for the best 2010 competition entry (sparse coding) and 45.7/25.7% for the best later
  published result (SIFT + Fisher vectors) [A1, A2, A3, A4] (Table 1, Sec. 6, p. 7)
- C2: Without ten-crop averaging the ILSVRC-2010 errors are 39.0% top-1 and 18.3% top-5
  [A1, A2, A3] (footnote 5, p. 7)
- C3: On ILSVRC-2012, top-5 error is 18.2% (validation) for one CNN and 16.4% (validation and test)
  for five averaged; one CNN with a sixth conv layer pretrained on ImageNet Fall 2011 (15M images,
  22K classes) and fine-tuned gets 16.6% (validation); seven CNNs (two pretrained plus the five) get
  15.4% validation and 15.3% test, against 26.2% test for the second-best entry
  [A1, A2, A3] (Table 2, Sec. 6, p. 7)
- C4: On ImageNet Fall 2009 (10,184 classes, 8.9M images, half for training) the network with a sixth
  conv layer gets 67.4% top-1 and 40.9% top-5 error, against 78.1/60.9% previously published, on a
  split that differs from earlier authors' [A1, A2, A3] (Sec. 6, p. 7)
- C5: A four-layer CNN with ReLUs reaches 25% training error on CIFAR-10 six times faster than the
  same network with tanh units; the magnitude varies with architecture but ReLU networks are said to
  learn consistently several times faster [A7] (Fig. 1, Sec. 3.1, p. 3)
- C6: The two-GPU net lowers top-1/top-5 error by 1.7/1.2 points against a one-GPU net with half as
  many kernels per conv layer, and trains in slightly less time; the one-GPU net kept the full final
  conv and FC sizes, so the comparison favours it [A1, A2, A5, A8] (Sec. 3.2, footnote 2, p. 3)
- C7: Local response normalisation lowers top-1/top-5 error by 1.4/1.2 points
  [A1, A2, A5] (Sec. 3.3, p. 4)
- C8: Overlapping max pooling (size 3, stride 2) lowers top-1/top-5 error by 0.4/0.3 points against
  non-overlapping 2×2 stride 2 with the same output size, and such models overfit slightly less
  [A1, A2, A5] (Sec. 3.4, p. 4)
- C9: Without random crops and flips the network overfits substantially, which would have forced much
  smaller networks [A1, A2, A5, A6] (Sec. 4.1, p. 5)
- C10: PCA-based RGB intensity augmentation lowers top-1 error by over 1 point
  [A1, A2, A5, A6] (Sec. 4.1, p. 6)
- C11: Without dropout the network overfits substantially; dropout roughly doubles the iterations
  needed to converge [A1, A2, A5] (Sec. 4.2, p. 6)
- C12: The weight decay of 5e-4 was important for learning: it lowers training error, not only
  generalisation error [A1, A5] (Sec. 5, p. 6)
- C13: Depth matters: removing any convolutional layer gave worse performance, and removing any of
  the middle layers costs about 2 points of top-1 [A1, A2, A5] (Sec. 1, p. 2, Sec. 7, p. 8)
- C14: First-layer kernels learn frequency- and orientation-selective filters and colour blobs; with
  the restricted connectivity one GPU's kernels are largely colour-agnostic and the other's
  colour-specific, in every run [A1, A2, A8] (Fig. 3, p. 6, Sec. 6.1, p. 7)
- C15: Euclidean neighbours in the last 4096-d hidden layer are semantically similar images that are
  generally not close in pixel L2 (e.g. dogs and elephants in varied poses); this is shown
  qualitatively on a few examples [A1, A2, A3] (Fig. 4, Sec. 6.1, p. 8)
- C16: In a four-layer CNN on CIFAR-10, local response normalisation lowers test error from 13% to 11%
  [A9] (Sec. 3.3, footnote 3, p. 4)

## Implementation notes

- Padding isn't stated. The 55, 27 and 13 map sizes with a 224 input need padding (for example 2 on
  conv1 and conv2, 1 on conv3-5, with floor rounding) (source: assumption)
- The pool after conv5 then gives 6×6×256 = 9216 inputs to the first FC layer, which therefore holds
  about 37.7M of the 60M parameters (source: assumption)
- Receptive field, computed from the kernel and stride list: 163 px at conv5 (stride 16) and 195 px
  after the last pool (stride 32); the paper gives none (source: assumption)
- Cost at a 224 crop, computed with the two-GPU grouping and the shapes above: about 0.72G
  multiply-adds, about 0.67G in the conv layers and 0.06G in the FC layers; the paper gives no
  operation count (source: assumption)
- For a 320 px frame the FC layers' input size is fixed, so use the conv trunk only (its cost grows
  roughly with pixel count) or pool to 6×6 first (source: assumption)
- The authors' GPU code was published with the paper; it was not read (source: footnote 1)

## Limitations / open questions

- Network size was limited by GPU memory and training time; the authors expect better results from
  faster GPUs and more data (Sec. 1, p. 2)
- No unsupervised pretraining was used (Sec. 7, p. 8)
- Internal inconsistency: Fig. 2's caption gives 253,440 neurons for the first layer, while 55×55×96
  from the text is 290,400 (reader's arithmetic) (Fig. 2, p. 5)
- Internal inconsistency: each conv layer is said to hold at most 1% of the parameters, but conv3's
  3×3×256×384 weights are about 1.5% of 60M (reader's arithmetic) (Sec. 1, p. 2)
- The component ablations (C6-C8, C10, C13, C16) are single numbers with no seeds, spread or table.
- Open question: the representation is only ever trained and tested on photographs; nothing here says
  how it behaves on rendered or drawn art styles, or what it discards. The colour augmentation asks
  for invariance to illumination colour, not to style.
- Open question: there is no decoder, so whether these features can be inverted back to the image is
  not addressed.

## Related

- none

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
