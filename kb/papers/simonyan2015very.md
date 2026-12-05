---
id: simonyan2015very
title: Very Deep Convolutional Networks for Large-Scale Image Recognition
authors: [Karen Simonyan, Andrew Zisserman]
year: 2015
venue: ICLR 2015 (arXiv v6 read)
url: https://arxiv.org/abs/1409.1556
arxiv: 1409.1556
doi:
pdf_sha256: 83728f9efc21081792902b4c17a4657022d1e4a92ec81655c2427f4ef0755e50
tags: [convolutional-network, vgg, image-classification, imagenet, transfer-learning, localisation, supervised-pretraining]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# Very Deep Convolutional Networks for Large-Scale Image Recognition

<!-- Copy read: arXiv v6 (the ICLR 2015 camera-ready, 14 pages with appendices A-C). Licence: arXiv's
non-exclusive distribution licence; the note paraphrases and copies no figures. -->

## TL;DR

VGG: deepens a plain ConvNet from 11 to 19 weight layers using only 3×3 (and some 1×1) filters.
16-19 layers do best (ILSVRC single net 7.0% top-5 test error, two-net ensemble 6.8%), won ILSVRC-2014
localisation (25.3%), and the frozen features transfer to VOC and Caltech with a linear SVM.

## Problem

Follow-ups to AlexNet had varied first-layer filter size, stride and multi-scale testing; the effect
of depth, with other design choices held fixed, had not been measured at large scale (Sec. 1, p. 1).

## Method

- Input: 224×224 RGB minus the training-set mean RGB. All conv layers 3×3 (config C also 1×1), stride
  1, padding that keeps resolution; five 2×2 stride-2 max pools; then FC 4096, 4096, 1000, softmax;
  ReLU throughout. No LRN except in A-LRN; no batch or layer normalisation, no skip connections, no
  decoder or upsampling (Sec. 2.1, p. 2, Table 1, p. 3).
- Widths 64, 128, 256, 512, 512 in the five blocks (Sec. 2.2, p. 2, Table 1, p. 3). Conv layers per
  block (Table 1, p. 3):
  - A and A-LRN (11 weight layers): 1, 1, 2, 2, 2;
  - B (13): 2, 2, 2, 2, 2;
  - C (16): 2, 2, 3, 3, 3, the third in each being 1×1;
  - D (16, "VGG-16"): 2, 2, 3, 3, 3, all 3×3;
  - E (19, "VGG-19"): 2, 2, 4, 4, 4.
- Parameters in millions: A 133, B 133, C 134, D 138, E 144 (Table 2, p. 3).
- Receptive field: two stacked 3×3 layers see 5×5 and three see 7×7, with more nonlinearities and
  fewer weights (27C² against 49C² for C channels) than one 7×7 layer (Sec. 2.3, pp. 2-3).
- Objective: multinomial logistic regression (softmax over classes) on ILSVRC-2012 (1000 classes,
  1.3M train, 50K val, 100K test) (Sec. 3.1, p. 4, Sec. 4, p. 5).
- Training: SGD, batch 256, momentum 0.9, weight decay 5e-4, dropout 0.5 on the first two FC layers,
  learning rate 0.01 divided by 10 three times, 370K iterations (74 epochs). A is trained from random
  weights; deeper nets copy A's first four conv and three FC layers. Weights from N(0, 0.01 variance),
  biases 0 (Sec. 3.1, p. 4).
- Crops with flips and RGB colour shift from images whose smaller side S is 256, 384 (started from the
  256 weights) or jittered in [256, 512] (fine-tuned from the 384 weights) (Sec. 3.1, pp. 4-5).
- Test: FC layers turned into 7×7 and 1×1 convolutions, run densely over the whole image at scale Q,
  score map averaged, flips averaged; or multi-crop (50 crops per scale) (Sec. 3.2, p. 5).
- Transfer: drop the last layer, global-average-pool the 4096-d activations over locations, average
  or stack them over scales, L2-normalise, linear SVM; no fine-tuning (App. B, pp. 11-12).
- Localisation: last layer replaced by box regression (4-d shared or 4000-d per class), Euclidean
  loss, initialised from the classifier (App. A.1, p. 10).

## Assumptions

- A1: Pretraining is supervised 1000-class classification on ILSVRC-2012, about 1.3M labelled
  photographs (Sec. 4, p. 5)
- A2: Test images come from the same label set and distribution as the training images (reader's
  inference, Sec. 4, p. 5)
- A3: Networks follow one design: 3×3 (or 1×1) stride-1 convolutions, five 2×2 max pools, widths 64
  to 512 and three FC layers (Sec. 2, pp. 2-3)
- A4: Training uses the stated recipe, with deeper nets initialised from the shallow net A and random
  crop, flip and colour-shift augmentation (Sec. 3.1, p. 4)
- A5: Evaluation applies the network densely or on many crops over a rescaled image, with flips; the
  scales used are those stated per result (Sec. 3.2, p. 5)
- A6: Transfer targets are natural-photograph recognition datasets, with frozen weights, multi-scale
  pooled features and a linear SVM trained on target labels (App. B, pp. 11-13)
- A7: Localisation means one box for each of the top-5 predicted classes, correct when IoU exceeds
  0.5 (App. A, p. 10, App. A.2, p. 11)

## Claims

- C1: Local response normalisation does not help: A-LRN gets 29.7/10.5% top-1/top-5 validation error
  against A's 29.6/10.4%, and costs memory and time
  [A1, A2, A3, A4, A5] (Table 3, Sec. 2.1, Sec. 4.1, pp. 2-6)
- C2: Error falls with depth up to 16-19 layers and then saturates: at S=Q=256, top-1/top-5 are
  A 29.6/10.4, B 28.7/9.9, C 28.1/9.4, D 27.0/8.8, E 27.3/9.0; deeper nets might help on larger data
  [A1, A2, A3, A4, A5] (Table 3, Sec. 4.1, p. 6)
- C3: At equal depth, 3×3 filters (D) beat 1×1 (C), and C beats the shallower B: extra nonlinearity
  helps, but so does spatial context [A1, A2, A3, A4, A5] (Table 3, Sec. 4.1, p. 6)
- C4: A deep stack of small filters beats a shallow net of large ones: replacing each pair of 3×3
  layers in B with one 5×5 layer raises top-1 error by 7% on a centre crop (no table)
  [A1, A2, A3, A4] (Sec. 4.1, p. 6)
- C5: Training-scale jitter beats a fixed scale at one test scale: D is 27.0/8.8 (S=256), 26.8/8.7
  (S=384), 25.6/8.1 (S in [256, 512]); E is 27.3/9.0, 26.9/8.7, 25.5/8.0
  [A1, A2, A3, A4, A5] (Table 3, Sec. 4.1, p. 6)
- C6: Averaging over several test scales improves further: best single nets D and E with jitter reach
  24.8/7.5% top-1/top-5 validation error, and E 7.3% top-5 on test
  [A1, A2, A3, A4, A5] (Table 4, Sec. 4.2, p. 7)
- C7: Multi-crop is slightly better than dense evaluation and the two are complementary: E goes
  24.8/7.5 (dense), 24.6/7.4 (multi-crop), 24.4/7.1 (both); D 24.8/7.5, 24.6/7.5, 24.4/7.2
  [A1, A2, A3, A4, A5] (Table 5, Sec. 4.3, p. 7)
- C8: Model averaging: the 7-net ILSVRC submission has 7.3% top-5 test error (second place in
  ILSVRC-2014 classification); two multi-scale nets
  (D, E) reach 7.0% dense and 6.8% with dense plus multi-crop (23.7/6.8% top-1/top-5 validation)
  [A1, A2, A3, A4, A5] (Table 6, Sec. 4.4, Sec. 4.5, pp. 7-8)
- C9: Single-net test error of 7.0% top-5 beats a single GoogLeNet (7.9%); GoogLeNet's 7-net ensemble
  (6.7%) is still below VGG's best 6.8% [A1, A2, A3, A4, A5] (Table 7, Sec. 4.5, pp. 7-8)
- C10: In localisation with the ground-truth class and a centre crop, per-class regression beats
  shared regression (34.3 vs 36.4% error, FC-only fine-tuning) and fine-tuning all layers beats only
  the FC layers (33.1 vs 34.3%) [A1, A2, A3, A7] (Table 8, App. A.2, p. 11)
- C11: Dense multi-scale localisation with model fusion gets 26.9% validation and 25.3% test top-5
  error, winning ILSVRC-2014 localisation (GoogLeNet 26.7%, OverFeat 29.9% on test), with a simpler
  method than OverFeat's [A1, A2, A3, A4, A5, A7] (Table 9, Table 10, App. A.2, pp. 11-12)
- C12: Frozen ILSVRC features plus a linear SVM give mean AP 89.3 (D), 89.3 (E), 89.7 (both) on
  VOC-2007 and 89.0, 89.0, 89.3 on VOC-2012, against 82.4 and 83.2 for Chatfield et al.; a method
  pretrained on 2000 ILSVRC classes with detection assistance gets 90.3 on VOC-2012
  [A1, A3, A6] (Table 11, App. B, pp. 12-13)
- C13: The same features give mean class recall 91.8 ± 1.0 (D), 92.3 ± 0.5 (E), 92.7 ± 0.5 (both) on
  Caltech-101 (best prior 93.4 ± 0.5) and 85.0 ± 0.2, 85.1 ± 0.3, 86.2 ± 0.3 on Caltech-256 (best
  prior 77.6 ± 0.1) [A1, A3, A6] (Table 11, App. B, pp. 12-13)
- C14: On VOC-2012 action classification the D+E features reach mean AP 79.2 from the whole image and
  84.0 adding the person box, above the best prior 76.3, with no task-specific heuristics
  [A1, A3, A6] (Table 12, App. B, pp. 13-14)
- C15: Averaging descriptors across scales does about as well as stacking them on VOC, while stacking
  is better on Caltech; the authors explain this by object-scale variation in VOC versus objects
  filling Caltech images [A6] (App. B, pp. 12-13)
- C16: Synchronous data-parallel training gives a 3.75× speedup on 4 GPUs over one; a single net takes
  2-3 weeks on four Titan Black GPUs [A3, A4] (Sec. 3.3, p. 5)
- C17: Nets this deep can also be trained without the pretraining step, using Glorot and Bengio's
  random initialisation (stated as found after submission, no numbers) [A1, A3] (Sec. 3.1, p. 4)

## Implementation notes

- Receptive field, computed from the layer list (3×3 stride 1, 2×2 stride 2 pools): D sees 196 px at
  its last conv layer and 212 px after the last pool; E 252 and 268 px; output stride 32. The paper
  gives only the 5×5 and 7×7 stack figures (source: assumption)
- Cost at 224×224, computed from Table 1: about 15.5G multiply-adds for D and 19.6G for E, almost all
  in conv layers; the paper gives no operation count (source: assumption; He et al. 2016,
  arXiv 1512.03385, Sec. 3.3, states 19.6G for VGG-19)
- At 320×320 the conv trunk costs about 2.04× its 224 cost, about 31G for D (source: assumption)
- Of D's 138M parameters about 15M are in conv layers; the first FC layer alone (7×7×512 to 4096) is
  about 103M. A feature extractor for another head can drop the FC layers (source: assumption)
- Released weights: D and E, from the authors' project page; not downloaded or checked here
  (source: footnote 1, http://www.robots.ox.ac.uk/~vgg/research/very_deep/)
- The code is a modified Caffe (branched December 2013) (source: Sec. 3.3, p. 5)

## Limitations / open questions

- Depth gains saturate at 19 layers on this data (Sec. 4.1, p. 6)
- E is not better than D at a single fixed scale, and E's edge on Caltech (92.3 vs 91.8 ± 1.0,
  85.1 vs 85.0) is within or near the spread over splits (Table 3, p. 6, Table 11, p. 12)
- The ablations are single training runs with no seed spread (reader's observation).
- Deeper nets rely on initialisation from a shallower one in the reported experiments (Sec. 3.1, p. 4)
- Open question: nothing here measures which parts of the features carry content and which style or
  texture, or tests non-photographic domains. The paper only notes that others used the models for
  texture and material recognition (App. B, pp. 13-14).
- Open question: there is no upsampling path; whether images can be reconstructed from these features
  is not studied.

## Related

- extends [[krizhevsky2012imagenet]]: same objective and much of the training recipe, with a much
  deeper stack of 3×3 filters instead of large early filters; finds LRN does not help.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
