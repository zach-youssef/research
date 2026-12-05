---
id: huang2018multimodal
title: Multimodal Unsupervised Image-to-Image Translation
authors: [Xun Huang, Ming-Yu Liu, Serge Belongie, Jan Kautz]
year: 2018
venue: ECCV 2018
url: https://arxiv.org/abs/1804.04732
arxiv: 1804.04732
doi:
pdf_sha256: bf260f5e089b59a381098034feddf8521967cfd0f60ee0ce6700b3629f76e21a
tags: [image-translation, disentanglement, style-code, adain, gan]
area: cross-domain-transfer
area2: representation-learning
status: read
read: 2026-12-05
---

# Multimodal Unsupervised Image-to-Image Translation

<!-- Read: arXiv v2 (14 Aug 2018), 23 pages with appendices A-C. -->

## TL;DR

MUNIT splits each image into a spatial content code shared by two domains and an 8-D domain-specific
style code, learned unpaired with reconstruction and GAN losses; translation swaps in a sampled or
example style. On edges to shoes/handbags it nears paired BicycleGAN in quality and diversity.

## Problem

Unpaired image-to-image translation was mostly deterministic or unimodal although the target
conditional p(x2 | x1) is multimodal; injected noise tends to be ignored, and multimodal
BicycleGAN needs paired data (Sec. 1-2, pp. 1-3).

## Method

- **Assumed generative model:** image x_i = G_i(c, s_i), content c shared by both domains, style s_i
  domain-specific, G_i deterministic with inverse encoders. The paper calls content the underlying
  spatial structure and style its rendering (Sec. 2, p. 3, Sec. 3.1, p. 4).
- **Translation:** x_{1→2} = G_2(E_1^c(x1), s2), s2 drawn from N(0, I) or encoded from an example
  target image (Sec. 3.2, p. 4, p. 14).
- **Losses:** L1 reconstruction of the image, and of the content and style codes after decoding and
  re-encoding; an LSGAN adversarial loss per domain with 3-scale discriminators; total with weights
  λx = 10, λc = 1, λs = 1 (Eq. 1-5, pp. 5-6, p. 8, App. B.1, p. 22). An explicit style-augmented
  cycle loss is optional (Eq. 6, p. 7).
- **Content encoder:** c7s1-64, d128, d256, then 4 residual blocks of 256, all with instance norm
  (App. B.2, p. 22, p. 7). So content is a 256-channel map at 1/4 resolution (from App. B.2).
- **Style encoder:** c7s1-64, d128, d256, d256, d256, global average pooling, fc8; no IN, because
  IN would remove the feature mean and variance that carry style (p. 8, App. B.2, p. 22).
- **Decoder:** 4 residual blocks of 256 with AdaIN whose scale and shift an MLP produces from the
  style code, then u128, u64, c7s1-3 (Eq. 7, p. 8, App. B.2, p. 22). No encoder-decoder skip
  connections appear in the listing or Fig. 3 (p. 8).
- Notation: c7s1-k is a 7×7 stride-1 conv, dk a 4×4 stride-2 conv, Rk two 3×3 convs with a residual
  link, uk 2× nearest upsampling then 5×5 conv; ReLU generator, leaky ReLU (0.2) discriminator
  d64, d128, d256, d512 (App. B.2, p. 22).
- **Domain-invariant perceptual loss:** VGG feature distance after instance-normalising the features;
  used (weight 1) on street scenes and Yosemite (pp. 8-9, App. B.1, p. 22).
- **Training:** Adam (β1 0.5, β2 0.999), lr 1e-4 halved every 100,000 iterations, batch 1, random
  mirroring, 8-D style code on all datasets (App. B.1, p. 22).
- **Data:** edges↔shoes and edges↔handbags (used unpaired); house cats, big cats, dogs (4 unlabelled
  modes each); SYNTHIA↔Cityscapes and summer↔winter street scenes; Yosemite HD, 3253 summer and
  2385 winter photos, short side 1024 (Sec. 5.4, p. 10).
- **Metrics:** AMT preference (500 questions per comparison, 5 workers each); LPIPS diversity over
  1900 output pairs from 100 inputs (AlexNet); CIS and IS with a fine-tuned Inception-v3, 100
  inputs × 100 samples (Sec. 5.2, pp. 9-10).

## Assumptions

- A1: Images of both domains are generated from a content code shared across the domains and a
  domain-specific style code (partially shared latent space) (Sec. 3.1, p. 4)
- A2: Each domain's generator is deterministic and has an inverse encoder (Sec. 3.1, p. 4)
- A3: Networks have enough capacity and the optimum of the losses is reached (App. A, p. 20)
- A4: One model is trained per pair of domains on unpaired image collections of both, so the target
  domain is available at training time (Sec. 3.1, p. 4, Sec. 5.4, p. 10)
- A5: Content is spatial structure and style its rendering (Sec. 2, p. 3)
- A6: Quality and diversity are judged by AMT preference, LPIPS, and CIS/IS with classifiers of the
  target domain's modes (Sec. 5.2, pp. 9-10)
- A7: The translated image distributions match the data marginals of both domains (Prop. 1, p. 6,
  App. A, p. 21)
- A8: Strict cycle consistency holds: translating there and back returns the starting image (App. A,
  p. 21)

## Claims

- C1: Some choice of encoders and decoders that invert each other and match both image marginals
  minimises the total loss [A2, A3, A7] (Prop. 1, p. 6, App. A, pp. 19-20)
- C2: At optimality p(c1) = p(c2) and each encoded style distribution equals its Gaussian prior,
  which the authors read as the content space becoming domain-invariant [A1, A2, A3]
  (Prop. 2, p. 6, App. A, p. 20)
- C3: At optimality the two joint distributions p(x1, x1→2) and p(x2→1, x2) match, and a
  style-augmented cycle consistency holds (translating back with the original style returns the
  image) [A1, A2, A3] (Prop. 3, Prop. 4, p. 7, App. A, pp. 20-21)
- C4: With matched marginals, strict cycle consistency forces both translations to be deterministic,
  so it is too strong for multimodal translation [A7, A8] (p. 7, App. A, p. 21)
- C5: Edges→shoes, preference over MUNIT / LPIPS diversity: UNIT 37.4% / 0.011, CycleGAN 36.0% /
  0.010, CycleGAN with noise 29.5% / 0.016, MUNIT 50% / 0.109, paired BicycleGAN 56.7% / 0.104,
  real data diversity 0.293 [A4, A6] (Table 1, p. 11)
- C6: Edges→handbags: UNIT 37.3% / 0.023, CycleGAN 40.8% / 0.012, CycleGAN with noise 45.1% / 0.011,
  MUNIT 50% / 0.175, BicycleGAN 51.2% / 0.140, real data diversity 0.371 [A4, A6] (Table 1, p. 11)
- C7: Ablation (preference, diversity; shoes then handbags): without image reconstruction 6.0%,
  0.213 and 29.0%, 0.191; without content reconstruction 20.7%, 0.172 and 9.3%, 0.185; without style
  reconstruction 28.6%, 0.070 and 24.6%, 0.139 (partial mode collapse). The first two lose quality,
  the third both quality and diversity [A4, A6] (Table 1, p. 11, pp. 11-12, Fig. 4, p. 11)
- C8: Over the 6 animal translation tasks, average CIS / IS: MUNIT 1.039 / 1.050, UNIT 0.115 / 0.826,
  CycleGAN 0.076 / 0.813, CycleGAN with noise 0.068 / 0.762; MUNIT is highest on both metrics in
  every task [A4, A6] (Table 2, p. 14)
- C9: In animal translation the shape changes significantly but the pose is overall preserved, and
  samples cover several fine-grained categories [A4, A5] (p. 12, Fig. 6, p. 12)
- C10: On driving and Yosemite scenes one input yields diverse renderings (rain, snow, sunset,
  lighting, amounts of snow or leaves) [A4, A5] (p. 13, p. 14, Fig. 7, p. 13, Fig. 8, p. 13)
- C11: Encoding the style from an example target image controls the output's appearance, and results
  look significantly more faithful and realistic than Gatys, patch-based, AdaIN and WCT transfer,
  by eye on shoes/handbags and cats/dogs examples [A4, A5] (pp. 14-15, Fig. 9, p. 14, Fig. 10, p. 15)
- C12: On day/night images, VGG relu4_3 distances for same-scene cross-domain pairs and same-domain
  different-scene pairs overlap without IN; with IN same-scene pairs are clearly closer, so IN makes
  the feature distance much more domain-invariant [A5] (App. C, p. 22, Fig. 12, p. 23)
- C13: The domain-invariant perceptual loss accelerates training on datasets of 512 × 512 or larger
  [A4] (p. 9)

## Implementation notes

- Total iterations, padding and the AdaIN MLP's size are not stated; image resolution is given only
  for Yosemite (source: assumption: take them from the authors' code, not read here)
- Authors' PyTorch code: https://github.com/nvlabs/MUNIT; licence not stated in the paper
  (source: p. 1, p. 7)
- A 224 × 224 input would give a 56 × 56 × 256 content code, several times more numbers than the
  image, with a receptive field of about 80 px; nothing compresses content to a vector (source:
  assumption, the reader's calculation from App. B.2)
- Compute cost, parameter counts and training time are not reported (source: assumption: measure)
- Paper licence: arXiv non-exclusive distribution licence 1.0 (source: assumption: the arXiv
  abstract page's licence link, read 2026-12-05, not part of the paper)

## Limitations / open questions

- The paper states no limitations section; future work is other domains such as video and text
  (Sec. 6, p. 15)
- The propositions assume optimality; nothing measures how invariant the learned content code is,
  for example with a domain classifier on c (source of the observation: reader, over Sec. 4-5)
- C12 tests IN on pretrained VGG features, not MUNIT's content code (App. C, p. 22)
- Open question: what the 8-D style code holds depends on what differs within a domain; in games,
  state shown through colour or lighting could land in style and be swapped away
- Open question: no downstream task is evaluated on content codes, and one model per domain pair
  does not give a code for an unseen art style

## Related

- uses [[huang2017arbitrary]]: its AdaIN layer takes learned parameters from a style code instead
  of statistics of a pretrained network's features
- related [[gatys2016style]]: compared against in example-guided transfer
- uses [[simonyan2015very]]: VGG features for the domain-invariant perceptual loss
- uses [[he2016deep]]: residual blocks in the content encoder and decoder
- uses [[krizhevsky2012imagenet]]: ImageNet-pretrained AlexNet features for the LPIPS diversity score

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
