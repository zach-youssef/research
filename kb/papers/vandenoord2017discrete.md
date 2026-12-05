---
id: vandenoord2017discrete
title: Neural Discrete Representation Learning
authors: [Aaron van den Oord, Oriol Vinyals, Koray Kavukcuoglu]
year: 2017
venue: NeurIPS 2017
url: https://arxiv.org/abs/1711.00937
arxiv: 1711.00937
doi:
pdf_sha256: d62036803c190a82718b718f59a87adb2be8b586e4887a394ad0cef15c56301e
tags: [vq-vae, vector-quantization, discrete-latents, autoencoder, convolutional-network, pixelcnn, speaker-conversion, deepmind-lab]
area: representation-learning
area2: audio-representation
status: read
read: 2026-12-05
---

# Neural Discrete Representation Learning

<!-- Read from arXiv v2 (2018-05-30, printed NIPS 2017), all 11 PDF pages: pp. 1-8 main text, pp. 9-10 references, p. 11 App. A.1. The online samples were not played. arXiv licence: non-exclusive distribution 1.0 (PDF kept local, note paraphrases). -->

## TL;DR

VQ-VAE: a conv encoder whose outputs snap to the nearest of K codebook vectors, a decoder, and a
learned autoregressive prior over the codes. It avoids posterior collapse, nears a continuous VAE's
CIFAR-10 likelihood (4.67 vs 4.51 bits/dim), and models images, video and speech in code space.

## Problem

Unsupervised representations should keep important features while optimising likelihood; powerful
decoders make VAEs ignore their latents ("posterior collapse"), and discrete-latent VAEs trained with
NVIL, VIMCO or Gumbel/Concrete had not matched continuous ones (Sec. 1, Sec. 2, pp. 1-2).

## Method

- **Quantisation** (Sec. 3.1, Eq. 1-2, p. 3): codebook e of K vectors of size D. Each encoder output
  z_e(x) is replaced by its nearest (L2) codebook vector z_q(x); the latent is that index, giving a
  1D (speech), 2D (image) or 3D (video) field of discrete codes. The posterior is deterministic
  one-hot; with a uniform prior the KL term is the constant log K.
- **Gradients** (Sec. 3.2, p. 3): straight-through: the decoder-input gradient is copied to the encoder.
- **Loss** (Sec. 3.2, Eq. 3, p. 4): reconstruction term, plus a codebook term ||sg[z_e(x)] - e||²
  moving codes to encoder outputs, plus a commitment term β||z_e(x) - sg[e]||²; β = 0.25. Averaged over
  the N latents. EMA codebook updates (γ = 0.99) are an alternative, not used here (App. A.1, p. 11).
- **Prior** (Sec. 3.3, p. 5): uniform while training the autoencoder; afterwards an autoregressive
  model is fitted over the codes (PixelCNN for images, WaveNet for audio) and sampled ancestrally.
- **Image architecture** (Sec. 4.1, p. 5; stated for the CIFAR-10 comparison): encoder: two 4×4
  stride-2 convolutions, then two residual blocks (ReLU, 3×3 conv, ReLU, 1×1 conv), 256 units;
  decoder: two such blocks, then two 4×4 stride-2 transposed convolutions. Adam, lr 2e-4, batch 128,
  250,000 steps. No normalisation layer and no encoder-to-decoder skips are described.
- **Bottleneck sizes** (Sec. 3.2, p. 4, Sec. 4.2, pp. 5-6): CIFAR-10 8×8×10 latents; ImageNet 128×128×3
  → 32×32×1 codes with K = 512 (9 bits each); DeepMind Lab 84×84×3 → 21×21×1.
- **Image loss:** MSE over pixels; no perceptual or adversarial term (Sec. 4.2, p. 6).
- **Audio** (Sec. 4.3, p. 7): dilated-convolution decoder like WaveNet; encoder of 6 stride-2,
  window-4 convolutions (64× downsampling), one feature map, K = 512; decoder also conditioned on a
  one-hot speaker id.

## Assumptions

- A1: The prior over codes is uniform and constant while the autoencoder trains; the generative prior is fitted afterwards, not jointly (Sec. 3.3, p. 5).
- A2: Gradients pass the quantiser by straight-through copy, with encoder output and decoder input in the same D-dimensional space (Sec. 3.2, pp. 3-4).
- A3: The decoder is deterministic enough in z that mass sits on z = z_q(x), so log p(x) ≈ log p(x|z_q) p(z_q) (Sec. 3.2, pp. 4-5).
- A4: Training data and test data come from the same distribution: CIFAR-10, ImageNet, DeepMind Lab frames, VCTK or a 460-speaker LibriSpeech set (reader's inference, Sec. 4, pp. 5-8).
- A5: The CIFAR-10 models share the small conv architecture above and are compared after 250,000 steps; likelihoods are lower bounds (Sec. 4.1, p. 5).
- A6: In the speech experiments the decoder receives the speaker identity as a separate one-hot input (Sec. 4.3, p. 7).
- A7: β depends on the scale of the reconstruction loss (Sec. 3.2, p. 4).

## Claims

- C1: CIFAR-10 lower bounds after 250,000 steps: continuous VAE 4.51 bits/dim, VQ-VAE 4.67, VIMCO (50 samples) 5.14; the paper quotes 4.54 for a deep convolutional VAE from other work [A1, A4, A5] (Sec. 4.1, p. 5).
- C2: VQ-VAE does not suffer posterior collapse and has no gradient-variance problem: even with a powerful PixelCNN decoder as a second stage over DM-Lab codes, the latents are used [A1, A2, A4] (Sec. 1, p. 2, Sec. 4.2, p. 6).
- C3: Results do not vary for β from 0.1 to 2.0 (no numbers shown) [A7] (Sec. 3.2, p. 4).
- C4: ImageNet 128×128 reconstructions from 32×32 codes (K = 512), about a 42.6× reduction in bits, look "only slightly blurrier" than the originals (qualitative) [A4] (Sec. 4.2, pp. 5-6, Fig. 2).
- C5: DM-Lab 84×84 reconstructions from 21×21 codes "looked nearly identical" to the originals (qualitative) [A4] (Sec. 4.2, p. 6).
- C6: A second-stage VQ-VAE with 3 latents (27 bits) per DM-Lab image keeps textures, room layout and nearby walls but not exact pixel values; textures are regenerated by the PixelCNN [A4] (Fig. 5, p. 7, Sec. 4.2, p. 6).
- C7: A PixelCNN over the codes plus the decoder yields coherent 128×128 samples (qualitative; no sample metric) [A1, A4] (Sec. 4.2, p. 6, Fig. 3, Fig. 4).
- C8: Through a 64× smaller code, speech reconstructions keep the text content while waveform and prosody change: the code is invariant to low-level features [A4, A6] (Sec. 4.3, p. 7).
- C9: Decoding one speaker's latents with another speaker id gives the same content in the second voice, so the code factors out speaker identity (judged by listening) [A4, A6] (Sec. 4.3, p. 8, Fig. 6, p. 7).
- C10: With 128 codes at 25 Hz (640× downsampling), mapping each code to its most likely phoneme classifies 41 phonemes at 49.3% vs 7.2% for a random latent (most-frequent phoneme) [A4, A6] (Sec. 4.3, p. 8).
- C11: With 128× downsampling and a prior on 2.56 s chunks (320 latent steps), unconditional speech samples contain clear words and part-sentences, unlike babbling raw-waveform WaveNet samples (qualitative) [A1, A4] (Sec. 4.3, p. 7).
- C12: Action-conditioned DM-Lab sequences (6 frames given, 10 generated) can be rolled out purely in latent space and decoded afterwards, keeping local geometry without visible degradation (qualitative, two action sequences shown) [A1, A4] (Sec. 4.4, p. 8, Fig. 7).
- C13: Because it models features spanning many dimensions, the code spends capacity on those (objects, phonemes) rather than on local noise and imperceptible detail [A4] (Sec. 1, p. 2, Sec. 4.3, p. 7).

## Implementation notes

- K and D for CIFAR-10, the codebook initialisation, D in any experiment and the PixelCNN's size are not given ("similar to" the PixelCNN paper) (source: Sec. 4.1, Sec. 4.2, pp. 5-6).
- The architecture used for 128×128 ImageNet and 84×84 DM-Lab is not restated; the 4× downsampling matches the CIFAR-10 one (source: assumption).
- Eq. 3 prints the reconstruction term as +log p(x|z_q); minimise its negative (source: assumption).
- Each latent of the stated encoder sees 26×26 input pixels (source: assumption: reader's calculation from Sec. 4.1, not in the paper).
- A 320×224 frame at 4× downsampling gives 80×56 = 4,480 codes (40 kbit at K = 512), and that encoder costs about 11 G multiply-adds with padded convolutions and 256 units (source: assumption: reader's calculation, not in the paper).

## Limitations / open questions

- Reconstructions are blurrier under pixel MSE; a perceptual or GAN loss is left to future work (Sec. 4.2, p. 6).
- Joint training of prior and autoencoder is left to future work (Sec. 3.3, p. 5).
- No ablation of K, D, latent field size, β values or EMA vs codebook loss is tabulated, though Sec. 4.1 says latent capacity was varied (p. 5); codebook usage is not reported.
- Only CIFAR-10 likelihood and the phoneme accuracy are quantitative; image, video and speech quality are judged by eye or ear.
- Sec. 3.2 says the log p(x) approximation is evaluated in Sec. 4 (p. 5), but no such evaluation appears; Sec. 4.3 cites Fig. 7 for the speech reconstruction, which is the video figure (pp. 7-8).
- No experiment changes the visual domain or style between training and test.
- Open question: speaker invariance comes with the speaker given to the decoder (A6); whether an art-style id given to an image decoder would likewise push style out of the codes is not tested here.

## Related

- related [[yu2024tokenizer]]: replaces the nearest-neighbour codebook with lookup-free quantisation for video and image tokens.
- related [[bruce2024genie]]: VQ-VAE tokens and latent actions for a game world model.
- related [[alonso2024diffusion]]: argues that world models on discrete autoencoder latents lose visual detail that matters to agents.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
