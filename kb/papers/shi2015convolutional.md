---
id: shi2015convolutional
title: "Convolutional LSTM Network: A Machine Learning Approach for Precipitation Nowcasting"
authors: [Xingjian Shi, Zhourong Chen, Hao Wang, Dit-Yan Yeung, Wai-kin Wong, Wang-chun Woo]
year: 2015
venue: NIPS 2015 conference paper
url: https://arxiv.org/abs/1506.04214
arxiv: 1506.04214
doi:
pdf_sha256: 6b83643820fa049a9cdf30621385bd5d33c67408d348a93edb6c59ed247986ef
tags: [convlstm, lstm, recurrent-network, video-prediction, spatiotemporal, nowcasting]
area: memory
area2: world-models
status: read
read: 2026-12-05
---

# Convolutional LSTM Network: A Machine Learning Approach for Precipitation Nowcasting

<!-- Copy read: arXiv v2 (12 pages, appendix on pp. 10-12). Licence: arXiv's non-exclusive
distribution licence (abstract page); the note paraphrases and copies no figures. The NIPS 2015
venue is not printed in this copy; it is from the task brief, and the arXiv abstract page states
none. -->

## TL;DR

ConvLSTM replaces the matrix products in an LSTM with convolutions, so the memory is a stack of
feature maps. In an encoder-forecaster it beats a fully connected LSTM on Moving-MNIST video and
beats it and the operational optical-flow method ROVER at forecasting rain radar.

## Problem

Forecast the next K frames of a grid of measurements from the previous J (here radar maps) (Eq. 1,
Sec. 2.1, pp. 2-3). A fully connected LSTM (FC-LSTM) flattens each frame to a vector, so it encodes
no spatial structure and carries many redundant weights (Sec. 3.1, p. 4). Optical-flow methods
estimate the flow and extrapolate in separate steps that are hard to tune (Sec. 1, pp. 1-2).

## Method

- An LSTM carries a memory c and an output h. The input gate says what to write (near 1 writes), the
  forget gate what to keep of the old memory (near 1 keeps, near 0 erases), the output gate what to
  expose (near 1 shows); new content is added to the forget-scaled old memory, which
  traps the gradient in the cell and slows vanishing (Sec. 2.2, p. 3).
- ConvLSTM: inputs X, memory C, hidden H and the gates are all 3D tensors (channels × rows ×
  columns), and * is convolution, ∘ element-wise product (Eq. 3, Sec. 3.1, p. 4):
  - i_t = σ(W_xi * X_t + W_hi * H_{t-1} + W_ci ∘ C_{t-1} + b_i)
  - f_t = σ(W_xf * X_t + W_hf * H_{t-1} + W_cf ∘ C_{t-1} + b_f)
  - C_t = f_t ∘ C_{t-1} + i_t ∘ tanh(W_xc * X_t + W_hc * H_{t-1} + b_c)
  - o_t = σ(W_xo * X_t + W_ho * H_{t-1} + W_co ∘ C_t + b_o); H_t = o_t ∘ tanh(C_t)
  Each position's next state depends on the input and previous states in its neighbourhood; the same
  weights are used everywhere. FC-LSTM is the special case with 1 × 1 spatial size (p. 4).
- The state-to-state kernel sets how far information moves per step: larger kernels should follow
  faster motion, and with 1 × 1 the receptive field does not grow over time (p. 4, p. 6).
- Zero padding keeps the state the size of the input and treats the outside world as unknown (zero);
  states start at zero (Sec. 3.1, p. 4).
- Encoding-forecasting network: stacked ConvLSTM layers read the input frames; a second stack,
  initialised by copying the encoder's last states and memories, unrolls the future; its layers'
  states are concatenated and a 1 × 1 convolution gives the frame (Sec. 3.2, Fig. 3, pp. 4-5).
- A frame is cut into non-overlapping patches whose pixels become channels (Fig. 1, Sec. 2.1, p. 3).
- Training: cross-entropy on the predicted frames, backpropagation through time, RMSProp (learning
  rate 10⁻³, decay 0.9), early stopping; one NVIDIA K20 GPU (pp. 5-6).
- Moving-MNIST: two digits bouncing in 64 × 64, 10 frames in, 10 out; 10,000 / 2,000 / 3,000
  train/validation/test sequences; patch 4 (16 × 16 × 16 input) (Sec. 4.1, pp. 5-6).
- Radar: 97 rainy days over Hong Kong, 2011-2013, one frame per 6 minutes, 100 × 100 after cropping,
  filtering and denoising; 5 frames in, 15 out; 8,148 / 2,037 / 2,037 sequences; patch 2; 2 layers of
  64 channels with 3 × 3 kernels (Sec. 4.2, p. 7).

## Assumptions

- A1: The data is a regular grid sequence whose spatial correlations are local, as cloud motion is
  (Sec. 2.1, Sec. 4.2, p. 3, p. 8)
- A2: Offline training on a fixed set (10,000 Moving-MNIST sequences) (Sec. 4.1, p. 5, p. 6)
- A3: Moving-MNIST: two digits from a set of 500, constant speed in [3, 5), bouncing in 64 × 64
  (Sec. 4.1, p. 5)
- A4: Radar training, validation and test blocks come from the same days, which the authors justify
  as an approximation of online fine-tuning (Sec. 4.2, p. 7)
- A5: Observations are the whole grid each step and the target is the next frames, with no actions
  (reader's inference, Eq. 1, p. 3)
- A6: Models are scored per pixel (cross-entropy on digits; rainfall error and skill at 0.5 mm/h on
  radar) (Sec. 4.1, Sec. 4.2, p. 6, p. 7)

## Claims

- C1: Moving-MNIST test cross-entropy per sequence: FC-LSTM (two 2048 layers, 142,667,776
  parameters) 4832.49; 5 × 5-kernel ConvLSTM with 1 layer of 256 (13,524,496) 3887.94, 2 layers of
  128 (10,042,896) 3733.56, 3 layers of 128-64-64 (7,585,296) 3670.85
  [A1, A2, A3, A6] (Table 1, p. 6)
- C2: Deeper ConvLSTMs give better results with fewer parameters, though the gain from 2 to 3 layers
  is small [A1, A2, A3, A6] (Sec. 4, Table 1, pp. 5-6)
- C3: Ablation of the state-to-state kernel: with 1 × 1 state kernels (9 × 9 input kernels) the 2- and
  3-layer nets fall to 4782.84 (11,550,224 parameters) and 4231.50 (8,830,480), against 3733.56 and
  3670.85 with 5 × 5; a state kernel above 1 is called essential for capturing motion
  [A1, A2, A3, A6] (Table 1, Sec. 4.1, p. 5, p. 6)
- C4: Out of domain (3,000 sequences of three digits from a disjoint set of 500), the 3-layer model's
  cross-entropy is 6379.42; it separates overlapping digits and follows their motion but predicts
  blurred digits (no baseline number given) [A1, A2, A3, A6] (Sec. 4.1, p. 7)
- C5: In the online setting (fresh samples every iteration), the 3-layer ConvLSTM's loss falls faster
  than FC-LSTM's and stays lower [A1, A3, A6] (Fig. 11, p. 12)
- C6: Radar, mean over 15 steps, ConvLSTM / best ROVER variant / FC-LSTM: rainfall MSE 1.420 / 1.684
  (ROVER2) / 1.865; CSI 0.577 / 0.522 / 0.286; FAR 0.195 / 0.301 / 0.335; POD 0.660 / 0.642 / 0.351;
  correlation 0.908 / 0.850 / 0.774 [A1, A4, A5, A6] (Table 2, p. 8)
- C7: ConvLSTM's advantage over ROVER grows with lead time in correlation and false-alarm rate; at
  the first step they are close (read from curves) [A1, A4, A5, A6] (Fig. 7, p. 10)
- C8: FC-LSTM does poorly on radar because the fully connected structure is unlikely to capture local
  spatial consistency (the authors' explanation) [A1, A4, A6] (Sec. 4.2, p. 8)
- C9: ConvLSTM predicts rainfall contours better than ROVER2, especially at the boundary where new
  cloud enters; ROVER2 is sharper but has more false alarms, and ConvLSTM's longer predictions blur
  [A1, A4, A5, A6] (Sec. 4.2, Fig. 6, p. 8)

## Implementation notes

- Peephole weights W_ci, W_cf, W_co are element-wise (Hadamard), not convolutions (source: Eq. 3,
  p. 4). Their shape is the full C tensor, which ties a model to one frame size (source: assumption).
- ROVER optical-flow parameters (source: Table 3, p. 10).
- Radar pixels are min-max normalised intensities, filtered with a radius-10 disk, then resized
  (source: Sec. 4.2, p. 7).
- Streaming use: keep H and C per layer and run one step per frame. From the shapes, the 3-layer
  Moving-MNIST model holds 2 × (128 + 64 + 64) × 16 × 16 = 131,072 values, and the radar model
  2 × 128 × 50 × 50 = 640,000 per network (source: assumption, reader's arithmetic from Sec. 4.1,
  Sec. 4.2).
- Sequence length does not enter the parameter count or per-step work; it does enter BPTT memory in
  training (source: assumption).

## Limitations / open questions

- Predictions blur as uncertainty grows (Sec. 4.2, p. 8).
- Short horizons only: at most 20 frames per sequence, so nothing shows long-range memory
  (Sec. 4.1, Sec. 4.2, pp. 5-7).
- No inference time or memory figures, and no seeds or error bars (Table 1, Table 2, p. 6, p. 8).
- Radar train and test share days (Sec. 4.2, p. 7).
- Inconsistency: each 240-frame day is said to be split into "40 non-overlapping frame blocks", of
  which 4, 1 and 1 are assigned to train, test and validation (p. 7). Reader's reading: 6 blocks of
  40 frames, which reproduces 97 × 4 × 21 = 8,148 sequences.
- Video action recognition with ConvLSTM on top of CNN feature maps is only proposed as future work
  (Sec. 5, p. 8): no result here uses pretrained or deep CNN features.
- For game agents (reader's view): the recurrent spatial state could hold off-screen or occluded
  information per location, but it lives in screen coordinates and moves only by what convolutions
  learn, so camera scrolling is an open question. No actions, control or reward appear.

## Related

- extends [[hochreiter1997long]]: turns the (later, forget-gate and peephole) LSTM's matrix products
  into convolutions.
- related [[pascanu2013difficulty]]: cited for vanishing gradients in plain RNNs (Sec. 2.2, p. 3).
- related [[chung2014empirical]]: the same peephole LSTM equations, compared with GRU on vectors.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
