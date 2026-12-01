---
id: zadaianchuk2023videosaur
title: Object-Centric Learning for Real-World Videos by Predicting Temporal Feature Similarities
authors: [Andrii Zadaianchuk, Maximilian Seitzer, Georg Martius]
year: 2023
venue: NeurIPS 2023
url: https://arxiv.org/abs/2306.04829
arxiv: 2306.04829
doi:
pdf_sha256: 1431859589ed0ac4ff1ce1770579003a75a60310fe31420b2e028eb9deded96e
tags: [object-centric, slot-attention, video, self-supervised, dino, temporal-similarity, optical-flow, slotmixer, tracking]
area: object-centric
area2:
status: read
read: 2026-11-28
---

# Object-Centric Learning for Real-World Videos by Predicting Temporal Feature Similarities

## TL;DR

VideoSAUR runs recurrent Slot Attention on frozen DINO patch features with a loss that predicts where
each patch's semantically similar patches are k frames later. MOVi-C/E FG-ARI 64.8/73.9; YouTube-VIS
39.5, above a block-pattern split where SAVi and STEVE are not; robust to camera motion.

## Problem

Video object-centric models (SAVi, STEVE) worked only on synthetic or restricted-domain video;
on YouTube-VIS they match or fall below a fixed block-pattern split (Sec. 4.2, Table 1, p. 7).
Image feature reconstruction (DINOSAUR, [[seitzer2023bridging]]) works on real images, but
reconstruction ignores the temporal "common fate" cue (Sec. 3.2, p. 4). Flow targets (SAVi) need a
flow signal and degrade under camera motion (Sec. 3.2, p. 5).

## Method

- Pipeline: frozen ViT features h_t (L patches x D) -> recurrent Slot Attention, with slots of
  frame t-1 passed through a predictor as initialisation of frame t -> SlotMixer decoder
  (Eq. 1-2, Fig. 2, Sec. 3.1, pp. 3-4). The first frame uses slots sampled from a learned Gaussian,
  so the slot count can change at test time (App. B.6, p. 20, footnote 5).
- Temporal similarity target: affinity A = normalised h_t times normalised h_{t+k} transposed
  (L x L, Eq. 3); P = row-wise softmax over A with temperature tau, entries with negative affinity
  masked to 0 (Eq. 4); loss = cross-entropy between P and the decoder output y_sim per patch
  (Eq. 5, Sec. 3.2, pp. 4-5). The features used for A are the last ViT layer's attention keys, not
  the outputs; the outputs feed Slot Attention (App. C.2, pp. 22-23).
- Final loss on real-world data: temporal similarity plus alpha=0.1 times feature reconstruction
  (Eq. 6, p. 5); synthetic MOVi runs use the similarity loss alone (Table C.2, p. 25).
- SlotMixer decoder (from OSRT): a cross-attention transformer assigns slots to positions, a
  single-head attention mixes the slots, an MLP renders the output; decoding cost is nearly
  constant in the slot count (Sec. 3.3, App. C.1, p. 6, p. 21, Fig. C.1, p. 23).
- Training: clips of T=4 frames, 100k steps, batch 128, Adam lr 4e-4, ViT-B (patch 8 for MOVi,
  16 for YT-VIS), slots 11/15/7 (MOVi-C/MOVi-E/YT-VIS), 3 slot-attention iterations on the first
  frame and 2 on later ones, tau 0.075 (MOVi) / 0.25 (YT-VIS), k=1 (Table C.2, p. 25, App. C.3,
  pp. 23-24). YT-VIS frames are sampled at 6 fps, every 5th frame (App. D, p. 26).
- Metrics: video FG-ARI (splits) and video mBO (mask fit incl. background), over whole clips
  (24 frames MOVi, 6 frames YT-VIS) (Sec. 4.1, p. 7).

## Assumptions

- A1: The ViT encoder is pre-trained (self-supervised, DINO by default) and stays frozen during slot training (Sec. 3.3, p. 6).
- A2: The slot count K is fixed per dataset and chosen a priori (Sec. 5, p. 10, Table C.2, p. 25).
- A3: Consecutive training frames are close enough in time that most patches' counterparts remain in the next frame (k=1; frames at 6 fps on YT-VIS, MOVi native) (Sec. 4.3, p. 9, App. D, p. 26).
- A4: Objects are resolved at ViT patch level: 224x224 input, 16x16 or 8x8 patches, 196 or 784 tokens (Table C.2, p. 25, Sec. 5, p. 10).
- A5: Clips are short (4 training frames; mainly 6 evaluation frames on YT-VIS) (Table C.2, p. 25, Sec. 4.1, p. 7).
- A6: The target features are semantically rich, from a ViT pre-trained on ImageNet-scale object-centric data, or on the target data itself with MAE (reader's inference, Table 6, p. 10).

## Claims

- C1: On MOVi-C/MOVi-E/YT-VIS (video FG-ARI, mBO; 5 seeds) VideoSAUR gets 64.8/38.9, 73.9/35.6, 39.5/29.1, versus STEVE 36.1/26.5, 50.6/26.6, 20.0/20.9 and SAVi 22.2/13.6, 42.8/16.0, 11.1/12.7 [A1, A2, A4, A5] (Table 1, p. 7).
- C2: On YT-VIS 2021, SAVi and STEVE FG-ARI (11.1, 20.0) are at or below a fixed block-pattern split (24), while VideoSAUR (39.5) is above it [A1, A2, A4, A5] (Table 1, p. 7).
- C3: On MOVi-C, the temporal similarity loss alone (60.8 FG-ARI, 30.5 mBO) beats feature reconstruction alone (40.2, 23.5) and next-frame feature prediction plus reconstruction (47.2, 24.7); adding reconstruction to it changes little (60.7, 30.3) [A1, A2, A3, A4, A5] (Table 2, p. 9).
- C4: On YT-VIS the best FG-ARI/mBO is similarity plus reconstruction (39.5/29.1); reconstruction alone gets 35.4/26.7, similarity alone 26.2/29.1 (FG-ARI much worse, mBO tied) [A1, A2, A3, A4, A5] (Table 3, p. 9).
- C5: Trained with the similarity loss only, VideoSAUR copes with camera motion: FG-ARI is 55.7 on MOVi-D (static camera) and 62.5 on MOVi-E (moving camera), while SAVi trained with optical-flow prediction goes from 19.4 to 2.7 (SAVi numbers are from Greff et al., not rerun here, so the protocols may differ) [A1, A2, A3, A4, A5] (Table 4, p. 9, Sec. 4.3, p. 9, footnote 3, p. 9).
- C6: Predicting ground-truth optical flow (backward 48.1/28.9, forward 48.9/30.1 on MOVi-C/MOVi-E) is far worse than temporal feature similarity (60.7/73.9), including on MOVi-C which has no camera motion; the gap is larger with camera motion. Motion alone is not enough [A1, A2, A4, A5] (Table B.2, p. 19, Sec. B.2, p. 18).
- C7: With DINO S/16 features, the time shift k=1 generally works best on MOVi-C and YT-VIS; k=0 (pure self-similarity) drops performance, which the authors read as self-similarity alone not being enough to discover objects [A1, A2, A3, A4] (Sec. 4.3, p. 9, Fig. 6b, p. 10).
- C8: Softmax temperature has a sweet spot (best 0.075 on MOVi-C); both lower and higher values raise seed variance [A1, A2, A4] (Fig. 6a, p. 10).
- C9: As the similarity target, DINO "key" and "query" features give clearly higher mBO than values or outputs; FG-ARI is similar for all but "query", which is lower; "key" was chosen for all other experiments. DINO and MSN give slightly better masks than MAE and MoCo-v3, and DINO fine-tuned with TimeTuning improves mask quality further [A1, A2, A4, A6] (Sec. 4.3, p. 9, Fig. 6c, Fig. 6d, p. 10).
- C10: A MAE ViT-B/16 pre-trained only on MOVi-E (200 epochs) gives similar results to ImageNet-MAE features (MOVi-E FG-ARI 70.6 vs 72.8, mBO 23.3 vs 27.1; MOVi-C 59.8 vs 58.0) [A1, A2, A4, A6] (Table 6, p. 10).
- C11: SlotMixer matches an MLP broadcast decoder on YT-VIS and MOVi (MOVi-C 60.8/30.5 vs 64.2/27.2; YT-VIS 39.5/29.1 vs 39.0/29.1) with 24 GB instead of 70 GB at 24 slots; the MLP decoder needs 2-3x the memory [A1, A2, A4] (Table 5, p. 9, Sec. 4.3, p. 9).
- C12: With feature reconstruction only, the Mixer decoder is unstable: on YT-VIS with DINO S/16 FG-ARI is 14.9 +/- 12.0, with some runs showing Voronoi-like masks; adding the similarity loss gives 37.0 +/- 3.5. With ViT-B features (MOVi-C ViT-B/8, YT-VIS B/16) reconstruction alone was stable [A1, A2, A4] (Table B.4, p. 19, Sec. B.4, pp. 19-20).
- C13: Zero-shot transfer from YT-VIS 2021: 41.3 mBO on YT-VIS 2019 and 34.0 on DAVIS, with the best test-time slot count smaller than in training (Fig. 5 peaks around 4-5 slots), above STEVE and random patterns [A1, A2] (Fig. 5, p. 8, Sec. 4.2, p. 8).
- C14: Evaluated with 7 training slots, using more slots at test time (up to 12) degrades gently (FG-ARI plateaus from about 6-7 slots) while fewer slots steadily hurts [A1, A2] (Fig. B.2, p. 21, Sec. B.6, p. 20).
- C15: On longer YT-VIS videos FG-ARI falls (39.5 at 6 frames, 35.8 at 12, 28.9 on full videos, 15.1 for block pattern, 15.0 for STEVE), mBO 29.1/29.4/26.3; the authors say the model has no memory module for occlusions and re-identification, and slots get reassigned to other objects or the background after occlusions (Sec. 5); in the Fig. B.5 failure example small objects are missed [A1, A2, A4, A5] (Table B.1, p. 18, Sec. B.1, p. 17, Fig. B.5, p. 23, Sec. 5, p. 10).
- C16: DINOv2 B/14 features (518x518 input, single seed) improve VideoSAUR on YT-VIS 2021: 6 frames 39.7/35.6 vs 39.5/29.1, full videos 31.2/29.7 vs 28.9/26.3 [A1, A2, A4, A5] (Table B.1, p. 18, Sec. B.1, p. 17).
- C17: Smaller patches (8 vs 16) give sharper masks (mBO), both larger ViT and smaller patches raise FG-ARI (MOVi-C) [A1, A4] (Fig. B.3, p. 22, Sec. B.7, p. 20).
- C18: Against concurrent work, with DINOv2 B/14: DAVIS-2017-Unsupervised J 36.8 vs SMTC 36.4 but F 21.1 vs 44.6; YT-VIS 2019 mIoU 40.3 vs SOLV 39.9 without and 45.3 with slot merging [A1] (Table A.2, Table A.3, p. 17, Sec. A.2, pp. 16-17).
- C19: One 100k-step run with DINO B/16 and batch 128 takes about 18 h on one A100; the whole project, including dead ends, used roughly 800-1000 GPU days [A1] (App. C.7, p. 25).
- C20: The image-based metrics also lead: MOVi-C/E image FG-ARI 75.5/78.4 vs DINOSAUR 68.6/65.1, and YT-VIS image FG-ARI about 4 points over DINOSAUR [A1, A4] (Table A.1, Fig. A.1, p. 16).
- C21: Image-based metrics on COCO (a different, image-only setting with its own run: DINOSAUR with ViT S/16, 3 seeds): the self-similarity loss alone gives 28.5 FG-ARI / 25.6 mBO, versus 34.8 / 23.9 for feature reconstruction alone and 38.0 / 25.9 for both combined; the authors conclude the combined loss helps because the different target transformations add different biases [A1, A4] (Table B.5, p. 19, Sec. B.5, p. 20).

## Implementation notes

- Slot-attention uses a GRU but no residual MLP; a 1-layer transformer predictor maps slots to next-frame initialisation (source: App. C.3, p. 23).
- Training uses random centre crop and horizontal flip on YT-VIS only; MOVi uses full frames (source: Table C.2, p. 25).
- Gradient-norm clipping 0.05, LR warmup 2500 steps, exponential decay over 100k steps (source: Table C.2, p. 25).
- Next-frame feature prediction baseline uses two decoder heads (current and next frame); one head is clearly worse (Table C.1: YT-VIS 33.4/24.6 vs 37.9/27.3) (source: App. C.4, p. 24).
- SlotMixer pseudocode, PyTorch-like (source: Fig. C.1, p. 23). Authors' code: https://github.com/martius-lab/videosaur (source: App. C, p. 20).

## Limitations / open questions

- Long videos with occlusions: slots get reassigned to other objects or the background (Sec. 5, p. 10).
- The slot count is static and must be chosen a priori; mask resolution is limited by the ViT patch grid (Sec. 5, p. 10).
- The datasets are still far from open-world (Sec. 5, p. 10).
- SOLV's slot merging beats VideoSAUR by 5 mIoU on YT-VIS 2019 (Table A.3, p. 17).
- Open question: does the similarity target still work when objects are a few pixels (a 2-6 px bullet is below one 8x8 or 16x16 patch)? Small objects were missed in the failure case (Fig. B.5, p. 23).
- Open question: tau and k were tuned per dataset by grid search (App. C.6, p. 24); the fast scroll of a shmup suggests k=1 is a different scale than 6 fps video, but the paper doesn't test this.
- Open question: no tracking metric beyond FG-ARI/mBO over a clip; slot identity across a hard occlusion isn't measured.

## Related

- extends [[seitzer2023bridging]]: DINOSAUR's frozen-DINO feature reconstruction, here for video with a temporal-similarity target and SlotMixer.
- uses [[locatello2020slot]]: the grouping module, unchanged, with random-Gaussian initial slots.
- related [[kipf2022conditional]]: SAVi, whose recurrent slot propagation is reused; flow targets are replaced by feature similarity.

## Experiments

<!-- kb:begin experiments -->
- [2026-11-30-object-encoder-x4c](../../experiments/2026-11-30-object-encoder-x4c/plan.md) (approved): tests C12
<!-- kb:end experiments -->
