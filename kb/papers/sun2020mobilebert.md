---
id: sun2020mobilebert
title: "MobileBERT: a Compact Task-Agnostic BERT for Resource-Limited Devices"
authors: [Zhiqing Sun, Hongkun Yu, Xiaodan Song, Renjie Liu, Yiming Yang, Denny Zhou]
year: 2020
venue: ACL 2020 (arXiv v2 read)
url: https://arxiv.org/abs/2004.02984
arxiv: 2004.02984
doi:
pdf_sha256: 5206d731107af25f18c4442fe0ebd791f339cf9ed0d8b76c4f01d5465d43652b
tags: [distillation, model-compression, bert, transformer, attention-transfer, intermediate-features, latency, on-device]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# MobileBERT: a Compact Task-Agnostic BERT for Resource-Limited Devices

<!-- arXiv v2 PDF; licence: arXiv.org perpetual non-exclusive licence 1.0. Notes paraphrase. -->

## TL;DR

A 24-layer, very thin BERT (25.3M params) distilled layer by layer, in pre-training only, from an
inverted-bottleneck BERT-large: GLUE 77.7 (BERT-base 78.3), 62 ms vs 342 ms on a Pixel 4 phone,
after swapping LayerNorm and GELU for cheaper ops (192 ms and GLUE 78.5 without the swap).

## Problem

BERT is too large and slow for phones. Earlier compression distilled a task-specific fine-tuned
teacher, task by task, and mostly cut depth; the authors want one small pre-trained model that is
fine-tuned like BERT (Sec. 1, p. 1, Sec. 2, p. 2). They report that training a narrower or
shallower student with prediction plus distillation loss loses much accuracy (Sec. 1, p. 1,
citing Turc et al.).

## Method

- **Student** (MobileBERT): 24 layers as in BERT-large, 512-wide features between blocks, 128-wide
  inside them (bottleneck linears in and out), 4 heads (Table 1, p. 3, Sec. 3.1, p. 3).
- **Teacher** (IB-BERT-large): BERT-large with inverted bottlenecks so its features are also 512
  wide, 4 heads; 293M params. It is trained first, to convergence (Sec. 3.1, p. 3, Table 1, p. 3).
- **Stacked FFNs:** 4 feed-forward blocks (hidden 512) after each attention, to rebalance
  attention and FFN parameters (Sec. 3.2, p. 3, Table 1, p. 3).
- **Cheaper ops:** LayerNorm becomes an element-wise affine map `γ∘h + β` (NoNorm, Eq. 1); GELU
  becomes ReLU (Sec. 3.3, p. 4).
- **Embedding factorisation:** 128-wide token embeddings, then a kernel-3 1D convolution to 512
  (Sec. 3.4, p. 4).
- **Losses** (Sec. 3.5, p. 4): per layer, feature map transfer (FMT), the mean squared error between
  student and teacher feature maps (Eq. 2), and attention transfer (AT), the KL divergence between
  the per-head self-attention distributions (Eq. 3). Pre-training distillation (PD) is
  `α·L_MLM + (1−α)·L_KD + L_NSP`, with L_KD a distillation loss on the masked-token predictions
  (Eq. 4).
- **Schedules** (Sec. 3.6, pp. 4–5): auxiliary (AKT: all losses summed), joint (JKT: all layer
  losses, then PD), progressive (PKT: one layer per stage, lower layers frozen or on a small
  learning rate, then PD). In JKT and PKT, embedding and classifier are copied from the teacher.
- **Downstream:** plain fine-tuning on each task, with no teacher (Sec. 4.2, p. 6).
- **MobileBERT-tiny** (15.1M): 2 stacked FFNs and attention computed on the 128-wide features
  (Table 1, p. 3, App. E, p. 12).

## Assumptions

- A1: The teacher is an equally deep (24-layer) transformer built to share the student's
  inter-block feature size (512), and trained to BERT-large accuracy (Sec. 3.1, p. 3, Sec. 4.2, p. 6).
- A2: Latency is measured with TensorFlow Lite on a Pixel 4 phone, 4 threads, fixed sequence
  length 128 (Sec. 4.3, p. 7).
- A3: Pre-training and distillation use BooksCorpus and English Wikipedia, with large-scale
  compute (256 TPU v3 chips for the teacher) (Sec. 4.2, p. 6).
- A4: The model is a BERT-style transformer encoder on text (reader's inference).
- A5: Each downstream task is a supervised NLP task with its own fine-tuned copy of the model,
  with batch size, learning rate and epochs searched and picked on the dev set (Sec. 4.2, p. 6).

## Claims

- C1: MobileBERT has 25.3M params and 5.7B FLOPs against BERT-base's 109M and 22.5B, and runs in
  62 ms against 342 ms (4.3× smaller, 5.5× faster) [A2, A4] (Table 4, p. 7, Sec. 4.3, p. 7).
- C2: GLUE test score (WNLI skipped): MobileBERT 77.7, BERT-base 78.3, OpenAI GPT 76.9;
  MobileBERT-tiny (15.1M, 3.1B FLOPs, 40 ms) 75.8; MobileBERT without the operational
  optimisations (192 ms) 78.5. Per task, MobileBERT is below BERT-base on 7 of the 8 columns
  (all but QNLI, 90.6 vs 90.5) [A2, A3, A4, A5] (Table 4, p. 7).
- C3: SQuAD dev F1, v1.1 / v2.0: MobileBERT 90.0 / 79.2, tiny 88.6 / 77.1, without optimisations
  90.3 / 80.2, BERT-base 88.5 / 77.1 [A3, A4, A5] (Table 5, p. 7).
- C4: MobileBERT is task-agnostic: it reaches these results by fine-tuning like BERT, with no
  task-specific teacher or data augmentation downstream [A3, A4, A5] (Sec. 2, p. 2, Sec. 4.2, p. 6).
- C5: 8-bit post-training quantisation in TensorFlow Lite shrinks the model a further 4× with
  almost no loss: dev scores move by at most 0.5 points (MobileBERT: MNLI 83.9 → 83.9, QNLI
  91.0 → 90.8, MRPC 87.5 → 87.0, SST-2 92.1 → 91.9, SQuAD 90.0 → 90.0). No latency is reported for
  the quantised model [A4, A5] (Sec. 4.5, p. 8, Table 6, p. 7).
- C6: At an equal 5.7B FLOPs, latency is 192 ms with LayerNorm and GELU, 167 ms with LayerNorm and
  ReLU, 92 ms with NoNorm and GELU, and 62 ms with NoNorm and ReLU, so FLOPs don't predict this
  latency [A2, A4] (Sec. 4.6.1, p. 8, Table 7, p. 8).
- C7: Progressive transfer is best of the three schedules. Dev MNLI-m / QNLI / MRPC / SST-2 /
  SQuAD v1.1: AKT 83.0 / 90.3 / 86.8 / 91.9 / 88.2; JKT 83.5 / 90.5 / 87.5 / 92.0 / 89.7; PKT 83.9 /
  91.0 / 87.5 / 92.1 / 90.0 (PKT ties JKT on MRPC) [A1, A3, A4, A5] (Sec. 4.6.2, p. 8, Table 8, p. 8).
- C8: Without the operational optimisations, feature map transfer gives the largest gain; PD and
  AT also help (not in every column: on SST-2 PD's gain is the larger, and AT adds nothing on
  MRPC). Dev MNLI-m / QNLI / MRPC / SST-2: bare MobileBERT (standard BERT pre-training)
  80.8 / 88.2 / 84.3 / 90.1; +PD 81.1 / 88.9 / 85.5 / 91.7; +PD+FMT 83.8 / 91.1 / 87.0 / 92.2;
  +PD+FMT+AT 84.4 / 91.5 / 87.0 / 92.5 [A1, A3, A4, A5] (Sec. 4.6.3, p. 8, Table 9, p. 8).
- C9: The distilled student stays below its teacher. Same columns: IB-BERT-large (293M) 87.0 /
  93.2 / 87.3 / 94.1 against the fully transferred student's 84.4 / 91.5 / 87.0 / 92.5; BERT-large
  86.6 / 92.1 / 87.8 / 93.7; BERT-base 84.4 / 91.1 / 86.7 / 92.9 [A1, A3, A4, A5] (Table 9, p. 8).
- C10: Narrowing the teacher's inter-block size costs little down to 512, but narrowing its
  intra-block size costs a lot (SQuAD v1.1 dev F1, 24 layers, 125k steps: intra 1024 / 512 / 256 /
  128 at 4 heads gives 88.3 / 85.8 / 84.8 / 82.0) [A3, A4] (Sec. 4.1, pp. 5–6, Table 2, p. 5).
- C11: Among roughly 25M-param students, SQuAD F1 peaks when attention-to-FFN parameters are
  about 0.4–0.6: intra size / heads / FFN count 192/6/1 gives 82.6, 160/5/2 83.4, 128/4/4 83.4,
  96/3/8 81.6 [A3, A4] (Sec. 4.1, p. 6, Table 3, p. 6).
- C12: Attention transfer adds little on top of feature transfer: the +PD+FMT student's attention
  maps in layers 1 and 12 look like a head-reordered copy of the +PD+FMT+AT student's (and the
  teacher's), so aligning features already aligns attention. This is a visual comparison
  [A1, A4] (App. C, p. 11, Fig. 3, p. 12).

## Implementation notes

- α = 0.5 in the pre-training distillation loss (source: App. D, p. 12).
- MobileBERT runs the teacher's schedule in PD (500k steps, batch 4096, LAMB), plus 240k PKT steps
  over the 24 layers; ablations halve the PD schedule, and AKT and JKT also get 240k extra steps
  (source: Sec. 4.2, p. 6).
- Fine-tuning search: batch 16/32/48, learning rate 1e-5 to 10e-5, 2–10 epochs; the student
  usually wants a larger rate and more epochs than BERT (source: Sec. 4.2, p. 6).
- 15% of tokens are masked, plus next-sentence prediction (source: App. D, p. 12).
- The FMT loss is split in practice into a normalised-feature term and a feature-statistics term
  for stability; neither formula is given (source: Sec. 3.5, p. 4).
- The weights between FMT and AT in the per-layer loss, and the temperature of L_KD, aren't given
  (source: Sec. 3.5, p. 4).
- Code and checkpoints: https://github.com/google-research/google-research/tree/master/mobilebert,
  not read (source: footnote 1, p. 2).

## Limitations / open questions

- The student still "degrades greatly" against its teacher, which the authors read as room to
  improve (Sec. 4.6.3, p. 8).
- The operational optimisations buy latency at some accuracy: GLUE 78.5 → 77.7 (Table 4, p. 7).
- The comparison with BERT-PKD, DistilBERT-4L and TinyBERT rows marked in Table 4 may be unfair,
  since those use a teacher during fine-tuning (Table 4, p. 7).
- Inconsistency: the introduction gives SQuAD F1 90.3/80.2 as MobileBERT's and 1.5/2.1 above
  BERT-base (Sec. 1, p. 2); the abstract's and Table 5's 90.0/79.2 match those margins, and
  90.3/80.2 is the row without optimisations (Table 5, p. 7).
- Inconsistency: the text compares rows (a) and (f) of Table 2 to say 4 heads instead of 16 don't
  hurt, but (a) and (f) also differ in inter-block size (1024 vs 512); the like-for-like pair is
  (c) 88.1 and (f) 88.3 (Sec. 4.1, p. 6, Table 2, p. 5).
- Open question (reader's): 62 ms per 128-token forward pass is about 16 per second, above the
  16.7 ms of one 60 Hz frame. The paper says nothing about frame-rate use, energy, memory or
  which processor TensorFlow Lite ran on.
- Open question (reader's): "task-agnostic" means one pre-trained checkpoint, fine-tuned separately
  per task. No single set of weights is tested on several tasks at once.

## Related

- related [[turc2019well]]: cited for pre-training compact
  students and for cutting width rather than depth, which Turc found more effective (Sec. 2, p. 2).
- related [[jiao2020tinybert]]: concurrent layer-wise BERT distillation, compared as a baseline that
  also uses a teacher in fine-tuning (Sec. 2, p. 2, Table 4, p. 7).
- related [[sanh2019distilbert]]: depth-halving pre-training distillation, compared as a baseline
  (Sec. 2, p. 2, Table 4, p. 7).
- related [[romero2015fitnets]]: intermediate-feature transfer, cited as related work (App. A, p. 11).
- related [[zagoruyko2017paying]]: attention transfer for conv nets, cited as related work
  (App. A, p. 11).
- related [[hinton2014distilling]]: knowledge distillation, cited as related work (App. A, p. 11).

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
