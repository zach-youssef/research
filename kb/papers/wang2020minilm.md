---
id: wang2020minilm
title: "MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers"
authors: [Wenhui Wang, Furu Wei, Li Dong, Hangbo Bao, Nan Yang, Ming Zhou]
year: 2020
venue: NeurIPS 2020 (arXiv v2 read)
url: https://arxiv.org/abs/2002.10957
arxiv: 2002.10957
doi:
pdf_sha256: f2c36bbb2be0ff92d7700a9f46b8998c35eeaf316326a6971acab7e4265c80b5
tags: [distillation, model-compression, bert, transformer, attention-transfer, language-model]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers

<!-- arXiv v2 PDF; licence: arXiv.org perpetual non-exclusive licence 1.0. Notes paraphrase. The
NeurIPS 2020 camera-ready was not compared with this version. -->

## TL;DR

Distils only the last layer's self-attention (query-key attention and value-value relations) from a
pre-trained transformer into a smaller one of any depth or width. A 6x768 student from BERT-base:
SQuAD 2.0 F1 76.4 vs 76.8, 2.0x faster on a P100; beats DistilBERT and TinyBERT on most tasks.

## Problem

Large pre-trained language models are too big and slow to fine-tune and serve. Earlier
task-agnostic distillation matched soft labels or layer-to-layer hidden states and attention,
which constrains the student's layer count or width, or needs a layer mapping and projection
matrices (Sec. 1, pp. 1–2, Table 1, p. 4).

## Method

- **Attention transfer:** KL divergence between teacher and student attention distributions of the
  *last* layer of each, averaged over heads and positions (Eq. 6, Sec. 3.1, pp. 3–4).
- **Value-relation transfer:** the same KL on `softmax(V Vᵀ / √d_k)`, per head, from the last
  layer's values. The relation matrix is sequence length by sequence length, so student and teacher
  widths can differ with no projection matrix (Eq. 7–9, Sec. 3.2, p. 4).
- **Loss:** the sum of the two (Eq. 10, p. 4). No soft labels and no hidden-state matching.
- **Teacher assistant (TA):** for small students (at most half the teacher's layers and width),
  first distil into a model with the teacher's depth and the student's width, then distil from that
  (Sec. 3.3, p. 4).
- **Teacher:** uncased BERT-base, 12 layers, width 768, 12 heads, about 109M params; students keep
  12 heads. Pre-training data: English Wikipedia and BookCorpus (Sec. 4.1, p. 5).
- **Downstream:** the student is fine-tuned per task (Sec. 4.2, pp. 5–6, App. B, p. 14).

## Assumptions

- A1: Teacher and student are self-attention transformers fed the same token sequence, so their
  per-head attention and value-relation matrices have the same shape (Sec. 3.2, p. 4).
- A2: The student has as many attention heads as the teacher (12 in the BERT runs) (Sec. 4.1, p. 5).
- A3: Distillation runs over a large unlabelled corpus with a pre-trained language-model teacher
  (Sec. 4.1, p. 5).
- A4: Each downstream NLP task gets its own fine-tuned copy of the student, with labelled data and
  per-task hyperparameter choices (reader's inference, App. B, p. 14).
- A5: Speed is inference time on a single P100 GPU, on the QNLI training set (Sec. 4.1, p. 5).
- A6: The teacher is an in-house BERT-base-sized model pre-trained on 160GB of text
  (Sec. 5.1, p. 7).

## Claims

- C1: Last-layer self-attention distillation puts no constraint on the student's layer count or
  hidden size and needs no extra projection parameters [A1, A2] (Sec. 3.1, pp. 3–4, Sec. 3.2, p. 4).
- C2: 6x768 students (66M) from BERT-base (109M), dev, mean of 4 fine-tuning runs, average over
  SQuAD 2.0 F1 and 7 GLUE accuracies: BERT-base 81.5, MiniLM 80.4, TinyBERT 79.1, DistilBERT 75.2.
  MiniLM vs BERT-base: SQuAD 76.4/76.8, MNLI-m 84.0/84.5, SST-2 92.0/93.2, QNLI 91.0/91.7, CoLA
  49.2/58.9, RTE 71.5/68.6, MRPC 88.4/87.3, QQP 91.0/91.3 [A1, A2, A3, A4] (Table 2, p. 5).
- C3: That student keeps more than 99% of BERT-base's score on SQuAD 2.0 and several GLUE tasks,
  not all (CoLA 49.2 vs 58.9), and beats both baselines on 6 of the 8 (ties TinyBERT on MRPC, 88.4;
  TinyBERT is higher on RTE, 72.2 vs 71.5) [A1, A2, A3, A4] (Sec. 4.3, p. 6, Table 2, p. 5).
- C4: Inference time relative to the 12x768 model (93.1 s): 6x768 2.0x faster (46.9 s), 12x384
  2.7x (34.8 s), 6x384 5.3x (17.7 s), 4x384 7.8x (12.0 s), 3x384 10.1x (9.2 s); transformer plus
  embedding params 85.1+23.4M, 42.5+23.4M, 21.3+11.7M, 10.6+11.7M, 7.1+11.7M, 5.3+11.7M
  [A5] (Table 4, p. 6).
- C5: Small students, SQuAD 2.0 / MNLI-m / SST-2. 6x384 (22M): soft-label MLM-KD 67.9/79.6/89.8,
  TinyBERT 71.6/81.4/90.2, MiniLM 72.4/82.2/91.0. 4x384 (19M): 65.3/77.7/88.8, 66.7/79.2/88.5,
  69.4/80.3/90.2. 3x384 (17M): 59.9/75.2/88.0, 63.6/77.4/88.4, 66.2/78.8/89.3. All trained on the
  same data and hyperparameters (TinyBERT reimplemented) [A1, A2, A3, A4] (Sec. 4.3, pp. 6–7,
  Table 3, p. 6).
- C6: A teacher assistant helps these small students a little: 6x384 72.7/82.4/91.2, 4x384
  69.7/80.6/90.6, 3x384 66.9/79.1/89.7 (same three tasks) [A1, A2, A3, A4] (Table 3, p. 6).
- C7: Value-relation transfer helps at every size. Without it, SQuAD / MNLI / SST-2: 6x384
  71.0/80.9/89.9, 4x384 67.5/79.0/89.2, 3x384 64.2/77.8/88.3 (with it: C5's MiniLM numbers)
  [A1, A2, A3, A4] (Sec. 4.4, p. 7, Table 5, p. 7).
- C8: KL on value relations is at least as good as MSE on projected values: Value-MSE gets
  71.4/82.0/90.8 (6x384), 68.3/80.1/89.9 (4x384), 65.5/78.4/89.3 (3x384; SST-2 ties)
  [A1, A2, A3, A4] (Sec. 4.4, p. 7, Table 6, p. 7).
- C9: Distilling only the last layer beats the same two losses applied layer to layer with
  TinyBERT's uniform layer mapping. Layer-to-layer gets 71.6/81.8/90.6 (6x384), 67.6/79.9/89.6
  (4x384), 64.8/77.7/88.6 (3x384) [A1, A2, A3, A4] (Sec. 4.4, p. 7, Table 7, p. 8).
- C10: From the in-house teacher, a 12x384 student (33M) averages 83.1 over C2's eight tasks
  against BERT-base's 81.5 (SQuAD 81.7 vs 76.8) while 2.7x faster; a 6x384 student with TA (22M)
  averages 79.6. The in-house teacher's own scores aren't reported [A2, A4, A5, A6]
  (Sec. 5.1, p. 7, Table 8, p. 8).
- C11: Multilingual students of XLM-R-base (XNLI mean accuracy 74.5; MLQA mean F1/EM 64.9/46.9
  as fine-tuned by the authors): 12x384 gets 71.1 and 63.2/44.7, 6x384 with TA 68.0 and 53.7/36.6;
  transformer params 85M → 21M and 11M [A1, A4] (Sec. 5.3, pp. 8–9, Table 11-13, pp. 9–10).
- C12: On abstractive summarisation the 12x384 model (33M, from the in-house teacher) has higher
  ROUGE than BERTSumAbs (156M) and MASS-base (123M) on CNN/DailyMail and XSum [A4, A6]
  (Sec. 5.2, p. 8, Table 10, p. 9).

## Implementation notes

- 6x768 student: Adam (0.9, 0.999), batch 1024, peak LR 5e-4, 400k steps; other BERT-teacher
  students batch 256, peak LR 3e-4; linear warmup 4,000 steps then linear decay, dropout 0.1,
  weight decay 0.01, max length 512, 8 V100s with mixed precision (source: Sec. 4.1, p. 5).
- Fine-tuning: GLUE max length 128, batch 32, LR from {2e-5, 3e-5, 4e-5, 5e-5}, 3–5 epochs (up to
  10 for CoLA, RTE, MRPC); SQuAD 2.0 max length 384, batch 32, LR 6e-5, 3 epochs, for students of
  BERT (source: App. B, p. 14).
- No temperature appears in Eq. 6–9 beyond √d_k (source: Eq. 6-9, p. 4).
- Student initialisation is not stated; random is the likely reading (source: assumption).
- The batch size of the timing run, and whether the seconds are per 100 batches, aren't clear:
  the text says the average running time of 100 batches (source: Sec. 4.1, p. 5).
- Code and models: https://aka.ms/minilm, not read (source: footnote 1, p. 1).

## Limitations / open questions

- No phone or CPU latency: speed is only on a server GPU (Table 4, p. 6).
- The loss of accuracy grows as the student shrinks: on SQuAD 2.0 / MNLI-m / SST-2, BERT-base
  has 76.8/84.5/93.2 against 66.2/78.8/89.3 for 3x384 (Table 2, p. 5, Table 3, p. 6).
- Relations between hidden states were also tried and gave unstable student results across teachers
  (Sec. 4.4, p. 7).
- The DistilBERT and TinyBERT rows of Table 2 are their released models (DistilBERT's GLUE numbers
  from its paper), not retrained under the same setup (Table 2, p. 5).
- Compressing larger pre-trained models is left to future work (Sec. 7, p. 11).
- Open question (reader's): the relation losses need tokens that correspond between teacher and
  student. For a vision policy that means the same patch or cell layout, and nothing here tests
  images, action outputs or conv students.
- Open question (reader's): "task-agnostic" here means one distilled checkpoint fine-tuned once per
  task; no single set of weights is shown to do several tasks at once.

## Related

- related [[sun2020mobilebert]]: MobileBERT, whose layer-to-layer scheme needs equal
  depth; MiniLM doesn't compare scores with it (Sec. 4.3, p. 6).
- related [[jiao2020tinybert]]: baseline, using its second public model without task-specific
  distillation or augmentation; [[jiao2020tinybert#C18]] ranks TinyBERT6 above MiniLM's reported
  numbers with task-specific distillation, so the two rankings aren't like for like (Table 2, p. 5).
- related [[sanh2019distilbert]]: baseline (Table 2, p. 5).
- related [[romero2015fitnets]]: cited for intermediate-representation distillation
  (Sec. 2.3, p. 3, Sec. 6.2, p. 10).
- related [[turc2019well]]: cited for pre-trained students in
  task-specific distillation (Sec. 6.2, p. 10).
- related [[zagoruyko2017paying]]: cited as prior attention-based distillation (Sec. 6.2, p. 10).
- related [[hinton2014distilling]]: cited as prior distillation
  (Sec. 6.2, p. 10).

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
