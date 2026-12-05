---
id: turc2019well
title: "Well-Read Students Learn Better: On the Importance of Pre-training Compact Models"
authors: [Iulia Turc, Ming-Wei Chang, Kenton Lee, Kristina Toutanova]
year: 2019
venue: arXiv preprint
url: https://arxiv.org/abs/1908.08962
arxiv: 1908.08962
doi:
pdf_sha256: 3e36bc02b4e843b1a9fe25e3c7da235951f28793de4a003fe45a8c2cb16935c6
tags: [distillation, model-compression, bert, transformer, language-model, pre-training, student-initialization]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# Well-Read Students Learn Better: On the Importance of Pre-training Compact Models

<!-- arXiv v2 PDF; licence: arXiv.org perpetual non-exclusive licence 1.0. Notes paraphrase.
Values marked "from Fig." are read off plots by the reader and are approximate (about ±0.3). -->

## TL;DR

Pre-training a small BERT with masked LM before distilling a fine-tuned BERT-large into it
("Pre-trained Distillation") beats distilling into a random student or only fine-tuning, at 5
student sizes on 4 tasks; on Amazon reviews an 11M student reaches the 340M teacher's accuracy.

## Problem

Compact models for a memory and latency budget: the simple baseline of pre-training and
fine-tuning a small transformer had been overlooked, and it was unclear whether a student needs
pre-training when the teacher already carries it, or how distillation depends on student size and
on the unlabelled transfer data (Sec. 1, pp. 1–2, p. 4).

## Method

- **Pre-trained Distillation (PD):** (1) pre-train the student with masked LM and next-sentence
  objectives on unlabelled text; (2) train it on the teacher's soft labels over an unlabelled
  transfer set; (3) optionally fine-tune on labelled data, called PDF (Alg. 1, p. 2, Sec. 3, p. 3).
- **Distillation loss:** cross-entropy against the teacher's class distribution, temperature 1, no
  hard labels (Alg. 1, p. 2, Sec. 5.1, p. 5).
- **Students:** 24 transformers, L in {2, 4, ..., 12} layers by H in {128, 256, 512, 768}, H/64
  heads, FFN 4H. Five are plotted: Tiny 2/128, Mini 4/256, Small 4/512, Medium 8/512, Base 12/768
  (Sec. 5, p. 5, Table 1, p. 3).
- **Baselines:** basic supervised training, distillation from a random initialisation, and
  pre-training plus fine-tuning (PF) (Fig. 4, p. 5, Sec. 5.1, pp. 5–6).
- **Teachers:** fine-tuned BERT-large (340M) in the analysis, BERT-base in the comparison with
  concurrent work (p. 2, Sec. 4, p. 4).
- **Tasks and transfer sets:** MNLI (390k labels) and RTE (2.5k) with 1.3M NLI-like pairs; SST-2
  (68k) with 1.7M movie reviews; Amazon Book Reviews (50k) with 8M book reviews
  (Table 4, p. 6, Sec. 5.2, p. 6).

## Assumptions

- A1: The task is classification and the teacher gives a class distribution per input
  (Sec. 5.1, p. 5).
- A2: A large, accurate teacher has been fine-tuned on the task's labelled data (p. 2, Sec. 5.1, p. 5).
- A3: A large unlabelled general-domain text corpus is available for pre-training the student
  (BookCorpus and English Wikipedia unless stated) (p. 3, Table 4, p. 6).
- A4: An unlabelled transfer set of task-like inputs is available (p. 3).
- A5: Students are BERT-style transformers on text, with H/64 heads and FFN size 4H
  (p. 2, Sec. 5, p. 5).
- A6: Latency is measured on Cloud TPU v2 with batch size 1 and sequence length 512 (Table 1, p. 3).

## Claims

- C1: Student params (M) and speed-up over BERT-large for the five plotted sizes: Tiny 4.4 and
  65.24x, Mini 11.3 and 15.96x, Small 29.1 and 7.27x, Medium 41.7 and 3.64x, Base 110.1 and 1.25x
  [A5, A6] (Table 1, p. 3).
- C2: PD beats basic training, distillation alone and PF at all five sizes on MNLI, RTE, SST-2 and
  Amazon reviews [A1, A2, A3, A4, A5] (Fig. 7, p. 8, Sec. 6.2, pp. 7–8).
- C3: A student that is not pre-trained learns much less from the teacher. Accuracy for PD /
  distillation alone (from Fig.): MNLI Tiny 72/61, Mini 78.5/66, Base 84/70 (teacher 86); SST-2
  Tiny 86/83, Mini 92/83, Base 93/85 (teacher 94); RTE Tiny 64/54, Base 70/62 (teacher 70)
  [A1, A2, A3, A4, A5] (Fig. 7, p. 8).
- C4: On Amazon reviews, Mini with PD matches the teacher (31x smaller, 16x faster); distillation
  alone needs Base, 10x larger, for the same [A1, A2, A3, A4, A5, A6] (Sec. 6.2, p. 8).
- C5: Which single method is second best depends on the transfer set: PF beats distillation on
  MNLI and RTE (1.3M, slightly out-of-domain; the text says by 12% and 8% on average), while
  distillation beats PF by about 3% on Amazon reviews (8M, in-domain)
  [A1, A2, A3, A4, A5] (Sec. 6.2, p. 8, Fig. 7, p. 8).
- C6: Transfer-set size (Amazon): distillation alone needs all 8M examples with the Base student
  to reach the teacher and is 4% behind it with 1M; PD with Mini reaches it with 5M
  [A1, A2, A3, A4, A5] (Sec. 6.2, p. 8, Fig. 8, p. 9).
- C7: Transfer-set domain (Amazon, Mini, 1.7M documents; similarity S from word-frequency ranks):
  accuracy rises with S. At S = 0.43 (Wikipedia) distillation alone is 1.8% worse than basic
  training, PD loses much less (slightly below PF), and adding fine-tuning (PDF) puts it about 1.5%
  above PF
  [A1, A2, A3, A4, A5] (Sec. 6.2, pp. 8–9, Fig. 9, p. 9).
- C8: Pre-training and distillation compound even on the same data: with both on the NLI transfer
  set, PD beats PF on that set by 2.2% on average over student sizes on MNLI, and also beats
  distillation alone [A1, A2, A4, A5] (Sec. 6.3, p. 9, Fig. 10, p. 9).
- C9: Pre-training only the word embeddings is not enough; most of PD's gain over distillation needs
  pre-trained transformer layers. On MNLI the embeddings alone give this share of the gain (from
  Fig.): Tiny about 3%, Mini 20%, Small 46%, Medium 39%, Base 33%
  [A1, A2, A3, A4, A5] (Sec. 6.1, p. 6, Fig. 5, p. 7).
- C10: Initialising by truncating a pre-trained 12-layer model is worse than pre-training the
  student at its own depth, most for shallow ones (MNLI Tiny about 66 vs 72 from Fig.; no gap at
  12 layers) [A1, A2, A3, A4, A5] (Sec. 6.1, p. 7, Fig. 5, p. 7).
- C11: For a fixed parameter budget, prefer depth over width, especially when pre-trained: on
  SST-2, 2L/768H (39.2M) is clearly worse than 6L/512H (35.4M); random-init students' accuracy
  mostly follows parameter count and gains little from more [A1, A2, A3, A4, A5]
  (Sec. 6.1, p. 7, Fig. 6, p. 7).
- C12: With 6L/768H students, a BERT-base teacher and transfer set equal to the labelled set, the
  6-task GLUE meta score is: test PD 82.1, Sun et al.'s patient KD 81.7, PF 81.6, truncated and
  fine-tuned 80.5; dev PD 84.4, PF 82.8, DistilBERT (Sanh) 82.3 [A1, A2, A3, A5]
  (Sec. 4, pp. 4–5, Table 3, p. 4).
- C13: Transferring intermediate-layer activations gave only slight gains, smaller than those of
  pre-training and not complementary to them (no numbers reported) [A1, A2, A3, A5]
  (Sec. 7, p. 10).

## Implementation notes

- Temperature 1; tuning it gave no notable gain (source: Sec. 5.1, p. 5, footnote 2).
- No hard-label term, since transfer examples need not have labels; the optional fine-tuning step
  plays that role (source: footnote 2, p. 5).
- None of the student's weights are frozen in distillation, including pre-trained embeddings
  (source: footnote 3, p. 6).
- Pre-training follows BERT's procedure (source: Sec. 6.2, p. 8).
- Optimiser, learning rates, batch sizes and step counts aren't given (source: assumption that
  BERT's defaults apply).
- Transfer-set similarity: Spearman rank correlation of the frequencies of the 100 most common
  words (source: Sec. 6.2, pp. 8–9).
- The paper says the authors will release the 24 pre-trained models (source: Abstract, p. 1).

## Limitations / open questions

- The architecture is fixed to transformers and only one teacher is used, with no claim about the
  best choice (p. 2).
- Latency is relative, on a TPU, not on a phone or CPU (Table 1, p. 3).
- Table 3 gives no teacher score, and its concurrent-work rows are as reported by their authors
  (Table 3, p. 4).
- Inconsistency (reader's plot reading): Fig. 5 puts the word-embedding share of PD's gain at
  about 45% for Small and 33-40% for Medium and Base, not "less than 24%" (and about 3% for Tiny against the text's 5%); the text also says Tiny
  loses over 73% of the gain by truncation, where the plot suggests about half (Sec. 6.1,
  pp. 6–7, Fig. 5, p. 7).
- Inconsistency (reader's plot reading): PF's average lead over distillation on RTE looks like
  about 5 points in Fig. 7, not 8% (8% could be relative, but the same reading doesn't fit MNLI's
  12%, which would be about 17%) (Sec. 6.2, p. 8, Fig. 7, p. 8).
- Inconsistency: the text calls the cheapest student "Small" (77x smaller, 65x faster); those are
  Tiny's numbers (Sec. 5, p. 5, Table 1, p. 3).
- Open question (reader's): the pre-training here is self-supervised on a corpus far larger than
  the task's. Nothing says what plays that role for a game player (frames from many games, or one
  game's), or whether it helps a conv or policy student.
- Open question (reader's): each task gets its own student; no cross-task retention is measured.

## Related

- related [[sanh2019distilbert]]: compared on GLUE dev; the paper cites its earlier blog-post version
  (Table 3, p. 4).
- related [[romero2015fitnets]]: cited among intermediate-activation transfer methods; related
  approaches the authors tried added little (Sec. 7, p. 10).
- uses [[hinton2014distilling]]: the distillation method used
  (Sec. 5.1, p. 5).

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
