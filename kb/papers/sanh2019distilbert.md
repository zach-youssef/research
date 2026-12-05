---
id: sanh2019distilbert
title: "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter"
authors: [Victor Sanh, Lysandre Debut, Julien Chaumond, Thomas Wolf]
year: 2019
venue: NeurIPS 2019 EMC^2 workshop
url: https://arxiv.org/abs/1910.01108
arxiv: 1910.01108
doi:
pdf_sha256: a70c78e2b4db85bfee7696e19829571a3b05f69c616db5c039f6f4eb33b1a0b6
tags: [distillation, model-compression, bert, transformer, language-model, pre-training, on-device]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter

<!-- Copy read: arXiv v4 (2020-03-01, which fixes an evaluation-metric bug), all 5 PDF pages; no
appendix. Licence: arXiv's non-exclusive distribution licence; the note paraphrases and copies no
figures. -->

## TL;DR

Distils BERT-base into a half-depth Transformer during pre-training, with soft-target, masked-LM and
hidden-state cosine losses, then fine-tunes it as usual. It has 40% fewer parameters (66M vs 110M),
runs 60% faster on CPU and keeps 97% of BERT's GLUE dev macro-score.

## Problem

Pre-trained language models kept growing, which costs energy to train and hinders on-device,
real-time use (Sec. 1, p. 1). Most earlier BERT distillation built task-specific students; this
paper distils a general-purpose model that can then be fine-tuned on many tasks (Sec. 5, p. 4).

## Method

- **Student** (Sec. 3, p. 2): BERT's architecture without token-type embeddings and pooler, with
  half as many layers. Width is kept: the authors found hidden size matters less than layer count
  for computation time at a fixed parameter budget.
- **Initialisation** (Sec. 3, p. 2): copy one teacher layer out of every two (same dimensions).
- **Losses** (Sec. 2, p. 2): a linear combination of (a) a distillation cross-entropy between teacher
  and student softmaxes at temperature T (same T for both in training, T = 1 at inference), (b) the
  masked-language-modelling loss and (c) a cosine embedding loss aligning the directions of teacher
  and student hidden-state vectors.
- **Pre-training** (Sec. 3, p. 3): same corpus as BERT (English Wikipedia and Toronto Book Corpus),
  batches up to 4K examples by gradient accumulation, dynamic masking, no next-sentence objective.
- **What is matched**: output distributions and hidden states. No attention maps.
- **When**: in pre-training. A second distillation during fine-tuning is tried only on SQuAD.

GLUE dev (Table 1, p. 3; BERT and DistilBERT are medians of 5 seeds, ELMo as its authors reported):

| model | Score | CoLA | MNLI | MRPC | QNLI | QQP | RTE | SST-2 | STS-B | WNLI |
|---|---|---|---|---|---|---|---|---|---|---|
| ELMo | 68.7 | 44.1 | 68.6 | 76.6 | 71.1 | 86.2 | 53.4 | 91.5 | 70.4 | 56.3 |
| BERT-base | 79.5 | 56.3 | 86.7 | 88.6 | 91.8 | 89.6 | 69.3 | 92.7 | 89.0 | 53.5 |
| DistilBERT | 77.0 | 51.3 | 82.2 | 87.5 | 89.2 | 88.5 | 59.9 | 91.3 | 86.9 | 56.3 |

Ablation, change in GLUE macro-score from the full model (triple loss, teacher-layer init)
(Table 4, p. 4): without distillation loss −2.96; without cosine loss −1.46; without masked-LM loss
−0.31; triple loss with random initialisation −3.69.

## Assumptions

- A1: A larger pre-trained Transformer of the same architecture family and hidden size is available as teacher, so layers can be copied and hidden states compared directly (Sec. 3, p. 2)
- A2: Pre-training uses a large unlabelled corpus, the same one the teacher was trained on (Sec. 3, p. 3)
- A3: The model is fine-tuned on each downstream task afterwards, one task per model, without ensembling or multi-tasking (Sec. 4, p. 3)
- A4: Inputs are English text and tasks are NLU benchmarks (reader's inference, Sec. 4, p. 3)

## Claims

- C1: DistilBERT has 40% fewer parameters than BERT-base (66M vs 110M) [A1] (Table 3, p. 3, Sec. 4.1)
- C2: It scores 77.0 on the GLUE dev macro-average against 79.5 for BERT-base (about 97%) and 68.7 for an ELMo BiLSTM baseline [A1, A2, A3, A4] (Table 1, p. 3, Sec. 4)
- C3: On IMDb test accuracy it is 0.64 points below BERT-base (92.82 vs 93.46) [A1, A2, A3, A4] (Table 2, p. 3)
- C4: On SQuAD 1.1 dev it scores 77.7 EM / 85.8 F1 against BERT-base's 81.2 / 88.5 [A1, A2, A3, A4] (Table 2, p. 3)
- C5: Adding a second distillation, from a SQuAD-fine-tuned BERT during fine-tuning, raises DistilBERT to 79.1 EM / 86.9 F1 on SQuAD dev (the body text gives 70.4 EM / 79.8 F1, p. 4) [A1, A2, A3, A4] (Table 2, p. 3)
- C6: A pass over the STS-B dev set on CPU (Intel Xeon E5-2690 v3 Haswell @2.9GHz) at batch size 1 takes 410 s against 668 s for BERT-base (the paper's "60% faster", a 1.63× ratio) and 895 s for ELMo [] (Table 3, p. 3, Sec. 4.1, p. 4)
- C7: In an iPhone 7 Plus question-answering app, DistilBERT is 71% faster than the BERT-base model, excluding tokenisation, and the whole model is 207 MB without quantisation [] (Sec. 4.1, p. 4)
- C8: Removing the distillation loss costs 2.96 GLUE macro-score points and removing the cosine hidden-state loss 1.46, while removing the masked-LM loss costs only 0.31 [A1, A2, A3, A4] (Table 4, p. 4, Sec. 4.2)
- C9: Random initialisation instead of copying every other teacher layer costs 3.69 points, the largest drop in the ablation [A1, A2, A3, A4] (Table 4, p. 4)
- C10: General-purpose distillation in pre-training was found more beneficial than task-specific distillation; the paper shows no table for this comparison [A1, A2, A3, A4] (Sec. 5, p. 4)
- C11: For a fixed parameter budget, changing hidden size has less effect on computation efficiency than changing the number of layers, on modern linear-algebra frameworks (authors' investigation, no numbers given) [] (Sec. 3, p. 2)
- C12: Distillation pre-training took about 90 hours on 8 16 GB V100 GPUs; for comparison RoBERTa took 1 day on 1024 32 GB V100s [A1, A2] (Sec. 3, p. 3)

## Implementation notes

- Inferred, not in the paper: about 0.27 s per example on that Xeon for DistilBERT (410 s / 1,500) and 0.45 s for BERT-base (668 s / 1,500), if STS-B dev has 1,500 pairs (source: assumption; the size is the reader's recollection of the STS-B dev split, not checked against a source; times from Table 3, p. 3)
- The loss weights, the training temperature T and which hidden layers the cosine loss pairs aren't stated (source: Sec. 2, p. 2)
- The printed distillation loss is Σ t_i log s_i without the minus sign; minimise its negative (source: assumption, Sec. 2, p. 2)
- Teacher BERT-base has 12 layers, so the halved student has 6 (source: assumption, from BERT-base's standard configuration, which the paper does not restate)
- Training code and weights are in the HuggingFace Transformers library, not read here (source: Sec. 1, p. 2)
- Mobile app code: github.com/huggingface/swift-coreml-transformers, not read (source: footnote 5, p. 4)

## Limitations / open questions

- Speed is reported for one server CPU (Xeon E5-2690 v3) and one phone (iPhone 7 Plus) only; the phone result gives no absolute latency (Sec. 4.1, p. 4).
- The student is only made shallower; width, and so per-layer memory and cost, is unchanged (Sec. 3, p. 2).
- The ablation removes one component at a time and reports only the macro-score (Table 4, p. 4).
- Internal inconsistencies:
  - The text says the SQuAD result with two distillation steps is 79.8 F1 and 70.4 EM, within 3 points of the full model; Table 2 gives 86.9 F1 and 79.1 EM (pp. 3-4).
  - The text says DistilBERT is within 3.9 points of BERT on SQuAD; Table 2's gaps are 3.5 EM and 2.7 F1 (p. 3).
  - It says "up to 19 points" over ELMo on STS-B; Table 1 gives 16.5 on STS-B (the largest gap is 18.1, on QNLI), and "always on par or improving" includes 91.3 vs 91.5 on SST-2 (p. 3).
  - The mean of BERT-base's nine task scores in Table 1 is 79.7, not the printed 79.5; the other two rows match (reader's recount, p. 3). The printed value may be a median of per-seed macro-scores, since the results are medians of 5 seeds (reader's guess).
- Open question: how much of the speed-up survives quantisation or a phone's neural accelerator?

## Related

- uses [[vaswani2017attention]]: teacher and student are Transformers
- related Hinton et al. 2015, "Distilling the Knowledge in a Neural Network" (hinton2014distilling, not on main yet): the softened-softmax loss used here

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
