---
id: jiao2020tinybert
title: "TinyBERT: Distilling BERT for Natural Language Understanding"
authors: [Xiaoqi Jiao, Yichun Yin, Lifeng Shang, Xin Jiang, Xiao Chen, Linlin Li, Fang Wang, Qun Liu]
year: 2020
venue: Findings of EMNLP 2020
url: https://arxiv.org/abs/1909.10351
arxiv: 1909.10351
doi:
pdf_sha256: 23f43a2b372c9e2a152acad177ef5ae016b898dfd784c0c7d93e046fa1845fd4
tags: [distillation, model-compression, bert, transformer, attention-transfer, intermediate-features, data-augmentation]
area: representation-learning
area2:
status: read
read: 2026-12-05
---

# TinyBERT: Distilling BERT for Natural Language Understanding

<!-- Copy read: arXiv v5 (2020-10-16), all 12 PDF pages including Apps. A-D (pp. 10-12). Licence:
arXiv's non-exclusive distribution licence; the note paraphrases and copies no figures. -->

## TL;DR

Distils BERT into a shallower and narrower Transformer by matching embeddings, attention matrices,
hidden states and logits, both in pre-training and per task on augmented data. The 4-layer student
is 7.5x smaller and 9.4x faster (K80) and scores 77.0 vs the teacher's 79.5 on GLUE test.

## Problem

Large pre-trained models are hard to run on phones and other edge devices (Sec. 1, p. 1). BERT is
pre-trained then fine-tuned, so a distillation strategy is needed for both stages (Sec. 1, pp. 1-2).

## Method

Matched quantities, all with mean squared error except the logits (Sec. 3.1, pp. 3-4):
- attention: the **unnormalised** (pre-softmax, scaled query-key product) matrix of every head, averaged over heads (Eq. 7);
- hidden states: Transformer-layer outputs, through a learned linear map from student width d′ to
  teacher width d (Eq. 8);
- embeddings: the same, with its own linear map (Eq. 9);
- predictions: soft cross-entropy between teacher and student logits at temperature t = 1 (Eq. 10).

Student layer m learns from teacher layer g(m); TinyBERT4 uses g(m) = 3m, all layer weights 1
(Eq. 6, Eq. 11, Sec. 4.2, p. 6).

Two stages (Sec. 3.2, pp. 4-5):
- **General distillation**: teacher is BERT-base without fine-tuning, on a large corpus;
  intermediate losses only, no prediction loss. The result initialises the next stage.
- **Task distillation**: teacher is the fine-tuned BERT, on an augmented task set. First the
  intermediate losses, then the prediction loss (Sec. 4.2, p. 6).
- **Data augmentation** (Alg. 1, p. 5): word-level replacement, using BERT's masked-token predictions
  for single-piece words and GloVe neighbours otherwise.

Sizes (Sec. 4.2, pp. 5-6): teacher 12 layers, d 768, feed-forward 3072, 12 heads, 109M parameters;
TinyBERT4 4 layers, d 312, feed-forward 1200, 12 heads, 14.5M; TinyBERT6 6 layers at teacher width.

GLUE **test**, selected rows of Table 1, p. 6 (Avg over nine columns, MNLI counted twice; recounted):

| system | params | FLOPs | speed-up (K80) | CoLA | Avg |
|---|---|---|---|---|---|
| BERT-base (teacher) | 109M | 22.5B | 1.0x | 52.8 | 79.5 |
| BERT-tiny (pre-trained directly) | 14.5M | 1.2B | 9.4x | 19.5 | 70.2 |
| BERT-small | 29.2M | 3.4B | 5.7x | 27.8 | 72.1 |
| BERT4-PKD | 52.2M | 7.6B | 3.0x | 24.8 | 72.6 |
| DistilBERT4 | 52.2M | 7.6B | 3.0x | 32.8 | 71.9 |
| MobileBERT-tiny (24 layers) | 15.1M | 3.1B | - | 46.7 | 77.0 |
| TinyBERT4 | 14.5M | 1.2B | 9.4x | 44.1 | 77.0 |
| DistilBERT6 | 67.0M | 11.3B | 2.0x | 49.0 | 76.8 |
| TinyBERT6 | 67.0M | 11.3B | 2.0x | 51.1 | 79.4 |

Ablations on four GLUE **dev** tasks (MNLI-m, MNLI-mm, MRPC, CoLA), TinyBERT4 average (Table 2-4,
pp. 7-8):

| variant | Avg | variant | Avg |
|---|---|---|---|
| full | 75.6 | no embedding loss | 74.1 |
| no general distillation | 72.5 | no prediction loss | 73.5 |
| no task distillation | 68.5 | no Transformer-layer losses | 56.3 |
| no data augmentation | 68.4 | no attention loss | 71.0 |
| top-layer mapping | 70.9 | no hidden-state loss | 72.9 |
| bottom-layer mapping | 71.3 | | |

## Assumptions

- A1: Teacher and student are Transformer encoders whose attention matrices and layer outputs can be paired, with equal head counts (Sec. 3.1, pp. 3-4)
- A2: A pre-trained teacher and a large unlabelled text corpus are available for general distillation (Sec. 3.2, p. 4)
- A3: Each task has labelled data and a fine-tuned teacher, and one student is trained per task (Sec. 3.2, p. 5, Table 1, p. 6)
- A4: Task inputs can be augmented by label-preserving word replacement (reader's inference, Alg. 1, p. 5)
- A5: Inputs are English text and tasks are NLU or question-answering benchmarks (reader's inference, Sec. 4.1, p. 5)

## Claims

- C1: TinyBERT4 (14.5M parameters, 1.2B FLOPs) is 7.5× smaller and 9.4× faster on a single K80 GPU than BERT-base, and scores 77.0 vs 79.5 on the GLUE test average, over 96.8% of the teacher [A1, A2, A3, A4, A5] (Table 1, p. 6, Abstract)
- C2: TinyBERT4 beats the same-sized BERT-tiny, pre-trained directly, on every GLUE task and by 6.8 points on average [A1, A2, A3, A4, A5] (Table 1, p. 6, Sec. 4.4, p. 7)
- C3: TinyBERT4 beats 4-layer BERT-PKD and DistilBERT by at least 4.4 average points with about 28% of their parameters and 3.1× their speed [A1, A2, A3, A4, A5] (Table 1, p. 6, Sec. 4.4, p. 7)
- C4: TinyBERT4 matches the 24-layer MobileBERT-tiny's average (77.0) with 38.7% of its FLOPs; the authors note the comparison may not be fair (different teacher and distillation scope) [A1, A2, A3, A4, A5] (Table 1, p. 6, Sec. 4.4, p. 7)
- C5: TinyBERT6 (67M, 2.0× faster) averages 79.4 against the teacher's 79.5 and 76.8 for DistilBERT6 [A1, A2, A3, A4, A5] (Table 1, p. 6)
- C6: All 4-layer distilled students trail the teacher widely on CoLA; TinyBERT4 scores 44.1 vs 52.8, above the other 4-layer students (MobileBERT-tiny, 24 layers, scores 46.7) [A1, A2, A3, A4, A5] (Table 1, p. 6, Sec. 4.4, p. 7)
- C7: Removing task distillation or data augmentation costs about 7 points (75.6 to 68.5 and 68.4); removing general distillation costs 3.1 (72.5), most of it on CoLA (50.8 to 40.8) [A1, A2, A3, A4, A5] (Table 2, Sec. 4.5.1, p. 7)
- C8: Removing all Transformer-layer losses drops the average from 75.6 to 56.3, which the authors attribute to the student getting no good initialisation of its layers in general distillation [A1, A2, A3, A4, A5] (Table 3, p. 7, Sec. 4.5.2, p. 8)
- C9: Attention matching matters more than hidden-state matching (71.0 without attention, 72.9 without hidden states), and the two are complementary [A1, A2, A3, A4, A5] (Table 3, p. 7, Sec. 4.5.2, p. 8)
- C10: The prediction loss and the embedding loss matter less: 73.5 and 74.1 without them [A1, A2, A3, A4, A5] (Table 3, p. 7)
- C11: Mapping student layers uniformly over the teacher's depth (75.6) beats copying its top layers (70.9) or bottom layers (71.3) on all four tasks; top beats bottom on MNLI and loses on MRPC and CoLA [A1, A2, A3, A4, A5] (Table 4, Sec. 4.6, p. 8)
- C12: Fitting unnormalised attention matrices converges faster and performs better than fitting the softmax outputs (no numbers given) [A1] (Sec. 3.1, p. 4)
- C13: Temperature t = 1 performs well for the prediction loss [A1, A3] (Sec. 3.1, p. 4)
- C14: Adding prediction-layer distillation in the pre-training stage gave no extra downstream gain once the layer and embedding losses were used (preliminary experiments, no numbers) [A1, A2] (footnote 2, pp. 4-5)
- C15: On SQuAD 1.1 dev TinyBERT4 gets 72.7 EM / 82.1 F1 and TinyBERT6 79.7 / 87.5, against the teacher's 80.7 / 88.4; on SQuAD 2.0, 68.2 / 71.8 and 74.7 / 77.7 against 74.5 / 77.7. Here the prediction loss uses the original, not augmented, training set [A1, A2, A3, A4, A5] (Table 6, App. B, p. 11)
- C16: Initialising the small student by direct pre-training and then task distillation (no augmentation) averages 63.6, against 68.4 when initialised by general distillation; it is below plain BERT-tiny on MRPC and CoLA [A1, A2, A3, A5] (Table 7, App. C, pp. 11-12)
- C17: General distillation alone, without the masked-LM or next-sentence tasks, gives 61.1 against 63.9 for directly pre-trained BERT-tiny on the four dev tasks [A1, A2, A5] (Table 7, p. 11, App. C, p. 12)
- C18: On GLUE dev, TinyBERT6 is above the reported DistilBERT6, Poor Man's BERT6, BERT-of-Theseus and MiniLM6 numbers on every task they report [A1, A2, A3, A4, A5] (Table 5, App. A, p. 11)

## Implementation notes

- General distillation: English Wikipedia (2,500M words), max length 128, 3 epochs, other settings as BERT pre-training (source: Sec. 4.2, p. 6)
- Task distillation, intermediate losses: 20 epochs (10 for MNLI, QQP, QNLI; 50 for CoLA), batch 32, learning rate 5e-5 (source: Sec. 4.2, p. 6, footnote 4)
- Then prediction loss: 3 epochs, batch from {16, 32} and learning rate from {1e-5, 2e-5, 3e-5} chosen on dev; STS-B uses the original train set (source: Sec. 4.2, p. 6, footnote 5)
- Max length at task stage: 64 for single sentences, 128 for pairs (source: Sec. 4.2, p. 6)
- Augmentation: p_t = 0.4, 20 samples per example, 15 candidates (source: Sec. 3.2, p. 5)
- Layer mapping for TinyBERT6 isn't stated; g(m) = 2m would follow the uniform rule (source: assumption)
- The linear maps for hidden states and embeddings are used only for training (source: assumption)
- Code and models: github.com/huawei-noah/Pretrained-Language-Model, TinyBERT directory, not read (source: footnote 1, p. 1)

## Limitations / open questions

- Speed-up is measured on a K80 GPU only; no phone or CPU latency is given, though edge devices motivate the work (Table 1, p. 6).
- Reader's observation: the speed-up doesn't track FLOPs: TinyBERT4 has 18.75× fewer FLOPs than the teacher (1.2B vs 22.5B) but is 9.4× faster (Table 1, p. 6).
- Reader's observation: the batch size and sequence length of the K80 timing aren't given (Table 1, p. 6).
- Fixed layer mappings; choosing layers per task is left to future work (Sec. 4.6, p. 8).
- Ablations use the dev set and four tasks; Table 1 uses the test set, so their averages aren't comparable (pp. 6-7).
- QA is harder to distil than GLUE, left as future work (App. B, p. 11).
- "No Transformer-layer losses" also changes the initialisation, since only the embedding loss remains in general distillation (footnote 11, p. 8).
- Table 5 lists DistilBERT6 SST-2 as 92.7; DistilBERT's own Table 1 gives 91.3 and 92.7 is its BERT-base value ([[sanh2019distilbert]]; reader's comparison, p. 11).
- Open question: how much of the gain over baselines is data augmentation, which the baselines don't use as far as the paper says?

## Related

- uses [[vaswani2017attention]]: attention matrices and Transformer layers are what is distilled
- related [[romero2015fitnets]]: also matches intermediate features through a learned projection, here at every student layer plus attention; cited only as a knowledge distillation reference (Sec. 1, p. 1)
- related [[sanh2019distilbert]]: pre-training-only distillation, a baseline here
- related Hinton et al. 2015, "Distilling the Knowledge in a Neural Network" (hinton2014distilling, not on main yet): the prediction-layer loss

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
