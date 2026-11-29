---
id: kumar2022finetuning
title: Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution
authors: [Ananya Kumar, Aditi Raghunathan, Robbie Jones, Tengyu Ma, Percy Liang]
year: 2022
venue: ICLR 2022 (arXiv preprint v1 read; venue from the arXiv listing)
url: https://arxiv.org/abs/2202.10054
arxiv: 2202.10054
doi:
pdf_sha256: dc52ebad1dba8876ecad06788754a387d4274aa7bcda0d0296a96928aa747cf8
tags: [fine-tuning, linear-probing, lp-ft, transfer-learning, distribution-shift, pretraining, theory]
area: representation-learning
area2: generalization
status: read
read: 2026-11-28
---

# Fine-Tuning can Distort Pretrained Features and Underperform Out-of-Distribution

## TL;DR

Full fine-tuning of a good pretrained encoder with a random head beats linear probing in-distribution
but loses out-of-distribution (66.2 vs 59.3 average over 10 shifts); a two-layer linear theory explains
this as feature distortion. Linear probing then fine-tuning (LP-FT) gets the best of both (85.7 ID, 68.9 OOD).

## Problem

Fine-tuning all parameters is the default way to use a pretrained model and is known to beat linear
probing in-distribution (ID), but its out-of-distribution (OOD) accuracy under large shift was not
well studied, and fine-tuning's trajectory (non-convex, overparameterised) was hard to analyse
(Sec. 1, pp. 1-3). The paper asks when fine-tuning underperforms linear probing OOD and how to avoid it.

## Method

- Predictor f(x) = v^T g_B(x): a feature extractor B (initialised at pretrained B0) and a linear head v.
  Linear probing (LP) trains v only; fine-tuning (FT) trains v and B, with v random (or zero)
  initialised; LP-FT first trains v by LP, then fine-tunes both starting from that head (Sec. 2, p. 4;
  Fig. 1, p. 2).
- Theory: linear feature extractor, squared loss, gradient flow on the training loss, ID data
  spanning an m-dimensional subspace S with k < m < d-k, OOD second moment invertible (so OOD has
  directions outside S). Eq. 3.2-3.3 give the FT and LP gradient flows (Sec. 3.1, pp. 4-6).
  Key observation: the gradient on B is zero for directions orthogonal to S, so features change only
  in the ID subspace ("distortion", Eq. 3.6, Fig. 2, pp. 6-7).
- Theorem 3.3 lower-bounds FT's OOD error at all times by a term that grows with the head
  initialisation alignment error phi and with the largest principal angle between the pretrained
  features and S-perp, minus the pretraining error epsilon (Eq. 3.7, p. 8). Theorem 3.5: the LP/FT OOD
  error ratio goes to 0 as B0 approaches the optimal B* (Sec. 3.3, p. 9). Proposition 3.6: FT does
  better ID than LP almost surely (p. 10). Proposition 3.7: with perfect features, FT with a random
  head has OOD loss > 0 at all times, LP-FT has OOD loss 0 (Eq. 3.10-3.11, p. 10).
- Experiments: 10 distribution shifts (Breeds Living-17, Entity-30, DomainNet, CIFAR-10 to STL,
  CIFAR-10 to CIFAR-10.1, FMoW geo-shift, ImageNet to ImageNetV2/R/A/Sketch). ResNet-50 with MoCo-v2,
  CLIP or MoCo-TP pretraining; CLIP ViT-B/16 for ImageNet (Sec. 4, p. 11, App. B.1, pp. 47-48).
- Protocol: FT sweeps 6 learning rates, cosine schedule, batch size 64, early stopping and model
  selection on ID validation; LP is l2-regularised logistic regression on penultimate features;
  3 seeds, 90% CIs; OOD data used only for evaluation (Sec. 4.1, p. 12). LP-FT uses the same compute
  as FT (ImageNet: 5 epochs LP then 5 epochs FT against 10 epochs FT) (Sec. 4.2, p. 12; App. B.1, p. 48).

## Assumptions

- A1: The pretrained features are good: B0 is close to a feature extractor B* that solves both ID and OOD (the theory uses distance epsilon; in practice the pretraining covers ID and OOD inputs) (Sec. 3.1, p. 5, Sec. 4.3, p. 13).
- A2: The OOD shift is large: OOD inputs have directions outside the span of the ID training data (Sec. 3.1, p. 5, Sec. 4.3, p. 13).
- A3: The head is initialised randomly or at zero for plain fine-tuning, so its alignment error phi is large (Sec. 3.2.2, p. 8).
- A4: The theory is a linear two-layer, overparameterised regression model under gradient flow, with a well-specified or linear feature extractor (Sec. 3.1, pp. 4-6).
- A5: The image experiments use classification fine-tuning of a pretrained vision encoder with one learning-rate sweep per method, selected on ID validation accuracy (Sec. 4.1, p. 12).
- A6: Pretraining data was unlabeled or weakly supervised and came from a distribution containing ID and OOD inputs (e.g. MoCo-TP on FMoW satellite images for FMoW) (Sec. 2, p. 4, App. B.1, p. 48).

## Claims

- C1: Averaged over 10 distribution shifts, fine-tuning gets about 2% higher ID accuracy than linear probing but about 7% lower OOD accuracy (ID 85.1 vs 82.9; OOD 59.3 vs 66.2) [A1, A2, A5, A6] (Fig. 1, p. 2, Table 1, p. 12, Table 2, p. 13).
- C2: Linear probing beats fine-tuning OOD on 8 of 10 datasets; the exceptions are CIFAR-10.1 (92.3 FT vs 82.7 LP) and ImageNetV2 (71.5 vs 69.7), where OOD closely replicates ID [A1, A2, A5] (Sec. 4.1, p. 12, Table 2, p. 13).
- C3: LP-FT gets the best average ID (85.7) and OOD (68.9) accuracy, best ID on 5 of 6 ID datasets, and the paper says LP-FT matches or exceeds both on all 10 OOD sets, although in Table 2 LP is 0.9 higher on Entity-30 (63.2 vs 62.3), within the 90% CIs; on FMoW ID it is between LP and FT (51.8 vs 49.1 and 56.5) [A1, A5] (Sec. 4.2, p. 12, Table 1, p. 12, Table 2, p. 13).
- C4: On ImageNet-R and ImageNet-A, LP-FT reaches 72.9 and 49.1 against 52.4 and 27.8 for fine-tuning, with ImageNet ID unchanged (81.7 both) [A1, A5] (Table 1, p. 12, Table 2, p. 13).
- C5: Theorem 3.3: in the overparameterised linear setting, if the largest principal angle between the pretrained features and the orthogonal complement of the ID span has a positive cosine, FT's OOD error is lower-bounded at all times t by a term growing with the head alignment error and shrinking with the pretraining error epsilon; with epsilon = 0 and random head init, OOD error stays above 0 at all times [A1, A2, A3, A4] (Thm. 3.3, Eq. 3.7, pp. 7-8).
- C6: Theorem 3.5: for good features, the ratio of LP's to FT's OOD error goes to 0 in probability as B0 approaches B*, under the ID-subspace assumption and non-degeneracy conditions [A1, A2, A4] (Sec. 3.3, Eq. 3.9, p. 9).
- C7: Proposition 3.7: with perfect pretrained features, FT from a random head has positive OOD loss at all times, while LP-FT (head initialised at the LP solution) has zero OOD loss [A1, A2, A4] (Eq. 3.10-3.11, p. 10).
- C8: Early stopping does not remove the gap: choosing learning rate and stopping point on OOD accuracy, FT averages 61.3% OOD against 67.1% for LP; the paper notes FMoW as the one flip (FT 40.2 vs LP 37.1) [A1, A2, A5] (Sec. 4.3, p. 13, Table 4, p. 49).
- C9: Fine-tuning moves ID features more than OOD features (Living-17 ResNet-50: mean Euclidean change 0.0188 ID vs 0.0167 OOD), (the paper says this holds in 9 of 10 cells; FT on FMoW is the exception, ID 4.87 vs OOD 5.62), and LP-FT moves both about 20x less than FT (0.0011 ID, 0.0009 OOD); App. B.3 tables show LP-FT changes features 30x less than FT on CIFAR-10 and less on all five datasets listed [A1, A2, A5] (Sec. 4.3, p. 13, Table 5-6, p. 50).
- C10: The conditions matter: with MoCo-v1 features about 10% worse on ImageNet, FT beats LP on Living-17 (96 ID/71 OOD vs 92/66); on CIFAR-10 to CIFAR-10.1 FT beats LP OOD (92.3 vs 82.7) and LP-FT is still best (93.5) [A5] (Sec. 4.3, pp. 13-14).
- C11: On Living-17, LP-FT closes most of the OOD gap with LP for other pretraining: with CLIP ResNet-50 LP/FT/LP-FT OOD are 78.6/67.3/77.0 (86% of the gap) and with CLIP ViT-B/16 87.6/81.5/86.1 (75%); LP-FT is best ID in both (95.6, 98.0); with OOD-selected stopping LP-FT and LP tie on ViT (87.9 vs 88.3) [A1, A2, A5] (App. B.4, Table 7-8, p. 51).
- C12: On Living-17 (MoCo-v2 ResNet-50), two cheaper heuristics from the theory recover part of the gap: 10x learning rate on the head (OOD 80.4) and L2 regularisation of the encoder towards its initialisation (80.0), as does side-tuning (81.0), against FT 77.7, LP 82.2 and LP-FT 82.6; LP-FT is best on both ID (97.8) and OOD [A1, A2, A5] (App. B.4, Table 9, pp. 52-53).
- C13: LP-FT has higher effective robustness than FT: on CIFAR-10 to STL at equal ID accuracy (97.2%) LP-FT gets 90.2% OOD against 81.8% for FT [A1, A2, A5] (App. B.5, p. 53).

## Implementation notes

- ImageNet learning rates: FT {1e-4, 3e-4, 1e-3}; LP {0.01, 0.03, 0.1}; LP-FT stage 1 {0.01, 0.03, 0.1}, stage 2 {1e-5, 3e-5, 1e-4}, chosen after stage 1's best ID validation run; batch 128; comparisons were not particularly sensitive to learning rate (source: App. B.1, p. 48).
- LP-FT's stage-2 learning rate is lower than FT's because the optimum on the other datasets was smaller (source: App. B.1, p. 48).
- Epochs: 20 for CIFAR-10, Living-17, Entity-30; 50 for DomainNet and FMoW (smaller training sets); 10 total for ImageNet (source: App. B.1, pp. 47-48).
- Augmentation on ImageNet: LP and LP-FT used none (resize 224, center crop); FT used RandomResizedCrop and horizontal flip; FT without augmentation was worse ID and OOD (source: App. B.1, p. 48).
- The six learning rates swept on the non-ImageNet datasets are not listed in the main text (source: Sec. 4.1, p. 12; values not found in the pages read).
- LP step: on ImageNet the LP-FT stage 1 is a 5-epoch gradient-trained linear probe swept over lr {0.01, 0.03, 0.1}, and plain LP is also trained for 10 epochs with swept lr (source: App. B.1, p. 48); on the other datasets plain LP is l2-regularised logistic regression (Sec. 4.1, p. 12) and LP-FT's head is only the "linear probed solution" (Sec. 4.2, p. 12), so the probe type there is unspecified.
- Authors' code was not checked (source: not looked up).

## Limitations / open questions

- The theory covers a linear feature extractor; non-linear activations, per-layer learning rates and explicit regularisation are left open (Sec. 6, p. 15). Theorem 3.3 is a lower bound only; no upper bound is shown for imperfect features (p. 10).
- LP-FT is called a simple, principled method, not a state-of-the-art one (Sec. 1, p. 3); FT can win when features are poor or ID and OOD are close (C10).
- Experiments are image classification only; no sequential decision-making setting. Open question (reader's): does the ID-subspace argument carry over to a behaviour-cloning loss where the OOD game has different visuals?
- Open question (reader's): the paper has no schedule for unfreezing in stages beyond head then everything; the layerwise variants are mentioned as related work only (Sec. 1, p. 3).
- Proofs (App. A, pp. 21-46) and App. B.2 (target early stopping tables) were not read in detail; the main text states their results.

## Related

- related [[farebrother2020generalization]]: whole-network fine-tune beats re-learning later layers on Atari (Atari-only, RL); this paper gives a feature-distortion account of when fine-tuning helps or hurts.
- related [[lee2022multigame]]: pretrain-then-fine-tune on held-out Atari games; this paper's LP-FT is a recipe for the fine-tune step.
- related [[he2021masked]]: partial fine-tuning of top ViT blocks is another way to limit change to the encoder.
- related [[baker2022video]]: its KL to the pretrained policy is a different guard against forgetting during fine-tuning.
- related [[wang2026audiovisual]]: unfreezing everything at once diverged there; a staged unfreeze follows the same caution.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
