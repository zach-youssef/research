---
id: zhao2024expel
title: "ExpeL: LLM Agents Are Experiential Learners"
authors: [Andrew Zhao, Daniel Huang, Quentin Xu, Matthieu Lin, Yong-Jin Liu, Gao Huang]
year: 2024
venue: AAAI 2024 (arXiv v3 read)
url: https://arxiv.org/abs/2308.10144
arxiv: 2308.10144
doi:
pdf_sha256: 01e533d81fb4a5f91797c073a9b1929acbaa64da45a592b26563ca7d135024f3
tags: [llm-agents, experience-memory, insight-extraction, retrieval, in-context-learning, no-weight-updates, transfer, alfworld, hotpotqa, webshop]
area: llm-agents
area2:
status: read
read: 2026-11-28
---

# ExpeL: LLM Agents Are Experiential Learners

## TL;DR

An LLM agent gathers successes and failures on training tasks, distils them into a list of
natural-language insights (ADD/EDIT/UPVOTE/DOWNVOTE) and keeps successful trajectories for retrieval; no
weight updates. One attempt then beats ReAct on HotpotQA, ALFWorld, WebShop (39/59/41% vs 28/40/35%).

## Problem

Fine-tuning LLMs for decision-making is costly and can hurt generality, and API-only models
(GPT-4, Claude) have unavailable weights; prompting agents have no memory of what they have seen
(Sec. 1, p. 2). Reflexion improves within repeated attempts at one task but is stateless across
tasks and needs retries and feedback at test time (Sec. 1, p. 2, App. A.3, p. 13). ExpeL wants learning across
tasks, without parameter updates, from the agent's own experience.

## Method

Three stages (Sec. 4, pp. 3-5, Fig. 1, p. 3):
1. Experience gathering (Sec. 4.1, p. 4, Alg. 1, p. 6): for each training task, run ReAct with
   few-shot examples and past reflections; on failure, a self-reflection LLM writes a reflection
   appended to the context of the next retry, up to Z retries. Every trajectory, successful or
   failed, goes into the experience pool.
2. Insight extraction (Sec. 4.2, p. 4, Alg. 2, p. 6, Fig. 2, p. 5): an LLM (`gpt-4-0613`) sees
   either a failed/successful pair from the same task, or a chunk of L successes from different tasks,
   plus the current insight list. It outputs operations ADD, EDIT, UPVOTE or DOWNVOTE on the
   list. A new insight starts with importance 2; UPVOTE/EDIT raise it, DOWNVOTE lowers it, and it is
   removed at 0. At most 4 operations per call, one per existing rule, and rules must not mention
   specific trials.
3. Task inference (Sec. 4.3, p. 5, Alg. 3, p. 6, Fig. 3, p. 5): the full insight list is
   concatenated to the task prompt, and the top-k successful trajectories by task similarity (Faiss
   kNN, `all-mpnet-base-v2` embeddings, inner product) are added as few-shot examples. One attempt,
   no retries.
- Transfer (Sec. 4.4, pp. 5-6, Fig. 4, p. 7): insights from a source task are "fine-tuned" by
  prompting an LLM with the insights and the target task's fixed few-shot examples to write a concise
  rule paragraph for the target; no experience pool exists for the target, so fixed few-shot
  examples are used.
- Evaluation protocol (App. D.1, p. 14, Sec. 5.1, p. 7): four-fold validation, train on half of the
  tasks and evaluate on the other half and vice versa; results are mean and standard error over folds.
  HotpotQA uses 100 distractor-dev validation tasks, ALFWorld the 134 solvable tasks, WebShop the 100
  tasks of ReAct/Reflexion. Success rate is the metric (WebShop also mean reward).
- Models (App. D.5, p. 15, Table 4, p. 15): `gpt-3.5-turbo-0613` for all evaluation-stage agents and for Reflexion during experience gathering (`gpt-3.5-turbo-16k-0613` there when the context limit is exceeded),
  `gpt-4-0613` for insight extraction, temperature 0, greedy decoding.

## Assumptions

- A1: Observations are text and environments are deterministic; image observations are untested (Sec. 3, p. 2, Sec. 6, p. 10).
- A2: A training split of tasks from the evaluation distribution is available, with a success/failure signal and up to Z = 3 retries on training tasks (Sec. 4.1, p. 4, Table 4, p. 15).
- A3: Evaluation is a single attempt with no environment feedback or retries, unless Reflexion rounds are added (Sec. 4.3, p. 5, Sec. 5.5, p. 9).
- A4: The insight list and retrieved examples fit in the LLM's context window; no retrieval step for insights (Sec. 4.3, p. 5, Sec. 6, p. 10).
- A5: A strong closed-source LLM (`gpt-4-0613`) extracts the insights; `gpt-3.5-turbo-0613` acts (Sec. 5.6, p. 9, App. D.5, p. 15).
- A6: Retrieval is keyed on task-description similarity, so test tasks must resemble some successful training task (Sec. 4.3, p. 5, Sec. 5.6, p. 9).
- A7: Transfer assumes source and target tasks share common knowledge, and the target provides a few fixed few-shot examples (Sec. 4.4, p. 5).
- A8: Training tasks are ones the base agent sometimes solves, so the pool holds successes to compare against failures (reader's inference, Sec. 4.2, p. 4).

## Claims

- C1: With `gpt-3.5-turbo-0613` and one attempt per task, ExpeL scores 39% on HotpotQA, 59% on ALFWorld and 41% on WebShop, against ReAct's 28, 40 and 35 and Act's 29, 28 and 34 (Fig. 5 values; mean over four folds, standard errors shown) [A1, A2, A3, A4, A5, A6, A8] (Sec. 5.2, p. 7, Fig. 5, p. 8)
- C2: Using only one memory mode gives lower scores: insights-only 36%/50%/37% and retrieve-only 31%/55%/38% on HotpotQA/ALFWorld/WebShop; insights matter more on HotpotQA, retrieved trajectories more on ALFWorld, and the two are called synergistic [A1, A2, A3, A4, A5, A6, A8] (Sec. 5.2, p. 7, Fig. 5, p. 8)
- C3: A single-attempt ExpeL matches Reflexion's HotpotQA result at 3 retries (Reflexion 40% at R3 vs ExpeL 39%) and exceeds it on ALFWorld (Reflexion 54% at R3 vs ExpeL 59%), but stays below Reflexion on WebShop (ExpeL 41% vs Reflexion 48% at R3, read from Fig. 5) [A1, A2, A3, A4, A5, A6, A8] (Sec. 5.2, p. 7, Fig. 5, p. 8)
- C4: On ALFWorld, adding Reflexion retries on failed checkpoints lifts ExpeL from 59.0 (R0) to 60.4, 63.4 and 64.2% (R1-R3), vs ReAct+Reflexion 40.3, 47.8, 52.2, 54.4 and ExpeL retrieve-only 54.5, 57.5, 59.7, 60.4 [A1, A2, A4, A5, A6, A8] (Sec. 5.5, p. 9, Table 2, p. 9)
- C5: Experience matters: on HotpotQA an agent that extracts insights only from the few-shot examples (no gathered experience) scores 27%, no better than ReAct's 28%; gathering with ReAct only (no retries, fewer successes, no fail/success pairs) gives 35%; the full method 39% [A1, A2, A3, A4, A5, A6, A8] (Sec. 5.6, p. 9, Fig. 6, p. 9)
- C6: Insight extraction ablations on HotpotQA: ReAct 28.0; hand-crafted insights 32.0 (more effective than ReAct, less than LLM-generated); adding reflections to the extraction step 29.0 (hurts, perhaps through reflection hallucinations); `gpt-3.5-turbo` as insight extractor 32.0; full ExpeL 39.0 [A1, A2, A3, A4, A5, A6, A8] (Sec. 5.6, p. 9, Table 3, p. 10)
- C7: Retrieval ablation on ALFWorld: reason-similarity retrieval gets 48.5, random sampling 42.5, task-similarity (ExpeL) 59.0, against ReAct's 40.0 [A1, A2, A3, A4, A6, A8] (Sec. 5.6, p. 9, Table 3, p. 10)
- C8: Transfer HotpotQA to FEVER: Act 58 and ReAct 63; ExpeL transfer without target demonstrations 65 ± 1.7; ExpeL transfer with the fixed target few-shot examples used to adapt the insights 70 ± 0.7 [A1, A3, A4, A5, A7] (Sec. 5.4, p. 8, Table 1, p. 9)
- C9: Per ALFWorld task type (Table 5), ExpeL is above ReAct on put (83 vs 50), heat (43 vs 13), look (39 vs 0), puttwo (29 vs 0) and clean (74 vs 61), but below on cool (67 vs 71); the gradient-based imitation learning baseline scores 100 on cool and 74 on heat, above ExpeL, and the insights-only variant beats full ExpeL on clean (87 vs 74) and cool (76 vs 67) [A1, A2, A3, A4, A5, A6, A8] (App. J, p. 36, Table 5, p. 36)
- C10: ExpeL uses more tokens per trajectory: the averages are 4310 (HotpotQA), 2857 (ALFWorld) and 3291 (WebShop) against ReAct's 1320, 2051 and 2575, with similar step counts (e.g. ALFWorld actions 14.3 vs 14.8; invalid actions 2.32 vs 2.84) [A1, A3, A4] (App. J, p. 38, Table 6, p. 38)
- C11: By manual inspection of trajectories (qualitative, no counts), the authors report three behaviours they call emergent: re-examining observations and guessing instead of answering "Unknown" (HotpotQA), shifting priors on where items are (a pan on a stoveburner rather than a countertop in ALFWorld), and self-correcting after taking a wrong object; each is linked to a candidate insight [A1, A2, A5] (Sec. 5.3, p. 8, Fig. 16-19, pp. 23-26).
- C12: On the insight-extraction LLM, `gpt-4-0613` follows the operation format and avoids hallucinated insights better than `gpt-3.5-turbo-0613`, an empirical finding with no numbers other than Table 3's 39.0 vs 32.0 [A5] (Sec. 4.2, p. 4, Table 3, p. 10).
- C13: ExpeL needs no parameter updates, works with closed-source LLMs, uses less data than fine-tuning, and its memory is human-readable, so insights and trajectories can be inspected, edited or added to by a user (as argued, not tested) [A1, A4] (Sec. 4.5, p. 6, Sec. 6, p. 10).

## Implementation notes

- Hyperparameters (Table 4, p. 15): Z = 3 retries; temperature 0, greedy; L = 8 successes per extraction call (ALFWorld, HotpotQA), 4 (WebShop); max steps H = 7 (HotpotQA), 15 (WebShop), 20 (ALFWorld), 7 (FEVER); few-shot k = 6 (HotpotQA), 2 (WebShop), 2 (ALFWorld), 3 (FEVER); reflection few-shot 2 (source: App. E, p. 15).
- Max retries Z at training time, Faiss kNN with `all-mpnet-base-v2` (source: Sec. 4.3, p. 5, Table 4, p. 15).
- Importance count starts at 2; entries removed at 0 (source: Sec. 4.2, p. 4).
- Number of training tasks per fold: half of each task set, 50/67/50 by D.1's counts of 100/134/100 (source: App. D.1, p. 14; the split sizes are the reader's arithmetic).
- WebShop made deterministic: prices and constraints use the average of the original uniform range; items per page raised from 3 to 10 (source: App. D.3, p. 14).
- Acting and reflection prompts come from ReAct and Reflexion with minimal changes; the extraction prompt is in Fig. 2 (p. 5), the acting templates in Fig. 7-10 (pp. 16-17); WebShop got one extra few-shot example (source: App. D.2, p. 14, App. F, pp. 16-17).
- Compute: a desktop with one RTX 2080 Ti, API calls to OpenAI via Langchain, experiments run 2023-07-10 to 2023-08-10 (source: App. C, p. 14, App. D.5, p. 15).
- Code: https://github.com/LeapLabTHU/ExpeL (source: p. 1 footnote).

## Limitations / open questions

- Text observations only; vision-language models could extend it (Sec. 6, p. 10).
- Depends on closed-source API LLMs, which may be off-limits in some applications (Sec. 6, p. 10).
- The insight list must fit in the context window; a retrieval step for insights may be needed for lifelong learning (Sec. 6, p. 10).
- Prompting methods lack theoretical underpinnings, which could affect the policies' efficiency (Sec. 6, p. 10).
- Failure and weakness evidence: WebShop is below Reflexion's range (C3); cool and clean show insights hurting or not helping in some task types (C9); adding reflections to extraction hurt (C6).
- Open question: "learning" is measured on held-out tasks of the same distribution drawn from one half/other half of a small benchmark (50-67 tasks), with four folds; the standard errors are over folds, not seeds.
- Open question: wall-clock latency, dollar cost and API call counts are not reported; no latency or control-rate numbers; the policy LLM is called each step with a prompt of thousands of tokens (C10), so nothing is known about real-time use.
- Open question: the insight list is edited by an LLM comparing trajectories after the fact; it is not shown how it would be written online from a continuous game, or how well it transfers to games whose observations are not text.
- Open question: insights are rules for a single task family; the transfer experiment (C8) is one pair of closely related tasks (Wikipedia search) and gives a gain of 7 points over ReAct with the target demonstrations.

## Related

- uses [[shinn2023reflexion]]: Reflexion is the experience-gathering step and a baseline, and is also combined with ExpeL in Table 2 (Sec. 4.1, p. 4, Sec. 5.5, p. 9).
- related [[wang2025gametars]]: a game agent with text memory of thought summaries; ExpeL's memory is task rules and example trajectories written by an LLM, without weight updates.
- related [[simateam2024instructable]]: a language-conditioned game agent trained by BC; ExpeL adapts only through prompt text.
- related [[bulatov2022recurrent]]: learned memory tokens, a parametric contrast to ExpeL's text memory.
- related [[chevalier2023adapting]]: learned summary vectors compressing context, a contrast to text insights.
- related [[kim2024compressed]]: compressed KV memory, a contrast to explicit text.

## Experiments

<!-- kb:begin experiments -->
- [2026-11-29-memory-writer-bench](../../experiments/2026-11-29-memory-writer-bench/plan.md) (approved): tests C8
<!-- kb:end experiments -->
