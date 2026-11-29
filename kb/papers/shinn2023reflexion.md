---
id: shinn2023reflexion
title: "Reflexion: Language Agents with Verbal Reinforcement Learning"
authors: [Noah Shinn, Federico Cassano, Edward Berman, Ashwin Gopinath, Karthik Narasimhan, Shunyu Yao]
year: 2023
venue: NeurIPS 2023 (arXiv v4 read)
url: https://arxiv.org/abs/2303.11366
arxiv: 2303.11366
doi:
pdf_sha256: 6059b6f89fea9959bd3dab553fbb97756a3dfb1b15e3cbab2fbf3ab6664333bd
tags: [llm-agents, self-reflection, episodic-memory, in-context-learning, no-weight-updates, alfworld, hotpotqa, code-generation, verbal-feedback]
area: llm-agents
area2:
status: read
read: 2026-11-28
---

# Reflexion: Language Agents with Verbal Reinforcement Learning

## TL;DR

After a failed trial an LLM writes a verbal reflection from the trajectory and reward; the last 1-3
reflections sit in a text memory prepended to the next trial, with no weight updates. It beats
ReAct/CoT baselines on ALFWorld (130/134 in 12 trials), HotpotQA and HumanEval (91%), not WebShop.

## Problem

LLM agents that act in environments mostly learn only through in-context examples, since
RL with gradient descent needs many samples and costly fine-tuning (Sec. 1, p. 1). Sparse scalar
rewards also make credit assignment hard. The paper wants an agent that improves within a handful of
trials on the same task by converting reward signals into text it can reuse (Sec. 1, p. 2).

## Method

Three LLM roles plus memory (Sec. 3, pp. 3-5, Fig. 2, p. 4):
- Actor `M_a`: ReAct or CoT policy, conditioned on the observation and on `mem`.
- Evaluator `M_e`: scores a trajectory. Reasoning tasks use exact-match grading; decision-making
  uses hand-written heuristics or an LLM; programming uses self-generated unit tests.
- Self-reflection `M_sr`: an LLM that, given the sparse reward (e.g. fail), the trajectory and `mem`,
  writes a natural-language summary of what went wrong and what to do differently.
- Memory: the trajectory is short-term memory; the reflections are long-term memory, appended after
  each trial and capped at a maximum of Ω experiences, usually 1-3, for context limits (p. 5).
- Loop (Alg. 1, p. 4): run a trial, evaluate, reflect, append to `mem`, repeat until the Evaluator
  passes or the trial limit is reached. The policy is `θ = {M_a, mem}`: the "learning" lives in `mem`.

Task setups (Sec. 4, pp. 5-8):
- ALFWorld (134 text environments, six task types), ReAct actor with GPT-3 and two few-shot
  trajectories. Self-evaluation is an LLM binary classifier or a heuristic: reflect if the same
  action gets the same response for more than 3 cycles, or after more than 30 actions. Memory is
  truncated to the last 3 reflections (Sec. 4.1, p. 5).
- HotpotQA: CoT with ground-truth context (CoT (GT)), CoT, and ReAct with a Wikipedia API;
  exact-match binary signal, memory of 3 experiences (Sec. 4.2, p. 6).
- Programming: MBPP, HumanEval, Rust via MultiPL-E, and the new LeetcodeHardGym (40 hard Leetcode
  questions released after GPT-4's pre-training cutoff of 2022-10-08). Up to 6 CoT-generated unit
  tests filtered by AST validity; memory limit 1 experience (Sec. 4.3, p. 7).
- Appendix B shows an ALFWorld reflection that reorders the plan (look for the desklamp first)
  and succeeds on trial 2 (Fig. 5, p. 13); Appendix C gives the programming prompt format (p. 15).

## Assumptions

- A1: The same task can be reset and retried several times, and the agent learns from its earlier attempts at that task (Alg. 1, p. 4, Sec. 4.1-4.2, pp. 5-6).
- A2: Each trial ends with an evaluation signal: a binary environment result, a heuristic, or self-written unit tests (Sec. 3, p. 4, Sec. 4, pp. 5-7).
- A3: Observations and actions are text (ALFWorld text game, Wikipedia API, code) (reader's inference, Sec. 4, pp. 5-7).
- A4: The LLM is strong: self-correction is described as an emergent quality of larger models (App. A, p. 12).
- A5: The memory of reflections fits the prompt: at most 1-3 experiences are kept (Sec. 3, p. 5).
- A6: The environment shows enough of the permissible actions or search space for a reflection to point at a better action; WebShop-like tasks needing diverse exploration are where this failed (App. B.1, p. 14).
- A7: For code, the self-generated tests are a good enough proxy for hidden tests; false positives end trials early (Sec. 4.3, p. 8).
- A8: The reflections are only evaluated on the task they were written for, not on held-out tasks (reader's inference, Sec. 4, pp. 5-8).

## Claims

- C1: On ALFWorld, ReAct + Reflexion with the heuristic evaluator completes 130 of 134 tasks over 12 consecutive trials, while ReAct-only plateaus between trials 6 and 7; the intro states an absolute +22% over baseline in 12 iterative steps [A1, A2, A3, A4, A5, A8] (Sec. 4.1, p. 5, Fig. 3a, p. 6)
- C2: In ALFWorld the ReAct-only agent converges at a 22% hallucination rate with no sign of recovery, while Reflexion removes most hallucination failures and nearly all inefficient-planning failures over trials [A1, A2, A3, A5, A8] (Sec. 4.1, p. 6, Fig. 3b, p. 6)
- C3: Both self-evaluation variants (LLM classification, hand-written heuristic) lift ALFWorld success to a near-perfect level over trials; in Fig. 3a the heuristic variant ends slightly higher than the GPT variant (about 0.97 vs 0.94, read off the chart) [A1, A2, A3, A4, A5, A8] (Sec. 4.1, p. 5, Fig. 3a, p. 6)
- C4: On HotpotQA, Reflexion beats all baselines over several trials; ReAct-only, CoT-only and CoT (GT)-only do not improve across trials when sampled at temperature 0.7; the intro states Reflexion improves HotpotQA by 20% over strong baselines (and HumanEval by up to 11%, see C7). Reflexion runs retry a failed task until 3 consecutive failed attempts [A1, A2, A3, A5, A8] (Sec. 1, p. 2, Sec. 4.2, p. 6, Fig. 4a, Fig. 4b, p. 7)
- C5: Even with the ground-truth context supplied (CoT (GT)), the agent cannot infer the correct answer for 39% of HotpotQA questions; Reflexion, without access to the ground-truth answer, corrects mistakes and raises accuracy by 14 points absolute: CoT (GT)-only stays near 0.61 and CoT (GT) + Reflexion reaches about 0.75 on the 100 questions (read off the chart) [A1, A2, A3, A4, A5, A8] (Sec. 4.2, p. 6, Fig. 4b, p. 7)
- C6: In a HotpotQA ablation on CoT (GT), adding the full self-reflection step gives an 8% absolute gain over episodic memory alone (the latest trajectory without a reflection), supporting reflection over plain retry-with-history [A1, A2, A3, A5, A8] (Sec. 4.2, p. 7, Fig. 4c, p. 7)
- C7: With GPT-4, Reflexion reaches pass@1 of 91.0 on HumanEval Python (previous GPT-4 SOTA 80.1), 68.0 on HumanEval Rust (60.0), 75.4 on MBPP Rust (70.9) and 15.0 on LeetcodeHardGym (7.5), but 77.1 on MBPP Python, below the 80.1 baseline [A1, A2, A3, A4, A5, A7, A8] (Sec. 4.3, p. 7, Table 1, p. 7, Table 2, p. 8)
- C8: The MBPP Python deficit is attributed to false positives of the self-generated tests: P(solution fails | tests pass) is 16.3% on MBPP Python vs 1.4% on HumanEval Python [A2, A3, A7] (Sec. 4.3, p. 8, Table 2, p. 8)
- C9: On the 50 hardest HumanEval Rust problems with GPT-4, dropping test generation gives 0.52 (below the 0.60 base model), dropping the verbal self-reflection step gives 0.60 (no gain over base), and the full method gives 0.68 [A1, A2, A3, A4, A5, A7, A8] (Sec. 4.3, p. 8, Table 3, p. 8)
- C10: On WebShop (100 requests, two-shot ReAct + Reflexion) there is no significant improvement after 4 trials (success about 0.33 to 0.35 vs 0.33 to 0.34 for ReAct), and the self-reflections were not helpful or intuitive; the authors say Reflexion needs more diverse and creative behaviour here than it can generate [A1, A2, A3, A5, A6, A8] (App. B.1, p. 14, Fig. 6, p. 14)
- C11: Self-correction ability is emergent in stronger models: with starchat-beta on HumanEval Python, Reflexion matches baseline (0.26 vs 0.26, 8 trials), while on 100 HotpotQA questions Reflexion improves CoT (GT) and ReAct for text-davinci-003, gpt-3.5-turbo and gpt-4 (e.g. ReAct+gpt-4 0.39 to 0.51) [A1, A2, A3, A4, A5, A8] (App. A, p. 12, Table 4, p. 12, Table 5, p. 12)
- C12: Reflexion needs no fine-tuning and no weight updates; the learned state is a text memory of at most 1-3 reflections, which the authors present as an explicit, interpretable episodic memory [A5] (Sec. 1, p. 2, Sec. 3, p. 5)

## Implementation notes

- Reflection and evaluation prompts for the three task families are in the appendices and the authors' repository; only the programming instruction format is printed (source: App. C, pp. 15-16; the repository is https://github.com/noahshinn024/reflexion, commit not pinned).
- The ALFWorld actor uses the ReAct few-shot trajectories of Yao et al. (source: Sec. 4.1, p. 5); the LLM for the ALFWorld runs is stated as GPT-3 (source: Sec. 4.1, p. 5). Which model produced the HotpotQA headline curves is not stated in the text; Table 5 gives several (source: assumption).
- Trial limits: ALFWorld 12 trials (text), HotpotQA up to 3 consecutive failed attempts; programming trial count not stated in the main text (source: Sec. 4.1-4.2, pp. 5-6).
- Unit-test generation: CoT prompting, AST filter, at most 6 tests (source: Sec. 4.3, p. 7).

## Limitations / open questions

- Reflexion is a policy-optimisation method in language and can stall in local minima; long-term memory is a sliding window of fixed capacity; the authors suggest vector databases or SQL (Sec. 5, p. 9).
- No formal guarantee of success; it depends on the LLM's self-evaluation (Sec. 1, p. 2).
- Code: test-driven evaluation struggles with non-deterministic, impure, hardware-dependent or concurrent functions (Sec. 5, p. 9).
- WebShop failure (C10) and the weak-model result (C11) bound where the method applies (App. A-B, pp. 12, 14).
- Open question: all learning is within repeated attempts at the same task instance; nothing here tests whether the reflections transfer to other tasks (see [[zhao2024expel]], which does).
- Open question: Fig. 3a plots trials 0-10 (11 points) while the text says 12; the 130/134 figure is from the text only.
- Open question: the paper reports no wall-clock time, cost, tokens per trial or latency anywhere (pp. 1-19).
- Open question: the reflection step runs between trials, with the trial running at LLM speed; the paper gives no per-step latency, so nothing is known about acting at a real-time control rate.

## Related

- related [[zhao2024expel]]: ExpeL builds on Reflexion as its experience-gathering step and adds cross-task insights.
- related [[wang2025gametars]]: a game agent whose long-term memory is also text (thought summaries); Reflexion's memory is written by an LLM from outcomes rather than learned.
- related [[simateam2024instructable]]: a language-conditioned game agent that adapts through its weights and a Transformer-XL memory, where Reflexion adapts through text only.
- related [[bulatov2022recurrent]]: latent memory tokens trained by BPTT, a parametric contrast to Reflexion's text memory.
- related [[chevalier2023adapting]]: compresses context into learned vectors, contrasted with reflections as text.
- related [[kim2024compressed]]: compressed key/value memory, a contrast to explicit textual memory.

## Experiments

<!-- kb:begin experiments -->
- [2026-11-29-memory-writer-bench](../../experiments/2026-11-29-memory-writer-bench/plan.md) (approved): tests C1, C6
<!-- kb:end experiments -->
