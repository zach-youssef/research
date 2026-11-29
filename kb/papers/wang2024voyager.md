---
id: wang2024voyager
title: "Voyager: An Open-Ended Embodied Agent with Large Language Models"
authors: [Guanzhi Wang, Yuqi Xie, Yunfan Jiang, Ajay Mandlekar, Chaowei Xiao, Yuke Zhu, Linxi Fan, Anima Anandkumar]
year: 2024
venue: TMLR 2024 journal article (read as arXiv v2, 2023-10-19)
url: https://arxiv.org/abs/2305.16291
arxiv: 2305.16291
doi:
pdf_sha256: 769a4e33ddeeb73870849232eece49afe882c2d146362e33917ccb432ba0efb8
tags: [llm-agent, minecraft, skill-library, lifelong-learning, code-as-action, automatic-curriculum, no-gradient, long-term-memory]
area: llm-agents
area2:
status: read
read: 2026-11-28
---

# Voyager: An Open-Ended Embodied Agent with Large Language Models

## TL;DR

A GPT-4 Minecraft agent with no weight updates: an LLM curriculum proposes tasks, GPT-4 writes code skills
refined by execution feedback and a GPT-4 critic, and verified skills enter an embedding-indexed library.
Finds 3.3x more items than baselines in 160 iterations; the library solves unseen tasks in a new world.

## Problem

LLM agents (ReAct, Reflexion, AutoGPT) are not lifelong learners: they do not accumulate, update
and transfer knowledge over long horizons (Sec. 1, p. 2). Minecraft has no fixed goal, so the agent
must propose its own tasks, keep mastered skills for reuse and keep exploring (Sec. 1, p. 2).
RL and imitation on primitive actions are hard to explore, interpret and generalise with (Sec. 1, p. 2).

## Method

Three modules plus a loop (Fig. 2, p. 2; Pseudocode 1, App. A.1, p. 19):
- **Automatic curriculum** (Sec. 2.1, pp. 3-4): GPT-4 is prompted with the goal "discover as many
  diverse things as possible", the agent state (inventory, equipment, nearby blocks and entities
  within 32 blocks, biome, time, health, hunger, position), completed and failed tasks, and
  GPT-3.5 self-asked question-answer context (optionally from the Minecraft wiki) (App. A.3.1-A.3.2, p. 20).
  Information is added to the prompt on a warm-up schedule by number of completed tasks (Table A.1, p. 21).
- **Skill library** (Sec. 2.2, p. 4): each skill is executable JavaScript (Mineflayer API plus
  the authors' control primitives such as `mineBlock`, `craftItem`, `smeltItem`, `killMob`,
  `exploreUntil`; App. A.4.1, pp. 24-25). Key = embedding (text-embedding-ada-002) of a
  GPT-3.5-written description of the program, value = the program (Fig. 4, p. 4). Retrieval: GPT-3.5
  writes a general suggestion for the task, it is combined with environment feedback, and the top-5 skills
  by similarity go into the code-generation prompt (Fig. 4, p. 4).
- **Iterative prompting** (Sec. 2.3, pp. 5-6): run the generated code, feed back (1) `bot.chat()`
  environment feedback, (2) interpreter errors, (3) a critique from a separate GPT-4 self-verifier
  that judges success from state and task. Repeat until the verifier passes, then add the skill;
  after 4 code-generation rounds without success, ask the curriculum for another task and record the failure
  (Sec. 2.3, p. 6; Pseudocode 1, p. 19).
- Calls use one system plus one user message per response, not multi-turn chat (App. A.2, p. 20).
- Experiments: gpt-4-0314 for curriculum, code and verification, gpt-3.5-turbo-0301 for the
  question and description tasks, temperature 0 except curriculum 0.1; MineDojo plus Mineflayer
  (Sec. 3.1, p. 6).

## Assumptions

- A1: Observations are text (inventory, nearby blocks and entities, chat-log feedback), not pixels,
  and the agent acts through a high-level Mineflayer code API that provides pathfinding and control
  (Sec. 3.2, p. 6, App. B.1, p. 38).
- A2: Minecraft is already well represented in the LLM's pretraining; the wiki is optional because GPT-3.5 knows the game
  (App. A.3.2, p. 20).
- A3: Tasks are checkable by a GPT-4 critic from the text state; there is no hand-written success checker
  (Sec. 2.3, p. 5).
- A4: Performance is measured in prompting iterations (LLM calls), not wall-clock time or game
  steps; results are over 3 trials (Table 1, p. 7).
- A5: GPT-4 is used for code generation (Sec. 3.1, p. 6).

## Claims

- C1: Over 160 prompting iterations Voyager obtains 63 unique items, 3.3x more than the baselines
  (ReAct, Reflexion, AutoGPT), 3 trials [A1, A2, A3, A4, A5] (Sec. 3.3, Fig. 1, p. 1, p. 7).
- C2: Tech-tree milestones (mean iterations over 3 trials): wooden 6 +/- 2 (3/3), stone 11 +/- 2 (3/3),
  iron 21 +/- 7 (3/3), diamond 102 (1/3). ReAct and Reflexion reach none (0/3), AutoGPT
  reaches wooden, stone and iron (92, 94, 135 iterations) but no diamond; the paper reports 15.3x, 8.5x and 6.4x
  faster for wooden, stone and iron [A1, A2, A3, A4, A5] (Table 1, p. 7, Sec. 3.3, p. 7).
- C3: Without the skill library the agent plateaus later in exploration, ending at about 36 items (read off Fig. 9) vs 63, and
  reaches iron in 3/3 trials (29 +/- 11 iterations) but diamond in 0/3 [A1, A2, A3, A4, A5] (Fig. 9, p. 9, Sec. 3.4, p. 8, Table 1, p. 7).
- C4: Zero-shot generalisation: after clearing the inventory and starting a new world, Voyager solves
  all four unseen tasks within 50 iterations in 3/3 trials (diamond pickaxe 19 +/- 3, golden sword
  18 +/- 7, lava bucket 21 +/- 5, compass 18 +/- 2); ReAct, Reflexion and AutoGPT solve none (0/3 on all four), and without a skill library Voyager takes 30 +/- 9, 27 +/- 9, 26 +/- 3 on three and 36 (2/3) on diamond pickaxe
  [A1, A2, A3, A4, A5] (Table 2, p. 8).
- C5: Giving AutoGPT Voyager's learned skill library lets it solve diamond pickaxe 1/3, golden sword 1/3
  and compass 2/3 (lava bucket 0/3), versus 0/3 on all four without it, so the library is a
  plug-in asset [A1, A2, A3, A4, A5] (Table 2, p. 8, Sec. 3.3, p. 8).
- C6: Ablations of discovered item count: random curriculum drops it by 93%; removing self-verification by
  73% (the most important feedback type); GPT-3.5 instead of GPT-4 for code gives 5.7x fewer items; removing
  environment feedback or execution errors also lowers it markedly (Fig. 9) [A1, A2, A3, A4, A5] (Sec. 3.4, pp. 8-9, Fig. 9, p. 9).
- C7: A manually designed diamond-oriented curriculum falls short of the automatic one (Fig. 9, dashed
  curve ending near 18 items) [A1, A2, A3, A4, A5] (Sec. 3.4, p. 8, Fig. 9, p. 9).
- C8: Skill retrieval accuracy over 309 samples is top-1 80.2 +/- 3.0 and top-5 96.5 +/- 0.3 % [A1]
  (App. B.4.4, Table A.4, p. 42).
- C9: Performance with gpt-4-0613 is roughly the same as with gpt-4-0314, per the paper's Fig. A.4 [A1, A4]
  (App. B.4.5, p. 42).
- C10: Map traversal is 2.3x longer than baselines, over diverse terrains [A1, A2, A3, A4, A5] (Sec. 3.3, Fig. 7, p. 7).
- C11: Failures the paper reports: the agent can get stuck on a skill, the verifier can misjudge (e.g. does not
  recognise spider string as success), the curriculum proposes impossible tasks (copper sword), and GPT-4
  hallucinates items (cobblestone as fuel) and API calls absent from the primitives, causing execution
  errors [A1, A2, A3, A5] (Sec. 4, p. 10).
- C12: GPT-4 costs 15x GPT-3.5 and the paper says the quality of GPT-4 code is required;
  Voyager takes no pixel input, so 3D structures such as a Nether portal and house need human feedback as
  critic or curriculum (Fig. 10) [A1, A5] (Sec. 4, p. 10, Sec. 3.5, p. 9).
- C13: The system is gradient-free, with no demos or rewards, in the paper's system comparison against VPT,
  DreamerV3, DECKARD, DEPS and Plan4MC [A1] (Table A.2, p. 38, App. A.6, p. 37).

## Implementation notes

- Control primitive list and Mineflayer APIs, and the prompt text for curriculum, question-asking,
  question-answering, code, and critic (source: App. A.3.4-A.5.2, pp. 21-37).
- `bot.chat()` calls are inserted into Mineflayer functions for feedback; try-catch and condition checks
  added; on death the bot respawns near the nearest ground keeping its inventory; crafting table and
  furnace are recycled after each program (source: App. B.1, p. 38).
- Baseline loops: ReAct and Reflexion do one round of generation then three of refinement, repeated;
  AutoGPT replans after three consecutive subgoals with no new item (source: App. B.2, p. 38).
- The skill-library update when a name collides, and the vector store, aren't described in the paper
  (source: assumption; the authors' code at https://voyager.minedojo.org was not read).
- Wall-clock time per iteration, token counts and dollar cost are not reported in the pages read (source: assumption).
- The description-writing prompt and top-k=5 retrieval are stated; the similarity metric is not
  (source: assumption, cosine as in [[tan2025cradle]], App. A, p. 22, which says it follows Voyager).

## Limitations / open questions

- Admitted: GPT-4 cost, inaccuracies and hallucinations (Sec. 4, p. 10); text-only GPT-4, so no visual
  perception (Sec. 3.5, p. 9).
- The authors do not compare with pixel-based Minecraft agents because the controller is a high-level API
  (Sec. 3.2, p. 6).
- Only 3 trials per method and one game; tasks in Table 2 are unseen but share Minecraft's tech tree
  with the library's contents.
- Open question: latency. Each iteration blocks on up to four GPT-4 calls; control rate is whatever the
  Mineflayer API does, so nothing here supports a 60 fps loop; it could only act as a slow planner.
- Open question: the skill library holds code over a rich API. For pixel-only shmups, what the stored
  skill would be (a parameterised reflex, a prompt, a note) is not answered here.
- Open question: how much of the transfer is Minecraft prior knowledge in the LLM (A2) rather than the library.

## Related

- related [[simateam2024instructable]]: language-conditioned multi-game agent trained by behaviour cloning, in contrast to Voyager's training-free approach.
- related [[baker2022video]]: VPT, the pixel-to-keyboard Minecraft agent that Voyager says it is orthogonal to (Sec. 3.2, p. 6).
- related [[wang2025gametars]]: a trained generalist agent with long-term memory; compare memory held in context vs weights.
- related [[chevalier2023adapting]]: compresses context into learned vectors, versus Voyager's explicit text and code memory.
- related [[kim2024compressed]]: compressed context memory, another way to keep long-lived memory without a database of programs.
- related [[reed2022generalist]]: weights-based generalist as the opposite of in-context lifelong learning.

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
