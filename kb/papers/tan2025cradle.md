---
id: tan2025cradle
title: "Cradle: Empowering Foundation Agents Towards General Computer Control"
authors: [Weihao Tan, Wentao Zhang, Xinrun Xu, Haochong Xia, Ziluo Ding, Boyu Li, Bohan Zhou, Junpeng Yue, Jiechuan Jiang, Yewen Li, Ruyi An, Molei Qin, Chuqiao Zong, Longtao Zheng, Yujie Wu, Xiaoqiang Chai, Yifei Bi, Tianbao Xie, Pengjie Gu, Xiyun Li, Ceyao Zhang, Long Tian, Chaojie Wang, Xinrun Wang, Börje F. Karlsson, Bo An, Shuicheng Yan, Zongqing Lu]
year: 2025
venue: ICML 2025 conference paper (PMLR 267; read as arXiv v3, 2024-07-02)
url: https://arxiv.org/abs/2403.03186
arxiv: 2403.03186
doi:
pdf_sha256: c397d96784867e3e8d5321bff5094c3224df8eca282ed5ba8790a6923d03cc97
tags: [llm-agent, vlm-agent, video-games, skill-library, episodic-memory, procedural-memory, keyboard-mouse, no-gradient, gpt-4o, osworld]
area: llm-agents
area2: game-agents
status: read
read: 2026-11-28
---

# Cradle: Empowering Foundation Agents Towards General Computer Control

## TL;DR

GPT-4o framework that plays games and runs software from screenshots, keyboard and mouse out, no weight
updates: six modules with a code-skill store and a recurrent text summary. Completes RDR2 tasks, Stardew,
Cities, Dealer's Life, OSWorld 7.81% vs 5.03%; slow (pauses the game), human-judged, with per-game scaffolding.

## Problem

Foundation agents struggle to generalise across environments because each has hand-built observation
and action spaces, often through game APIs (p. 1, Sec. 1, pp. 1-2). The paper poses General Computer Control (GCC):
screens (and audio) in, keyboard and mouse out, for any software, with long-horizon reasoning, precise timed control, memory
and self-improvement (Sec. 1, p. 2). Prior web or mobile agents use DOM or accessibility APIs and static pages, and
ignore press duration and mouse speed that games need (Sec. 2.2, p. 5).

## Method

Loop (Fig. 4, p. 6; Sec. 3, pp. 5-8; App. A, pp. 21-23):
- **I/O**: input is a video clip of the last action's execution, recorded at 2 fps; output is Python
  `io_env` calls: key press/hold/release/combo, text type, mouse click/move/hold/scroll with durations, speed,
  sync or async (Table 7, p. 21). Backbone is gpt-4o-2024-05-13, temperature 0 (App. A, p. 21).
- **Information gathering**: GPT-4o OCR and visual description of key frames, plus tools (template matching,
  Grounding DINO, SAM) and visual prompting (axes, colour bands, 3x5 grid coordinates in Stardew) (Sec. 3.1, p. 6;
  App. A, p. 23; App. C.3, p. 36).
- **Self-reflection**: judges whether the last action succeeded and the task finished, and why not, from key
  screenshots (Sec. 3.3, pp. 7-8).
- **Task inference**: picks the current task, whether to continue or switch (Sec. 3.3, p. 8).
- **Skill curation**: GPT-4o writes code skills with docstrings from in-game tutorials, manuals or
  self-exploration (Fig. 5, p. 6); the store checks validity, docstring format and name clash, then persists (App. A, p. 23).
- **Action planning**: from the top-K retrieved skills GPT-4o picks and parameterises one; in RDR2 only the first
  proposed action is executed because later ones hallucinate (App. B.3, p. 28). Stardew and software allow two (App. C.3, p. 37; App. F, p. 60).
- **Memory** (Sec. 3.2, p. 7; App. A, pp. 22-23): procedural memory holds skill code with ada-002 embeddings, retrieved by cosine
  similarity of the task embedding to skill documentation, then GPT-4o chooses among the top K. Episodic memory = short-term (last k=5
  interactions with screenshots and module outputs) + a long-term text summary rewritten recurrently by GPT-4o with a sentence limit.
- **Game pause**: real-time games are paused while the model thinks (esc in RDR2, window defocus in
  Stardew; Cities pauses once) (App. B.3, p. 29; App. C.3, p. 38; App. E, p. 47).
- **Evaluation**: human judgement of success for games and apps, five runs per task, step caps (RDR2 500, Stardew 100,
  Cities 1000, apps 30); OSWorld uses its scripts (Sec. 4.1, p. 8; captions of Fig. 7-11, pp. 9-11).

## Assumptions

- A1: The backbone is GPT-4o (gpt-4o-2024-05-13), used as the sole reasoner with no fine-tuning, the paper reports
  Claude 3 Opus is worse (Sec. 3, p. 5, Table 6, p. 12).
- A2: Game time is paused or effectively frozen while the model responds, except short pause animations (Sec. 4.1, p. 8, App. B.3, p. 29).
- A3: Success is judged by humans (except OSWorld), with 5 runs per task, not automatic checkers (Sec. 4.1, p. 8).
- A4: Per-environment scaffolding is allowed: pre-defined basic and composite skills, tool choices, prompts and visual
  prompting differ by game (App. B.3, pp. 28-29, App. C.3, pp. 36-37, App. F, p. 60, App. H, p. 68).
- A5: Environments show on-screen guidance (tutorial prompts, manuals, error messages) that the agent can read
  to write skills (Sec. 3.1, p. 6, App. B.3, p. 28).
- A6: Each model call issues only one or a few actions (App. B.3, p. 28, App. C.3, p. 37).

## Claims

- C1: Cradle completes the first two RDR2 storyline missions, split into 13 tasks (about 40 minutes of play for a novice), with
  per-task success over 5 runs from 100% (Follow Dutch, Go to Town, Go to Barn, Return to Camp) down to 20% (Protect Dutch,
  Search for Supplies, Search John, Search Barn), and 40% on the open-ended Buy Supply task [A1, A2, A3, A4, A5, A6] (Sec. 4.2, Fig. 7, p. 9,
  Sec. 1, p. 2, Sec. 4.1, p. 8).
- C2: RDR2 ablation, successes out of 5 (mean steps): Cradle (GPT-4o) Follow Dutch 5/5 (13 +/- 3), Follow Micah 5/5 (33 +/- 3), Hitch Horse
  4/5 (26 +/- 5), Protect Dutch 1/5, Search for Supplies 1/5, Stardew Cultivation 4/5 (24 +/- 4). A ReAct-like variant gets 5/5 and
  1/5 on the two Follow tasks and N/A (all five fail) on the rest, a Reflexion-like one 5/5 and 2/5, a Voyager-like one (screenshot turned to text first)
  3/5 on Follow Dutch and nothing else, and Cradle with Claude 3 Opus 5/5 and 4/5 on the Follow tasks and nothing else [A1, A2, A3, A4, A5, A6]
  (Table 6, p. 12, Sec. 4.3, p. 11).
- C3: Task inference and episodic summarisation matter in Stardew Cultivation: variants without them sprout the parsnip but fail to
  harvest because they do not recognise the mature plant or record the watering days; the paper attributes the Voyager-like variant's
  failure to the lack of vision [A1, A2, A3, A4, A6] (Sec. 4.3, Table 5, p. 11).
- C4: Stardew Valley (100 steps): Farm Clearup clears 14.8 +/- 5.0 grids, Cultivation succeeds 4/5, Shopping 1/5. GPT-4o has trouble locating
  objects near the player in this 2D game, which needs exact tile alignment [A1, A2, A3, A4, A6] (Sec. 4.2, Table 1, p. 9, App. C.2, p. 35).
- C5: Dealer's Life 2, weekly shop task: 93.6 +/- 6.9% turnover, 1.95 +/- 0.43 haggling rounds, item profit rate 37.8 +/- 19.1%, total profit +39.6 +/- 27.3%
  (peak +87.4% in one run) [A1, A3, A4] (Sec. 4.2, Table 2, p. 9).
- C6: Cities: Skylines (1000 steps or budget): closed-loop roads 4/5, sufficient water 1/5, electricity 5/5, zones >= 90% of area 4/5,
  maximal population 450 +/- 224; with human fixes (within three unit operations) 850 +/- 142 (over 1100 in one shown case). Most common failure
  is unconnected water pipes [A1, A2, A3, A4] (Sec. 4.2, Table 3, Fig. 10, p. 10).
- C7: Software tasks (30 steps, 5 runs): per-application success Chrome 88%, Outlook 60%, CapCut 56%, Meitu 44%, Feishu 56%; the agent takes
  1.6-2.3x the expected human steps (efficiency 44-64%); failures are mostly wrong UI element recognition, e.g. missing the Save button, and
  non-standard UIs (CapCut, Meitu, Feishu) are worse [A1, A3, A4] (Fig. 11, p. 11, Table 15, p. 57, Sec. 4.2, p. 10).
- C8: OSWorld (369 tasks, one run): Cradle 7.81% overall vs GPT-4o 5.03% and GPT-4o+SoM 4.59%; professional 20.41% vs 4.08% / 2.04%; OS 16.67% vs 8.33% / 20.83%;
  office equal at 3.58%; workflow 5.48 vs 5.58 / 3.60; daily 6.55 vs 6.07 / 3.99. The paper credits information gathering and self-reflection; it uses no API-derived grounding labels, only SAM-based tagging [A1] (Table 4, p. 11, App. G.6, p. 66).
- C9: Real-time handling is poor: the model's response latency (the interval between two actions can reach one minute) forces game
  pausing, the 0.5 s pause or unpause animation lets the world move, which makes combat and other time-sensitive tasks harder (Protect Dutch 20%, even with Grounding DINO). To get sub-second actions the authors give the model a pre-defined `fight()` that
  wraps multi-action punching. [A1, A2] (App. B.3, p. 29, App. B.2, p. 24, Sec. 4.2, p. 9).
- C10: The paper pre-defines skills: RDR2 starts with `turn`, `move_forward`, `shoot`, `select_item_at`
  and composites `turn_and_move_forward`, `follow`, `navigate_path`, `fight` (the follow composite defaults to 20 iterations; longer helps Follow tasks but hurts Search John);
  Stardew has pre-defined atomic and composite skills (`go_through_door`, `buy_item`, ...); software gets per-application shortcuts [A4]
  (App. B.3, pp. 28-29, App. C.3, p. 37, App. F, p. 60).
- C11: Learned skills come mostly from reading on-screen instructions ("hold [TAB] to view your stored weapons"), generated as code with docstrings; the docstring
  quality determines retrieval, and curation can regenerate a skill whose key or button was misread [A5] (Fig. 5, p. 6, Fig. 18, p. 31, App. B.4.2, p. 29).
- C12: Short-term memory is limited to the last k=5 interactions because a longer memory length causes hallucinations; GPT-4o and GPT-4V also confuse past and
  present when given many history screenshots, so long-term memory is a compressed text summary [A1] (App. A, p. 22, App. B.5, p. 35).
- C13: GPT-4o's perception limits need external aids: icons of keys and mouse buttons are not reliably read (worked around
  by template matching; GPT-4o is better than GPT-4V at spatial perception but still needs bounding boxes), mini-map arrows direction is unreliable, and few-shot examples did not generalise [A1] (App. B.5, pp. 32-35, Fig. 20, Fig. 21).
- C14: Execution-feedback problems in games without APIs: no grounding feedback (action silently fails, e.g. press too short for 'open cabinet'), imprecise timing in
  IO calls, the same key meaning different things in different states, and interference mid-action [A1] (App. B.4.3, pp. 31-32, Fig. 19, p. 32).
- C15: Cradle works through one interface (screenshots, keyboard and mouse) on 4 games, 5 applications and OSWorld, with the same module structure and different prompts and tools [A4]
  (p. 1, Sec. 4, pp. 8-12).

## Implementation notes

- Embeddings: text-embedding-ada-002 for skills and tasks, cosine similarity, top K (source: App. A, p. 22).
- The value of K is not stated in the pages read (source: assumption, a gap).
- Short-term memory k = 5 (source: App. A, p. 22). The sentence limit of the summary is not given (source: assumption).
- Observation video at 2 fps; Stardew self-reflection uses only the first and last frame to save tokens (source: App. A, p. 21; App. C.3, p. 36). Software and RDR2 prompts at pp. 68-145 give per-module prompts and customisations (source: App. H, p. 68; code at https://github.com/BAAI-Agents/Cradle, not read).
- Input control: PyDirectInput and PyAutoGUI for keys, AutoHotkey and ctypes for mouse, because PyAutoGUI alone fails on DirectX games; macOS via AppleScript window switching (source: App. A, pp. 21-22).
- Machines: Windows 10; RDR2 on RTX 3060 and 4090 machines, a slight gain on the 4090 for stability (source: Sec. 4.1, p. 8).
- Per-step wall time, token counts and dollar cost per step are not reported in the pages read (source: assumption); the paper only says frequent LMM calls mean high cost and long delays (Sec. 5, p. 12).
- Success criteria per task are given in the appendices' task tables (Tables 8-9, pp. 24-25) (source: App. B.2, p. 24).

## Limitations / open questions

- Admitted: poor out-of-distribution icon and stylised-world recognition (Stardew); no audio; most modules call the LMM explicitly, so cost and delay are high; no training
  (no RL or demonstrations); only a few tasks (Sec. 5, p. 12).
- Reader's note: the skill library is not learned from scratch in the games reported (C10), and the open-ended mission starts with all necessary skills (App. B.3, p. 29).
- Reader's note: evaluation is by human judgement with five runs per task, so success rates carry wide uncertainty (e.g. Dealer's Life total profit 39.6 +/- 27.3).
- Open question: how much of the generality is the agent and how much per-game scaffolding (A4); the paper has no run without it.
- Open question: whether the learned skills persist across sessions or games: Stardew and RDR2 skills are written for each game, and the paper shows no cross-game reuse of the library.
- Open question: Table 6 baselines are the authors' "like" re-implementations, not the original systems.
- Open question: for a 60 fps shmup, none of this loop is in the control path; its minute-scale latency fits only a slow planner or memory writer.

## Related

- uses [[wang2024voyager]]: ada-002 skill embeddings and retrieval of code skills follow Voyager (Sec. 4.1, p. 8; App. A, p. 22); the Voyager-like baseline there is text-only.
- related [[simateam2024instructable]]: trained language-conditioned agent in the same screen-in, keyboard-mouse-out setting; Cradle calls it a concurrent trained alternative (Sec. 2.2, p. 5).
- related [[wang2025gametars]]: a trained generalist with keyboard-mouse actions and memory, versus Cradle's prompting.
- related [[baker2022video]]: VPT, pixel-to-keyboard-mouse agent trained on action-labelled video (Sec. 2.2, p. 5).
- related [[reed2022generalist]]: weights-based generalist agent; contrasts with Cradle's training-free approach.
- related [[bulatov2022recurrent]]: recurrent memory in weights, comparable in spirit to Cradle's recurrent text summary (App. A, p. 23).

## Experiments

<!-- kb:begin experiments -->
- [2026-11-29-memory-writer-bench](../../experiments/2026-11-29-memory-writer-bench/plan.md) (approved): tests C4
<!-- kb:end experiments -->
