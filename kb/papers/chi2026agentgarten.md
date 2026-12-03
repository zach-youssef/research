---
id: chi2026agentgarten
title: "AgentGarten: Code Worlds for Evolving Agents"
authors: [Jiawei Chi, Shangchen Miao, Zhiyuan Shi, Kailu Wu, Hanyang Wang, Weiliang Chen, Qiyu Dai, Chengyang Li, Jinshan Ren, Jun Gao, Mingsheng Long, Yueqi Duan, Jiangran Lyu, Jialong Wu, Fangfu Liu]
year: 2026
venue: arXiv preprint
url: https://arxiv.org/abs/2610.12374
arxiv: 2610.12374
doi:
pdf_sha256: c32ee8807131d7ef31cd692f3928ec54513eaa6dfc4f06be664c84dd09442304
tags: [world-model, video-generation, neural-rendering, code-worlds, kv-cache, self-forcing, adversarial-distillation, multi-agent, llm-agents, playbooks]
area: world-models
area2: llm-agents
status: read
read: 2026-12-03
---

# AgentGarten: Code Worlds for Evolving Agents

## TL;DR

Engines run code worlds' state and rules; a video-model renderer turns depth or normals into 480p
frames at 36.5 FPS (one H100, tiny decoder), with only a bounded KV cache as visual memory. Agents
writing playbooks build hide-and-seek shelters by round 4; no quantitative visual evaluation.

## Problem

Simulators give explicit state and rules but new visual variety costs 3D assets and render pipelines;
video world models give rich observations but keep state and transition rules implicit, so they can't
be inspected, edited or tested (Sec. 1, p. 2). Using a video model as an interactive renderer needs it
to follow updated engine conditions, stay consistent over long rollouts and generate short blocks;
detached-cache Self Forcing gives no gradient to the history encoding, and score distillation alone
degrades visually over long rollouts (Sec. 1, p. 2, Sec. 3.4.2, p. 6).

## Method

Version read: arXiv v2 (10 Oct 2026; v1 8 Oct), a "MirroS Technical Report" under arXiv's
non-exclusive distribution licence per its abstract page. MirroS, Tsinghua, Peking and Shanghai Jiao
Tong universities. Code link given: github.com/MirroS-Lab/AgentGarten (not read).

- **Code world:** a scene program run by an engine updates state and camera from actions and exports
  a condition image; the renderer generates the next observation from past observations, conditions
  up to now, an appearance reference image x0 and a text description (Eq. 1, Eq. 2, p. 3).
- **Conditions:** colourised depth (Vision Banana mapping) or camera-space normals; engine-rendered
  in simulation, estimated for real video (ViPE with Depth Anything 3; NormalCrafter). One modality
  per training sample (Sec. 2.2, p. 3, App. A.2, pp. 21-22).
- **Building worlds:** a coding agent writes the scene program from one image (SAM 3 masks, Depth
  Anything 3, WildDet3D boxes, SAM 3D meshes) or from text (x0 from an image editing model), then
  repairs it from probe-camera rollouts and contact, collision and occlusion queries (Sec. 2.3, pp. 3-4).
- **Backbone:** Cosmos 3-Nano video stream (36 layers, width 4096); frozen text tower and Wan video
  VAE (4× temporal, 16× spatial). Condition video is average-pooled 4× per axis: 28 condition tokens
  against 390 RGB tokens per latent frame, concatenated and processed by joint attention (no channel
  concatenation or control branch) (Sec. 3.1, Sec. 3.2, p. 4, p. 5, App. A, pp. 21-22).
- **Training:** (1) bidirectional geometry conditioning with condition augmentation; (2) block-causal
  teacher forcing, blocks of 4 latent frames with perturbed history; (3) Adversarial Forcing: DMD
  against the stage-1 teacher on the student's own rollouts, plus the two parts below. 5 s then 15 s
  windows; data are DL3DV-10K, OpenDV, internet gameplay, navigation and robot videos and a few
  synthetic scenes; 32 H100s (Sec. 3.3, p. 5, Sec. 3.4, pp. 5-6, App. A.1, p. 21, Table 5, p. 21).
- **Exact replay:** a no-gradient rollout records each block's input and output; a second pass
  recomputes history keys/values and predictions with gradients, block by block with the same
  attention calls (Eq. 8, Fig. 5, pp. 6-7).
- **Adversarial term:** a trainable head on the frozen teacher's features (after layers 11, 23, 35),
  R3GAN relativistic loss, R1/R2 computed by a backbone vector-Jacobian then Jacobian-vector product
  (Eq. 9-13, pp. 7-8, App. A.4, p. 22, App. B, pp. 22-23).
- **Memory (all of it):** a bounded KV cache of a permanent sink prefix (starting with x0) and a
  first-in-first-out window of recent latent frames; older frames are evicted. Served setting: 5 sink
  + 44 recent latent frames. Past the 61-latent training horizon, rotary positions are clamped and
  history re-rotated (Sec. 3.5, Fig. 7, p. 8, App. C, p. 23).
- **Serving:** four denoising steps, hand-written Triton kernels, CUDA graphs, an optional distilled
  tiny decoder; WebRTC streaming to agent or browser (Sec. 3.5, p. 8, App. A.4, p. 22).
- **Agents:** rounds. Agents get a task file (goal, actions, limits, no solution), see only rendered
  camera frames, then write a playbook; the next round's agents start fresh with the task file and
  all earlier playbooks (Sec. 5.3, Fig. 11, pp. 13-14). Hide-and-seek: sequential one hider, one
  seeker; short Python action programs; per-role Markdown skill files; rounds of five games
  (Sec. 5.2, p. 11). Agent model cited there: GPT-6 Astra (reference 32) (p. 11, p. 19).

**As M2R's baseline** (M2R's measurements, [[shin2026remember]], not this paper's):
- Setup: run at 480×832 with released sampling steps and context window, given the ground-truth mesh
  and the first frame; in multi-agent episodes a human-shaped figure replaces M2R's box and each view
  is generated separately (M2R App. G.1, App. G.3, pp. 23-26).
- Static scores, in the order control / visual quality / input preservation / persistence / 3D /
  stability: ScanNet++ 88.92, 73.66, 87.15, 89.49, 75.02, 88.62; Replica 93.20, 73.63, 88.44, 91.72,
  78.89, 91.10. Dynamic (control / quality / permanence / revisit / moved): HSSD 72.3, 72.0, 34.7,
  59.3, 52.6; MutableWorlds 84.3, 78.1, 43.4, 73.7, 38.1. Cross-agent consistency / agent persistence:
  42.60 / 22.43 (two agents), 42.16 / 29.74 (four). 0.5 s latency, 34.1 FPS, 13.6 MP/s, 39.2 GiB on a
  GB200 (M2R Tables 1-3, pp. 5-7).
- So its visual quality is the best on ScanNet++, HSSD and MutableWorlds, and second on Replica
  (73.63 against SolarWM H3's 73.65), above M2R on all four ([[shin2026remember#C8]]). The ScanNet++
  ranking is for M2R Table 1's 46 trajectories; on all 60, Code Video Model beats it, 73.26 against
  72.12 (M2R Table A9, p. 24). M2R leads on the other scores ([[shin2026remember#C6]],
  [[shin2026remember#C11]], [[shin2026remember#C13]]).
- Design differences (this paper against [[shin2026remember]]'s note): depth or normals as extra
  tokens, against a coloured flat-shaded proxy added to the latents; a temporal sink-plus-recent
  cache, against a one-chunk cache with an initial-chunk sink, plus surface-indexed memory; mostly
  real and internet video, against synthetic Unreal episodes; 16-frame blocks and 4 steps, against 8
  and 2; adversarial distillation, against memory distillation. Both start from Cosmos3-Nano.

## Assumptions

- A1: an engine holds the scene state and rules and supplies per-frame depth or surface normals of
  the visible geometry; the renderer sees the state only through these (Sec. 2.1, Sec. 2.2, p. 3)
- A2: appearance that geometry leaves open (colour, material, identity) comes only from the reference
  image, the text and the cached visual history (Sec. 2.1, p. 3, Sec. 7, p. 16)
- A3: the renderer is a pretrained Cosmos 3-Nano video model adapted on mostly real and internet
  video with estimated geometry (Sec. 3.1, p. 4, App. A.1, p. 21)
- A4: performance is measured on one H100 in BF16 at 480×832, blocks of four latent frames and the
  four-step sampler (Sec. 4, p. 9)
- A5: the discriminator backbone is frozen and only its head is trained (Sec. 3.4.3, p. 7, App. B, p. 22)
- A6: the agents are pretrained foundation-model agents that already know about objects, tools and
  geometry (Sec. 5.2, p. 11)
- A7: in the four further worlds the world waits while an agent thinks, so reasoning latency costs no
  world time (App. D, pp. 24-26)
- A8: outcomes are read from a single recorded run per world, with no repeats or control condition
  (reader's inference, Sec. 5.2, p. 11, Table 4, p. 15)
- A9: experience carries between rounds of the same world, as playbooks short enough to read in full
  (Sec. 7, p. 16)
- A10: serving speed is measured with the hand-written Triton kernels, CUDA graph capture, dense
  attention and the optional distilled tiny decoder in FP16, not the standard VAE decoder
  (Sec. 3.5, Sec. 4.3, p. 8, p. 9)

## Claims

- C1: Compatible engines with explicit state share one renderer through a common structured-condition
  interface, so new worlds can be written in code without per-scene visual assets; the program needs
  only coarse geometry conveying layout, silhouettes, occlusion and motion
  [A1, A2, A3] (Sec. 1, p. 2, Sec. 2.3, pp. 3-4)
- C2: The state transition takes no rendered observation, so rendering errors cannot accumulate in
  the state (they affect it only through agents' actions), and a recorded rollout can be re-rendered
  in another style or camera without changing events [A1] (Sec. 2.1, p. 3, Sec. 5.1, p. 11)
- C3: A coding agent can build an executable code world with its reference image from one image or a
  text description and repair it by inspecting rollouts and engine queries (shown by examples, not
  measured) [A1] (Sec. 2.3, Fig. 3, pp. 3-4)
- C4: Exact replay lets losses on later predictions update the parameters that write history into
  the cache, without differentiating through the sampling trajectory or keeping a serial rollout's
  recursive graph [] (Sec. 3.4.2, p. 6)
- C5: Full-sequence FlexAttention replay (SGF-style) differs from the cached rollout by 3.99%
  relative L2; block-by-block SDPA replay is bitwise identical, with forward time 2.79 vs 2.95 s
  (−5.4%) and peak memory 50.92 vs 50.83 GiB (+0.2%), on one H100, 61 latent frames, medians of three
  runs of the forward pass only [A4] (Table 1, Sec. 4.2, p. 9)
- C6: With a frozen backbone, the exact R1/R2 penalties and their exact head-parameter gradient are
  obtained without double backward through fused attention, finite differences or random directions
  [A5] (Sec. 3.4.3, Eq. 11-13, pp. 7-8, App. B, pp. 22-23)
- C7: On the same 30 s condition trajectories, Self Forcing rollouts develop repetitive surface
  patterns and lose detail, while Adversarial Forcing keeps natural textures and fine detail
  (qualitative, five examples shown) [A1, A3] (Sec. 4.1, p. 9, Fig. 8, p. 10)
- C8: With the hand-written Triton kernels, CUDA graphs and the optional distilled tiny decoder
  (FP16), the renderer generates 480×832 video at over 35 FPS on one H100: a 16-frame block takes
  438.8 ms wall (36.5 FPS), of which condition encoding 10.6 ms, Transformer 414.4 ms and tiny
  decoder plus host transfer 8.8 ms (medians), with 5 sink + 44 recent latent frames, steady state
  over blocks 17-48 of two 769-frame rollouts [A4, A10] (Table 2, Sec. 4.3, p. 9)
- C9: In hide-and-seek, seen only through rendered first-person frames, hiders built a shelter from
  panels by round 4 and seekers used a ramp to cross walls by round 10, against roughly 25 million
  and 100 million self-play RL episodes in Baker et al.; the authors say this compares different
  paradigms and is not a sample-efficiency ratio
  [A1, A6, A8, A9] (Sec. 5.2, p. 11, Table 3, p. 14)
- C10: The observed behaviours include a hider moving a barrier panel to block an entrance, a seeker
  taking a ramp to an inner wall and climbing over, and a seeker moving the ramp closer after a
  failed leap [A1, A6, A8, A9] (Sec. 5.2, Fig. 10, p. 11, p. 13)
- C11: Over four rounds, one episode each, the companion-dog engagement score goes 13, 14, 19, 19
  [A1, A6, A7, A8, A9] (Table 4, p. 15)
- C12: On the one-lane bridge both cars arrive in every round, taking 71, 68, 45, 41 s
  [A1, A6, A7, A8, A9] (Table 4, Sec. 5.4, pp. 14-15)
- C13: In herding the score goes 60, 90.1, 87.6, 88.3 of 100 and sheep penned 3, 4, 4, 4 of 4
  (round 1 timed out) [A1, A6, A7, A8, A9] (Table 4, Sec. 5.4, pp. 14-15)
- C14: The quarry loader scores 30, 0, 30, 90.9 of 100; in round 4 it clears the rocks, delivers one
  and parks, in 329 of 360 s [A1, A6, A7, A8, A9] (Table 4, Sec. 5.4, pp. 14-15)
- C15: Visual history can preserve attributes geometry doesn't fix, but may lose them after long
  occlusions or revisits beyond the memory window [A1, A2] (Sec. 7, p. 16)
- C16: Geometry conditions can't show state that leaves depth and normals unchanged (a spinning
  symmetric object; a spinning wheel looks like a still one), and spatial downsampling of conditions
  can remove thin structures, narrow gaps and small contact changes [A1, A2] (Sec. 7, p. 16)
- C17: Visual continuity is still learned, and generated frames need not perfectly realise the
  supplied state [A1, A2] (Sec. 6, p. 15)

## Implementation notes

- Distillation: sampling times (1600/1601, 15/16, 5/6, 5/8, 0), teacher guidance 6, score-time shift
  5, five fake-score updates per student update (source: Eq. 15, App. A.4, p. 22)
- Learning rates: 3e-5 for stages 1-2; stage 3 student 2e-6, fake score 4e-7, discriminator 2e-7;
  64 clips per update (source: Table 5, App. A.1, p. 21)
- Condition augmentation: texture suppression and warp each with probability 0.5, both modalities
  dropped with 0.1, latent noise std 0.4 (source: App. A.2, p. 22)
- Training history window is drawn from (0 sink, 48 recent), (1, 48), (5, 44) (source: App. C, p. 23)
- Training iterations, data volume and the weights λ_G, λ_D, γ are not stated; take them from the
  code if it has them (source: assumption)
- The agent model of the four further worlds is not stated; probably the hide-and-seek one
  (source: assumption)
- At the model's 16 FPS time grid, the recent window of 44 latent frames (4 frames each) covers
  about 11 s; the sink keeps the rollout's first frames (source: assumption, arithmetic from
  App. A.1, App. C)

## Limitations / open questions

- Future work: more compact and complete conditions than dense geometry video; worlds were built one
  at a time; no automatic check that a world is worth practising in; playbooks don't yet scale across
  worlds (Sec. 7, p. 16, p. 17)
- Reader: no quantitative evaluation of visual quality, geometry following, consistency or memory,
  and no comparison with another system; the only numbers of that kind in the KB are M2R's
- Reader: no surface, pose or retrieval memory. A revisit after more than the recent window can only
  rely on the sink, x0 and text. M2R says the same of it and reports it showing new contents on
  reopened drawers (M2R Sec. 5.3, p. 8)
- Reader: the paper shows two-agent racing from one world state but says nothing on keeping the two
  views' appearance consistent (Fig. 9, p. 12)
- Reader: the agent study has one run per world, no control without playbooks or with engine renders
  instead of the neural renderer, and non-monotone scores (herding, quarry), so it doesn't separate
  playbook learning from run-to-run variance or measure what the renderer contributes
- Inconsistency: the abstract claims "a substantial gain in learning efficiency, with agents
  learning from just 4 rounds compared with millions" (p. 1), but Sec. 5.2 says the numbers are not
  "a direct sample-efficiency ratio" (p. 11)
- Inconsistency: Sec. 5.4 says all four further worlds' agents act on first-person observations
  (p. 13), but the quarry task file gives an elevated third-person camera (App. D, p. 26)
- Inconsistency: Table 3 names the second milestone "use ramps to enter shelters" (p. 14); the text
  and conclusion say ramps used to cross walls (p. 11, p. 17)
- Reader: the herding task file calls the agent's image a "raw RGB frame" (p. 25), though the text
  says agents see neural-rendered frames (p. 13)
- Reader: M2R measured 34.1 FPS on a GB200 against this paper's 36.5 on an H100; M2R doesn't say
  which condition modality or decoder it used for AgentGarten
- Open question: how long do generated appearances stay stable once past the training horizon?
  Rollouts of 769 frames are timed but not scored (Sec. 4.3, p. 9)

## Related

- related [[shin2026remember]]: concurrent mesh-to-video renderer that uses AgentGarten as a
  baseline and adds the surface-indexed memory AgentGarten lacks (compare C8, C15 with
  [[shin2026remember#C5]], [[shin2026remember#C11]])
- related [[bruce2024genie]]: cited as a video world model whose state lives in generated history
- related [[shinn2023reflexion]]: cited; playbooks belong to its family of written experience
- related [[zhao2024expel]]: cited; extracts reusable insights from past trajectories
- related [[wang2024voyager]]: cited; grows a code skill library with a text view of game state,
  where these agents see only camera frames
- related [[hafner2025scalable]]: not cited; trains policy weights inside a learned world model,
  where here dynamics are programmed and agents change only their notes
- related [[alonso2024diffusion]]: not cited; a pixel world model that must infer dynamics itself
  from a few past frames

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
