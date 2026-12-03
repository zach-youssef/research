---
id: fang2026coder
title: "Code Plans, Diffusion Renders: Open-Ended Generative World Modeling"
authors: [Zixun Fang, Yawen Shao, Kai Zhu, Jie Xiao, Shihan Chen, Yu Liu, Xueyang Fu, Yang Cao, Wei Zhai, Zheng-Jun Zha]
year: 2026
venue: arXiv preprint
url: https://arxiv.org/abs/2609.26458
arxiv: 2609.26458
doi:
pdf_sha256: da9305ed1bc6a342def1aaf3e08f378fe3ce880fa0db417c6879ed260ebcce59
tags: [world-model, video-generation, surface-memory, whitebox, code-as-world, neural-rendering, multi-agent, long-horizon, llm-agents]
area: world-models
area2: graphics
status: read
read: 2026-12-03
---

# Code Plans, Diffusion Renders: Open-Ended Generative World Modeling

## TL;DR

CoDeR has coding agents build an untextured "whitebox" 3D world that a fine-tuned video model renders,
painting generated colours back onto its surfaces as memory. Best on all ten WorldScore metrics shown
(average 87.88 vs 74.79); memory, evolution and multi-agent behaviour are shown mainly qualitatively.

## Problem

Video world models keep world state implicitly in visual histories, which makes persistent memory,
off-screen dynamics and consistent object interaction hard; hidden state such as rules, resources or
physical constraints is not visible in pixels (Sec. 1, pp. 1-2). Building a whole world as code needs a
way to decompose it, and to turn executable state into conditions a video model can follow (Sec. 1, p. 2).

## Method

Version read: arXiv v1 (22 Sep 2026), under CC BY 4.0 per its abstract page. USTC and TongYi Lab.

- **Five roles** (Sec. 3.1, pp. 4-5): the "God of Concepts" (the user) describes the world by text or
  images; the Creator (LLM) writes rules, hidden state and a blueprint; Executors (coding agents) write
  it as an executable 3D blockout, the whitebox world; Artists (video models) turn views of it into
  styled video; Travelers explore it and so choose what gets rendered (a visible entity or a bare camera).
- **Logical spaces** (Sec. 3.2, Eq. 3-5, pp. 5-6): the construction goal is decomposed into a graph of
  functional modules, each with a local objective and an interface contract, built (concurrently once
  dependencies are available) by one Executor each and composed through explicit bindings.
- **Artist input** (Sec. 3.2, p. 6): an n-frame whitebox video W, its ground-truth depth video D and a
  prompt P built from the identity and attributes of entities at the sampled location; output is video V.
- **Observation as World Registration**, the memory (Sec. 3.2, Eq. 6, p. 6; Fig. 2, p. 5):
  - Store: pixels of a generated V are back-projected onto the whitebox world using D and the known
    cameras, so what is stored is colour on surfaces.
  - Read: those colours are projected into the new viewpoints, keeping only projections that hit the
    same surface and pass depth-based visibility checks, and blending overlapping observations.
  - Condition: R = M ⊙ Π(V, D) + (1 − M) ⊙ W, where Π are the projected colours and M the binary
    coverage mask; covered pixels show earlier colours, the rest stays whitebox.
  - Training: a random subset of a target video's pixels is registered, and the Artist learns to recover
    the full coloured video from that partial observation.
- **Whitebox** (Sec. 4.1, pp. 6-7): Three.js code; SMPL-H for humans (motion, hand-object interaction,
  viewpoint binding); GPT-6 Astra as Creator and Executors.
- **Artist** (Sec. 4.2, p. 7): MiniMax H3. "Visual Cue Hacking" makes the training videos: sample a
  trajectory in a whitebox world, take Canny edges and depth, and generate videos V in diverse styles
  with ControlNet; tuples are (W or R, D, P, V). Training: 32 A800 GPUs, global batch 16, 200 steps,
  AdamW at 1e-5, 124-frame clips at 1280×704, LoRA on the transformer backbone, full fine-tuning of the
  ControlNet branch.
- **Long videos**: clips are generated chunk by chunk and concatenated autoregressively (App., p. 22).
- **Evaluation**: qualitative comparisons (Figs. 3-6); ten WorldScore metrics against ABot-World,
  Matrix-Game 3.0 and LingBot-World (Table 1); ablations on three WorldScore and four VBench metrics
  (Table 2, p. 9); a user study (Fig. 7, p. 20). Because CoDeR can't take benchmark inputs, a whitebox
  world is first built from each benchmark first frame: SAM 3 segmentation and Depth Anything V2 depth
  go with the frame to GPT-6 Astra, and generation is conditioned on that first frame (App., pp. 20-21).

## Assumptions

- A1: an executable 3D whitebox world supplies geometry, camera parameters, ground-truth depth for
  every frame and every entity's identity and attributes (Sec. 3.2, p. 6)
- A2: a strong multimodal LLM coding agent (GPT-6 Astra) builds the world's rules, code and geometry
  (Sec. 4.1, p. 7)
- A3: the renderer is MiniMax H3 fine-tuned on ControlNet-generated videos of whitebox trajectories
  (Sec. 4.2, p. 7)
- A4: a surface should look on a later view as it was generated before, with no change of lighting,
  material or state that the stored colour would contradict (reader's inference, Eq. 6, p. 6)
- A5: for benchmark scores the whitebox is rebuilt from the benchmark's first frame, which also
  conditions generation (pp. 20-21)
- A6: quality and consistency are what WorldScore and VBench metrics measure (Sec. 4.4, Sec. 4.5, p. 9)
- A7: behaviour is judged by eye on the few scenarios shown (reader's inference, Sec. 4.3, pp. 7-9)
- A8: preference is what 30 questionnaire respondents score on the videos shown (p. 20)

## Claims

- C1: Although the Artist is trained on 124-frame clips, registration gives long-term memory: on a
  360-degree rotation CoDeR closes the loop keeping the building structure and a wall mark, while
  ABot-World degrades severely, Matrix-Game 3.0 loses the building structure and mark and LingBot-World
  fails to follow the trajectory (one qualitative example) [A1, A3, A4, A7] (Sec. 4.3, Fig. 3, pp. 7-8)
- C2: On WorldScore CoDeR is best on all ten metrics shown: camera control 98.91 (best baseline
  96.72), object control 92.25 (87.73), content alignment 98.44 (83.12), 3D consistency 88.65 (86.28),
  photometric consistency 91.10 (90.03), style consistency 89.40 (85.39), subjective quality 69.08
  (65.71), motion accuracy 82.76 (60.79), motion magnitude 84.92 (27.93), motion smoothness 83.31
  (81.50); average 87.88 against LingBot-World 74.79, Matrix-Game 3.0 74.20, ABot-World 69.24
  [A1, A2, A3, A5, A6] (Table 1, Sec. 4.4, p. 9)
- C3: Removing Observation as World Registration lowers all seven ablation metrics; full vs without:
  content alignment 98.44 vs 89.06, photometric consistency 91.10 vs 84.85, subjective quality 69.08
  vs 53.98, imaging quality 70.77 vs 69.37, aesthetic quality 72.29 vs 70.44, subject consistency
  96.31 vs 84.63, dynamic degree 98.16 vs 98.02 [A1, A2, A3, A5, A6] (Table 2, Sec. 4.5, p. 9)
- C4: Removing Visual Cue Hacking lowers all seven; full vs without: content alignment 98.44 vs 82.48,
  photometric consistency 91.10 vs 89.21, subjective quality 69.08 vs 49.05, imaging 70.77 vs 63.52,
  aesthetic 72.29 vs 66.18, subject consistency 96.31 vs 87.54, dynamic degree 98.16 vs 97.29
  [A1, A2, A3, A5, A6] (Table 2, Sec. 4.5, p. 9)
- C5: MiniMax H3 can re-render whitebox-like video natively but tends to give render-like output (hard
  edges, monotonous textures, flat lighting) and is hard to adapt to registration without tuning;
  Visual Cue Hacking makes the model treat the whitebox as a structural cue, with richer appearance
  [A1, A3, A7] (Sec. 4.2, Fig. 8, p. 7, pp. 20-21)
- C6: Actions are open-ended because the Creator defines new ones and Executors implement them; in a
  door-opening example EgoSim fails to open the door and CoDeR opens it and shows the space behind
  [A1, A2, A3, A7] (Sec. 4.3, Fig. 4, p. 8)
- C7: The code world keeps evolving off screen: after the camera leaves a tap filling a glass and
  returns, CoDeR shows a higher water level, while HyDRA's water column stays nearly static and
  LiveWorld shows artifacts and fails to update the level (one example)
  [A1, A2, A3, A7] (Sec. 4.3, Fig. 5, p. 8)
- C8: With several Travelers, one agent's actions change the shared world and the others observe the
  change, which the paper attributes to Observation as World Registration; shown with two agents
  shooting targets, with no metric or baseline
  [A1, A2, A3, A4, A7] (Sec. 4.3, Fig. 6, pp. 8-9)
- C9: A user study (30 valid questionnaires) scores CoDeR highest on all five dimensions; CoDeR vs
  best baseline: visual quality 84.40 vs 81.20, interaction consistency 92.75 vs 72.65, memory and
  persistence 81.60 vs 72.45, world evolution 87.25 vs 82.85, overall preference 88.20 vs 64.85
  [A1, A2, A3, A8] (Fig. 7, p. 20)
- C10: The reconstructed whitebox need not match the first frame exactly: conditioning on the original
  frame keeps generated appearance aligned with the corresponding place even when an object's geometry
  is only approximate (stated, not measured) [A3, A5, A7] (p. 21)
- C11: Chunked autoregressive rollout accumulates errors and distribution shift, with noticeable
  degradation at about 5,000 frames [A1, A3, A7] (Fig. 10, p. 22)
- C12: Complex hand-object interaction can give severely distorted hand poses, and imperfect geometry or
  collision handling can make objects interpenetrate [A1, A2, A7] (Fig. 11, p. 22)

## Implementation notes

- No code or weights at v1; the paper says both will be released (source: Abstract, p. 1)
- How registered colour is stored (texture atlas, vertex colours, point cloud or only the past frames and
  depth, re-projected on demand) is not stated; keeping a surface point cloud with colours would serve
  (source: assumption)
- Blend weights for overlapping observations, the depth-test tolerance and the "same surface" test are
  not stated; weighting by view angle and recency with a relative depth threshold is a guess (source: assumption)
- Fraction and spatial pattern of the pixels registered in training, and the mix of W and R conditions,
  are not stated (source: Sec. 3.2, Sec. 4.2, pp. 6-7)
- Registration on moving or articulated objects is not described; storing colour in each object's own
  frame, as in [[shin2026remember]], would be needed for it to follow them (source: assumption)
- Inference frame rate, latency, memory, denoising steps and hardware are not reported (source: Sec. 4, pp. 6-9)
- Number of benchmark samples, rollout length for Tables 1 and 2, and how individual ratings map onto
  the user study's 0-100 score axis are not stated (source: Sec. 4.4, Fig. 7, p. 9, p. 20)
- The ablated "without Observation as World Registration" model's input and training are not defined;
  presumably the Artist is given W only (source: assumption)

## Limitations / open questions

- Admitted: no long-video post-training, so quality degrades in very long rollouts (App., p. 22)
- Admitted: whitebox modelling and simulation limit hand-object interaction and geometry (App., p. 22)
- Admitted: RGB output entangles geometry, material, illumination and appearance; future Artists could
  output albedo, normal, roughness and irradiance maps that are easier to register, update and re-render
  (App., Fig. 12, p. 23)
- Reader: no revisit or memory metric is reported. Memory rests on Fig. 3, the user study and ablation
  scores that the authors describe as visual quality (Sec. 4.5, p. 9)
- Reader: no costs are reported, and nothing claims real-time use
- Reader: CoDeR is given an LLM-built whitebox with depth for the benchmarks and the baselines are not
  described as getting any geometry, so Table 1 compares systems with different inputs
- Reader: no error bars or sample counts in any table or in the user study's scores
- Reader: training registers colours taken from the target video itself, while inference registers the
  model's own earlier output; the gap is not analysed
- Open question: how does stored colour behave when light or state changes (the water level, a downed
  target)? The paper does not say whether registrations are ever invalidated or replaced
- Compared with M2R ([[shin2026remember]], which calls CoDeR concurrent work with the closest memory, Sec. 2):
  - Both address memory by surfaces of a given mesh. CoDeR stores RGB and shows it to the renderer inside
    the conditioning video; M2R stores the renderer's keys and values and attends to them.
  - M2R argues colour is a lossy copy that must be re-rendered and re-encoded; its own ablation on its own
    renderer favours keys and values ([[shin2026remember#C14]]). That is not a measurement of CoDeR.
  - M2R also says that CoDeR's 124-frame clips delay when an action becomes visible to agents, and that
    learning from colours of training targets lets errors accumulate. These are M2R's arguments; CoDeR
    reports accumulation (C11) without attributing it to the memory.
  - CoDeR is not among M2R's quantitative baselines, so there are no head-to-head numbers.
- Relevance (reader): although the paper credits cross-agent observation to registration (p. 8), in the
  reader's view dynamics and rules (water level, targets) live in the code world, not in the colours; its LLM-built world is a possible source of the mesh that M2R assumes
  ([[shin2026remember#A1]])

## Related

- related [[shin2026remember]]: M2R names CoDeR as its closest memory design; same surface address, but
  stores renderer features instead of RGB (compare [[shin2026remember#C2]], [[shin2026remember#C13]])
- related [[bruce2024genie]]: cited as an early action-controllable world model learned from video, the
  implicit-state paradigm CoDeR replaces with code
- related [[alonso2024diffusion]]: cited among world-model applications to video games
- related [[hafner2025scalable]]: not cited; its authors report short world-model memory as a limitation
- related [[spaitialteam2026echo]]: not cited; another explicit-3D route to persistent worlds, from
  captured Gaussian splats rather than code

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
