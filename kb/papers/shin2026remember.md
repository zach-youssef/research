---
id: shin2026remember
title: "A Mesh to Remember: Persistent Appearance for Interactive Video Worlds"
authors: [Joonghyuk Shin, Alex Trevithick, Katarína Tóthová, Liyuan Zhu, Shengyu Huang, Jaesik Park, Shalini De Mello, Laura Leal-Taixé, Riccardo de Lutio, Haithem Turki]
year: 2026
venue: arXiv preprint
url: https://arxiv.org/abs/2611.32445
arxiv: 2611.32445
doi:
pdf_sha256: 4f464a65933d86688ea975a38021f3713daf060ac5a65a86323c2a7d7e7b89ea
tags: [world-model, video-generation, surface-memory, kv-cache, mesh, neural-rendering, multi-agent, long-horizon, self-forcing, autoencoder]
area: world-models
area2: graphics
status: read
read: 2026-12-03
---

# A Mesh to Remember: Persistent Appearance for Interactive Video Worlds

## TL;DR

M2R renders an untextured mesh plus agent boxes into 720p video at 41 FPS, caching its own attention
keys/values on mesh surface cells so appearance survives revisits, object motion and other agents;
it far outscores baselines on revisit, object-permanence and cross-agent metrics, not visual quality.

## Problem

Video world models must infer both how a world evolves and what it looks like from their own past
frames; memories keyed by time, camera pose or world position lose or misplace content once objects
move (Sec. 1, p. 2). Explicit 3D worlds keep geometry and state but not photorealism, and video
renderers of such proxies must invent appearance and then remember it (Sec. 1, p. 2). Painting
generated colours back onto geometry is lossy and slow (Sec. 1, p. 2).

## Method

Version read: arXiv v1 (24 Nov 2026), under CC BY 4.0 per its abstract page. The authors' copy
(research.nvidia.com/labs/sil/projects/m2r/assets/paper.pdf, sha256 c919348b…) has the same words;
pdftotext differences are the arXiv stamp and math glyphs. NVIDIA with Seoul National University and Stanford.

- **Inputs:** a coarse untextured mesh, a scene caption, and an initial first- or third-person frame
  per agent (Sec. 4, p. 4). Each frame, the current mesh and agent boxes are rasterized from each
  agent's camera into a proxy video (flat shading, one arbitrary colour per asset, sky black),
  encoded by the video autoencoder and added to the noisy-latent tokens through a zero-initialized
  projection (Sec. 4.1, Eq. A1, p. 4, p. 16). Each agent is only a bounding box: the renderer
  generates its body and motion; box side brightness shows heading (App. C, p. 16).
- **Cells:** a pixel's cell is its object id plus its surface point in that object's own frame,
  quantized by a cell size, so cells move with the object with no memory update (Eq. 1, p. 4). Cells
  are also split by six surface-normal directions. Sizes: mesh 3, 12, 48 cm and 1.92 m; agent box
  (box coordinates) 5 and 20 cm; mesh holes (world coordinates, interpolated depth) 12 and 48 cm;
  sky (viewing direction per 2 m camera-position cell) 8° and 32° (Eq. A2, Table A4, p. 18).
- **Write:** after each chunk, each visible cell records the token (chunk n, token j) covering most
  of its pixels; a cell keeps only the first (never replaced) and latest observation. A view writes
  only cell sizes matching its pixel-to-token footprint (Sec. 4.2, Eq. A3, p. 4, p. 18).
- **Stored per token:** keys and values from all layers (2 × 36 × 8 × 128 = 73,728 numbers),
  projected onto 8,192 principal components fitted once, stored at 8 bit: 8,192 bytes instead of
  147,456 at 16 bit. Keys are stored without rotary position. A token is dropped when it leaves the
  temporal cache unless a cell points to it (Sec. 4.2, Eq. A4, p. 4, p. 5, p. 18, p. 20).
- **Read:** the rasterizer gives object, point and normal per pixel; each new token takes the past
  chunk, then token within it, that most of its pixels point to, once for first and once for latest
  observations: at most two retrieved tokens per token, so cost doesn't grow with history
  (Eq. 2, p. 5). Only earlier visits are retrieved, not what was written since the surface last
  came into view or is still in the temporal cache (App. D, p. 18, p. 19).
- **Conditioning:** every layer attends to the retrieved tokens besides the temporal cache; they get
  the reading token's spatial position and a time fixed 8 latents (32 frames) earlier (Eq. A5, p. 19).
- **Multi-agent:** each agent has its own temporal cache and GPU and shares the surface memory. All
  generate a chunk before any writes; writes to one cell are ordered by agent index. An agent skips
  others' observations from the previous chunk or since the surface entered its own view. Agent
  boxes are written only by that agent's own view and other views' given first frames, with
  per-agent reference tokens (48 latents back, +ln 4 attention logit) (App. D, p. 19).
- **Renderer:** Cosmos3-Nano image-to-video backbone (36 layers, 8B), video tower trained only;
  optional keyboard-key embeddings (unknown at evaluation). Chunks of 8 frames (2 latents), 2
  denoising steps (noise levels 1 and 0.625), no classifier-free guidance; temporal cache of one
  chunk plus the initial chunk as attention sink (Sec. 5.1, App. C, App. E, Table 1, p. 5, p. 6, pp. 18-20).
- **Training:** about 200,000 synthetic Unreal Engine episodes (Isekai3D; 60 s, 30 FPS, 720×1280,
  223 environments, 1–8 agents, about 850,000 single-view videos), one view at a time, clips of
  129–513 frames. Five stages on 64 GB200: bidirectional flow matching (23,000 iterations), teacher
  forcing (2,000), Causal CD to four steps (500), Self Forcing (2,000), memory distillation (300).
  In memory distillation the cache is one chunk; 70% of clips are agent-free palindromes (1, 2 or 4
  round trips) and the loss is DMD plus 0.1 × an L2 match, on palindromes, to a frozen full-context
  teacher's clean latents (Sec. 4.3, App. E, Table A5, Alg. A1, Eq. 3, pp. 19-20).
- **FastVAE:** a streaming Swin-transformer encoder and decoder trained to stay in the Wan 2.2 VAE
  latent space, on web videos plus synthetic data; the XL decoder is used (App. F, pp. 21-22).
- **Rasterizer:** nvdiffrast on the GPU in the renderer's process, at half video resolution; a token
  spans 16×16 pixels (App. C, App. D, p. 16, p. 18).

**Evaluation** (Sec. 5, App. G). Static: Orbia's six 0–100 scores on 46 ScanNet++ scenes and 72
trajectories in 18 Replica scenes, 357 frames at 16 FPS. Dynamic: 45 trajectories in five HSSD
homes and 52 in MutableWorlds (eight worlds the authors built with a coding agent; first frames
made by Gemini 3 Pro Image); revisit, object-permanence and moved-object scores from DINOv2
similarity and/or Gemini 3.7 Flash ratings against the method's own first visit (moved objects:
against ground-truth renders). Multi-agent: 30 two-agent and 23 four-agent MutableWorlds episodes,
63–128 s. Baselines: SolarWM H3 (no geometry); 3D-cache methods Matrix-Game 3.5, GEN3C, Lyra 2.0
(and DMD variant); proxy-video renderers WorldDirector, Code World Model, Code Video Model,
AgentGarten (pp. 6-8, pp. 23-26).

## Assumptions

- A1: a mesh of the scene is given and accurate; it may be coarse, but its errors carry into the video (Sec. 6, App. H, p. 9, p. 26)
- A2: at every frame the world supplies each object's identity and world-to-object transform, with moved and articulated parts posed, and each agent's box and camera (reader's inference, Sec. 4.2, App. G.2, p. 4, p. 25)
- A3: each view starts from an initial frame; with several agents every view's first frame is well aligned with the mesh (Sec. 4, App. H, p. 4, p. 26)
- A4: a surface point keeps fixed coordinates in some object's frame, so geometry moves by rigid or articulated parts, not free deformation (reader's inference, Eq. 1, p. 4)
- A5: a surface's appearance should be the same on return as when first or last seen, with no large lighting or material change in between (reader's inference, Sec. 4.2, p. 4)
- A6: consistency is what the paper's metrics measure: Orbia's scores, or DINOv2 similarity and Gemini 3.7 Flash ratings on scripted revisit trajectories (App. G, pp. 23-25)
- A7: the renderer is a Cosmos3-Nano video model fine-tuned on large synthetic data with paired mesh renders (Sec. 5.1, App. E, p. 6, p. 19)
- A8: timings and memory are on GB200 hardware, one GPU per agent view (Sec. 5.1, App. D, p. 6, p. 19)
- A9: baselines run with released settings at their own resolutions and get the ground-truth mesh if they take geometry; they cannot share memory between views (Sec. 5.2, App. G.1, App. G.3, p. 6, p. 23, p. 26)

## Claims

- C1: Trained as a renderer only on synthetic episodes, M2R transfers zero-shot to real indoor
  scans and coding-agent-authored worlds [A1, A3, A6, A7] (Abstract, App. E, p. 1, p. 19)
- C2: The surface memory grows with the surfaces seen, not the number of frames, and each token
  retrieves at most two past tokens, so rendering cost is independent of interaction length
  [A1, A2] (Sec. 4.2, Fig. 7, pp. 4-5, p. 7)
- C3: Compression makes stored tokens 18× smaller: on the 46 ScanNet++ trajectories at most 0.21
  instead of 3.70 GiB; over an 8,001-frame rollout 5.95 instead of 107 GiB; keeping every token
  would add 1.7 instead of 30 GiB per 1,000 frames at 704×1280 [A7] (App. D, p. 18)
- C4: In the paper's 8,001-frame rollout M2R stays below 45 GiB peak GPU memory, while attending to
  every past chunk runs out of memory after 139 s [A8] (Fig. 7b, Sec. 5.4, p. 7, p. 9)
- C5: M2R renders 720p at 41.1 FPS (37.0 MP/s), 0.19 s latency, 33.6 GiB peak, 8B parameters; the
  next-fastest baseline, AgentGarten at 480p, has 34.1 FPS, 13.6 MP/s, 0.5 s and 39.2 GiB; every
  other baseline is over 15× below M2R in MP/s [A8, A9] (Table 1, Sec. 5.2, p. 5, pp. 7-8)
- C6: On ScanNet++ M2R scores control alignment 95.63, input preservation 88.54, content
  persistence 89.88, 3D consistency 76.60, temporal stability 91.37, each the best; best
  baselines 92.21, 87.15, 89.49, 75.23, 90.11. The scores take the better of scanned and
  LLM-repaired mesh per trajectory and metric, for every geometry method
  [A1, A3, A6, A9] (Table 1, App. G.1, p. 5, p. 23)
- C7: On Replica M2R scores 97.80, 92.27, 92.16, 79.69, 92.34 on the same five metrics, each the
  best; best baselines 95.82, 88.88, 92.06, 78.89, 91.30
  [A1, A3, A6, A9] (Table 1, p. 5)
- C8: M2R is not best on visual quality: 72.52 on ScanNet++ (best 73.66, AgentGarten), 72.91 on
  Replica (73.65, SolarWM H3), 69.7 on HSSD (72.0) and 76.2 on MutableWorlds (78.1), the last two
  second to AgentGarten; the ScanNet++ figures are for Table 1's 46 trajectories, and on all 60
  Code Video Model leads visual quality (73.26, AgentGarten 72.12, M2R 71.33) [A6, A9] (Table 1,
  Table 2, Table A9, p. 5, p. 6, p. 24)
- C9: On the scanned ScanNet++ meshes alone M2R is still first in control alignment 94.96, input
  preservation 88.34, content persistence 88.68, 3D consistency 76.11 and temporal stability
  90.91; mesh repair raises its scores by at most 0.7 (GEN3C by up to 2.7)
  [A3, A6, A9] (Table A8, App. G.1, App. H, pp. 23-24, p. 26)
- C10: On all 60 ScanNet++ trajectories, including the 14 excluded ones where the camera passes
  through a wall, M2R ranks first in four of six scores (control 92.71, input 88.81, persistence
  86.87, stability 88.95), not in visual quality (71.33) or 3D consistency (73.61)
  [A3, A6, A9] (Table A9, App. G.1, pp. 22-24)
- C11: On HSSD / MutableWorlds M2R scores control 78.2 / 86.8, object permanence 91.5 / 94.1,
  revisit 85.8 / 91.5, moved objects 86.0 / 83.1; the best baseline per column has 72.3 / 84.3,
  34.7 / 43.4, 59.3 / 73.7, 58.1 / 42.4, so object permanence more than doubles
  [A1, A2, A3, A4, A5, A6, A9] (Table 2, Sec. 5.3, p. 6, p. 8)
- C12: On HSSD, M2R's DINOv2 similarity between first and later openings of drawers and doors does
  not fade with time since the first visit (about 20–85 s plotted), unlike the three baselines shown
  [A1, A2, A4, A5, A6] (Fig. 7a, Sec. 5.3, p. 7, p. 8)
- C13: With two / four agents M2R scores cross-agent consistency 79.99 / 77.12 (best baseline
  AgentGarten 42.60 / 42.16) and agent persistence 87.25 / 73.69 (best WorldDirector 52.76 /
  36.98); baselines render each agent's video separately
  [A1, A2, A3, A4, A5, A6, A9] (Table 3, Sec. 5.3, App. G.3, p. 7, p. 8, p. 26)
- C14: Storing the renderer's keys and values beats storing RGB colours (first + latest) on the same
  cells: ScanNet++ persistence 89.83 vs 83.59, HSSD revisit 86.78 vs 79.56, 41.1 vs 19.8 FPS; the
  single-observation RGB variants run at about 29 FPS, and moved objects with RGB-first is nearly
  equal (85.92 vs 85.98) [A2, A4, A6, A7, A8] (Table 4, Table A3, p. 8, p. 16)
- C15: Against retrieving past latent frames by view frustum, surface memory is faster (41.1 vs 15.5
  FPS) and better on HSSD revisit (86.78 vs 82.93) and moved objects (85.98 vs 80.76), but frustum
  retrieval scores higher on static ScanNet++ content persistence (91.83 vs 89.83)
  [A2, A4, A6, A7, A8] (Table A3, App. B, pp. 15-16)
- C16: PCA to 8,192 components at 8 bit is as consistent as raw keys and values: ScanNet++
  persistence 88.64 vs 88.48 before memory distillation and 89.83 vs 89.74 after; fewer components
  lose (512: 85.83); frame rate drops from 42.9 to about 41 FPS
  [A6, A7] (Table A1, App. B, p. 15)
- C17: Keeping both first and latest observation (persistence 88.64, revisit 81.98) beats first only
  (84.66, 78.90), latest only (88.34, 75.83) and their mean (84.65, 76.35), before memory
  distillation [A5, A6, A7] (Table A2, App. B, p. 15, p. 16)
- C18: Without any memory training the memory raises ScanNet++ persistence from 84.45 to 88.48 (raw
  keys and values) and HSSD revisit from 74.33 to 81.98, while widening the window from 8 to 64
  frames reaches only 86.19 persistence at 35.2 FPS
  [A6, A7] (App. B, Table A1, Table A2, pp. 15-16)
- C19: Revisiting rollouts and the self-distillation loss each help: HSSD revisit 86.78 full, 84.47
  without revisiting rollouts, 83.73 without the loss; ScanNet++ persistence 89.83, 89.09, 89.53
  (16 GPUs, 300 iterations) [A6, A7] (Table 4, Sec. 5.4, p. 8, p. 9)
- C20: A larger self-distillation weight raises content persistence but softens textures; 0.1 is
  chosen empirically [A6, A7] (App. E, Fig. A5, pp. 20-21)
- C21: Over 20 laps of 13 HSSD loops, placing retrieved tokens 8 latents back is the most consistent
  of four positions tried (8 or 16 latents back, current time, observed time), the observed time
  degrading most (inference-only change, on an earlier renderer trained at offset zero)
  [A6, A7] (Fig. A3, App. D, p. 19)
- C22: Two-step and four-step sampling differ negligibly [A1, A7] (App. E, pp. 20-21)
- C23: On UltraVideo reconstruction FastVAE-XL with its own encoder is within 0.5 dB PSNR of the
  Wan 2.2 VAE, encoding 11× and decoding 8× faster than compiled Wan 2.2 at 704×1280; its
  decoder on Wan latents exceeds Wan's decoder PSNR at all three resolutions
  [A8] (Table A7, App. F, pp. 22-23)
- C24: In M2R, FastVAE raises the frame rate from 19.2 to 41.1 FPS and lowers peak memory from 42.7
  to 33.6 GiB without losing persistence (89.83 vs 89.76) or revisit (86.78 vs 86.52)
  [A6, A8] (Table 4, App. F, p. 8, p. 22)
- C25: Although training never uses two views of a world together or clips over 513 frames, several
  agents share the memory and M2R nearly doubles the best baseline's cross-agent consistency on
  episodes two to four times that length
  [A1, A2, A3, A4, A5, A6, A7, A9] (Table 3, Sec. 4.2, App. E, p. 5, p. 7, pp. 19-20)

## Implementation notes

- No code or weights release for M2R is mentioned in the paper (source: this paper)
- Data structure for cell lookup (hash table or otherwise), where stored tokens live (GPU or host), and the size of the cell index are not stated; a hash map from (object, quantized point, direction, size) to two (chunk, token) pointers would serve (source: assumption)
- The PCA basis is 73,728 × 8,192, about 600M entries if dense, over 1 GiB at 16 bit; its size, precision and any factorization are not stated, nor whether Table 1's peak memory includes it (source: assumption, from App. D)
- The 18× figure is per token; "Store" in Table A1 adds the 0.485 GiB temporal cache, so the total goes 4.190 → 0.691 GiB (source: Table A1, p. 15)
- Geometry is capped at 4 GiB (about 70M triangles) in training; larger training scenes are simplified offline to 1% of each asset's triangles by quadric error metrics (source: App. C, p. 16)
- All human characters use a 68 × 72 × 184 cm box; non-humans get a fitted box; third-person views show the followed agent's box (source: App. C, p. 16)
- Ablation and compression rows come from variants trained on 16 GPUs, so M2R's numbers there (89.83 persistence, 86.78 revisit) differ slightly from Tables 1 and 2 (89.88, 85.8) (source: Table 4, Table A1, Table 1, Table 2)

## Limitations / open questions

- Needs an accurate mesh; noisy geometry reconstructed from images is left as future work (Sec. 6, App. H, p. 9, p. 26)
- With several agents every first frame must align with the mesh; the authors find this hard with older open image models (App. H, p. 26)
- Unseen sides of an agent are guessed; cross-view identity rests on inference-time rules that explicit identity controls could replace (App. H, p. 26)
- Non-human characters are less reliable and faithful: 34 of 401 characters, under 5% of training videos (App. H, p. 26)
- Possible misuse as deceptive media; inherits the biases of the base model and synthetic data (App. I, p. 26)
- Reader: "trained only on synthetic data" is about the renderer's fine-tuning; the base model is pretrained and FastVAE also trains on web videos (App. E, App. F, p. 19, p. 22)
- Reader: FastVAE is said to match the original's quality, but with its own encoder LPIPS is worse than Wan 2.2's (0.062 vs 0.037, 0.056 vs 0.036, 0.051 vs 0.035 at 480p, 720p, 1080p) (Table A7, p. 23)
- Reader: the comparisons favour what only M2R has: baselines cannot share memory across views, and the dynamic and multi-agent worlds and scores are partly the authors' own (MutableWorlds, Gemini ratings). Ground-truth renders scoring at least 98.8 checks the dynamic metrics only for correct content (App. G.2, p. 25)
- Reader: no error bars or seed counts are reported for any table
- Open question: how does it handle appearance that should change (lights switched, damage, day to night)? The never-replaced first observation would pull toward the old look; none of the evaluations tests this
- Open question: total memory still grows with explored area and, for sky cells, camera positions; no measurement for large outdoor exploration beyond the 8,001-frame rollout
- Open question: two agents first seeing a surface at the same moment can't read each other's latest chunk, so simultaneous co-observation rests on what exists in memory and in the mesh
- Relevance (reader), long-horizon memory: it moves appearance memory out of the context window into an addressable store with a fixed per-token read cost, but the address comes from an engine-supplied mesh. It does not remember dynamics or state (the explicit world holds those) and does not help a world model that must infer geometry itself
- Relevance (reader), graphics: effectively a neural texture of compressed attention features on a multi-scale, normal-split cell grid in object space, with mip-like selection by pixel footprint, filled and read through rasterization

## Related

- related [[bruce2024genie]]: cited as an interactive video world model; M2R instead takes geometry and state from an explicit world and only renders appearance
- related [[alonso2024diffusion]]: not cited; DIAMOND's few-frame context is the kind of short memory that a surface-indexed store targets
- related [[hafner2025scalable]]: not cited; its authors report short world-model memory as a limitation
- related [[spaitialteam2026echo]]: not cited; another explicit-3D route to persistent worlds (Gaussian splats from capture), with no numbers to compare

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
