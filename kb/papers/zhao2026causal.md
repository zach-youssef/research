---
id: zhao2026causal
title: "Causal Forcing++: Scalable Few-Step Autoregressive Diffusion Distillation for Real-Time Interactive Video Generation"
authors: [Min Zhao, Hongzhou Zhu, Kaiwen Zheng, Zihan Zhou, Bokai Yan, Xinyuan Li, Xiao Yang, Chongxuan Li, Jun Zhu]
year: 2026
venue: arXiv preprint
url: https://arxiv.org/abs/2605.15141
arxiv: 2605.15141
doi:
pdf_sha256: 10fe20f307b8373a83e275547c6b642e85a76fd80c9298c66eb7d78a630720d3
tags: [video-generation, autoregressive, diffusion, distillation, consistency-distillation, self-forcing, real-time, world-model]
area: world-models
area2:
status: read
read: 2026-12-03
---

# Causal Forcing++: Scalable Few-Step Autoregressive Diffusion Distillation for Real-Time Interactive Video Generation

## TL;DR

Initializes a few-step autoregressive (AR) video student by causal consistency distillation (online,
no stored teacher trajectories) before DMD; on Wan2.1-1.3B, frame-wise 2-step scores VBench total
84.14 (chunk-wise 4-step Causal Forcing 84.04) at half the first-frame latency, ~4× cheaper Stage 2.

## Problem

Few-step AR video distillation has mostly worked chunk-wise (typically 3 latent frames) with 4 steps,
which responds coarsely and slowly; the paper targets frame-wise AR with 1-2 steps (Sec. 1, Sec. 3,
p. 1, p. 4). There the bottleneck is how the few-step student is initialized before asymmetric DMD:
ODE distillation from a bidirectional teacher (CausVid, Self Forcing) has the wrong target, the
multi-step AR model used directly cannot do few steps, and Causal Forcing's ODE distillation from an
AR teacher needs a stored multi-step trajectory per training sample (Sec. 3.1, pp. 4-5).

## Method

Version read: arXiv v4 (online 4 Oct 2026; v1 14 May 2026), under CC BY 4.0 per its abstract page.
Pages are headed "Technical Report". Tsinghua, ShengShu, Renmin University. 18 pages, no appendix.
Code pointers: github.com/thu-ml/Causal-Forcing and github.com/shengshu-ai/minWM (Abstract, p. 1).

**Three stages** (Sec. 2.2, Sec. 3.2, Fig. 1, p. 3, p. 4, p. 7):
1. Multi-step AR diffusion model, fine-tuned from the bidirectional base by teacher forcing (clean
   ground-truth past frames). It is the AR teacher.
2. Few-step initialization of the AR student. Causal Forcing: ODE regression. This paper: causal CD.
3. Asymmetric DMD with student self-rollout; teacher and critic bidirectional (Self Forcing's stage).
Stages 1 and 3 are Causal Forcing's, unchanged; only Stage 2 differs.

**What is distilled from what:** Stage 2 distils the AR teacher into an AR student on real videos;
Stage 3 distils the bidirectional model's distribution into that student on its own rollouts.

- **Causal ODE (the replaced stage):** store states x_t^i and endpoints x_0^i of the AR teacher's
  PF-ODE and regress G(x_t^i, x_gt^<i, t) onto x_0^i (Eq. 1, p. 6).
- **Causal CD:** noise a ground-truth frame to x_t^i, take one teacher ODE step to x̂_(t−Δt)^i given
  the ground-truth prefix, and minimise w(t)·d(G_θ(x_t^i, x_gt^<i, t), G_θ⁻(x̂_(t−Δt)^i, x_gt^<i,
  t−Δt)), θ⁻ an EMA copy without gradient (Eq. 3, p. 6). G(x,·,t) = x − t·v_θ (Eq. 4, p. 6).
  Both aim at the AR-conditional flow map f: (x_t^i, x_gt^<i, t) → x_0^i (Eq. 2, p. 6).
- **Causal DMD (studied, rejected):** DMD with teacher, critic and student all AR and teacher-forced
  (Eq. 6-7, Sec. 3.4.1, p. 8).
- **Settings:** Wan2.1-1.3B; 480×832, 81 frames, frame-wise AR. Causal CD: squared norm, 48
  discretized timesteps, Euler solver. Stage 3 samplers: 4-step t = 1, 0.9375, 0.8333, 0.625;
  2-step t = 1, 0.8333; 1-step. Below 4 steps the first latent frame keeps 4 steps and the other 20
  latent frames use 2 or 1 (the trick of ASD, used in Stage 3 only). Stages 1-2 train on 80K videos
  including OpenVid samples, Stage 3 on VidProM; 20K / 5K / 1K steps, batch 64. All models are
  1.3B except Stage 3's real score (Wan2.1-14B). Other hyperparameters are Causal Forcing's
  (Sec. 4.1, p. 10).
- **Action-conditioned variant:** camera poses as actions (Genie 3 style): dataset annotated with
  WorldPlay, Wan2.1-1.3B fine-tuned into a bidirectional pose-conditioned model with PRoPE, then
  distilled with Causal Forcing++ into a chunk-wise 4-step generator (Sec. 3.3, p. 7).
- **Versus APT2:** APT2 also initializes with teacher-forcing CD, but is GAN-based, has no
  bidirectional teacher or temporal KV cache, and is not open source, so not compared (Sec. 3.4.2,
  p. 10).

## Assumptions

- A1: a pretrained bidirectional video diffusion model (Wan2.1-1.3B, with Wan2.1-14B as Stage 3's real score) is available, and a multi-step AR teacher is first fine-tuned from it by teacher forcing (Sec. 4.1, p. 10)
- A2: causal CD's flow-map equivalence holds for an optimal model, up to the error of a p-th order ODE solver at small timestep gaps (Eq. 5, Sec. 3.2, p. 6)
- A3: Stages 1-2 train on about 80K videos and Stage 3 on VidProM, with ground-truth video available for teacher-forced distillation (Sec. 4.1, Sec. 3.2, p. 6, p. 10)
- A4: the task is short text-to-video at 480×832, 81 frames (21 latent frames) (Sec. 4.1, p. 10)
- A5: quality means VBench and VisionReward as set up in Causal Forcing, with its 100 prompts for VisionReward and dynamic degree (Sec. 4.1, p. 10)
- A6: latency and throughput are measured on one A800 GPU without VAE time (Sec. 4.1, p. 10)
- A7: in the 1- and 2-step settings the first latent frame is still sampled with 4 steps (Sec. 4.1, p. 10)
- A8: the initialized student is then trained by asymmetric DMD with self-rollout and a bidirectional teacher (Sec. 3.2, p. 7)

## Claims

- C1: Causal ODE distillation and causal CD target the same AR-conditional flow map of the teacher;
  the optimal CD model differs from it by O((Δt)^p) for a p-th order solver [A2]
  (Eq. 5, Sec. 3.2, p. 6)
- C2: At the 80K-video scale, causal CD cuts Stage 2 cost (data curation plus training) from about
  11,600 to 2,900 A800 GPU-hours (about 4×) and extra storage from about 1,900 GiB to zero, needing
  one online teacher ODE step per iteration instead of a full trajectory (e.g. 48 steps) per sample
  [A1, A3] (Sec. 3.2, Table 2, p. 6, p. 14)
- C3: Frame-wise 2-step Causal Forcing++ scores VBench total 84.14, quality 84.89, VisionReward
  6.661, above chunk-wise 4-step Causal Forcing (84.04, 84.59, 6.326), Self Forcing (83.74, 84.48,
  5.820) and CausVid (81.33, 83.98, 5.741) [A1, A3, A4, A5, A7, A8] (Table 1, p. 11)
- C4: The same 2-step model is below Causal Forcing on semantic (81.13 vs 81.84), dynamic degree
  (64 vs 68) and instruction following (51 vs 56) [A1, A3, A4, A5, A7, A8] (Table 1, p. 11)
- C5: Frame-wise Causal Forcing++ has 0.27 s first-frame latency against 0.60 s for all three
  chunk-wise 4-step baselines, the same at 1, 2 and 4 steps since it is set by the 4-step first
  frame [A4, A6, A7] (Table 1, Sec. 4.1, pp. 10-11)
- C6: Throughput is 20.7 / 14.1 / 8.69 FPS at 1 / 2 / 4 steps against 10.4 FPS for each chunk-wise
  4-step baseline, so frame-wise 4-step is slower than they are [A4, A6, A7] (Table 1, p. 11)
- C7: Frame-wise 4-step scores total 84.10, quality 84.94, semantic 80.75, dynamic 71,
  VisionReward 6.798, instruction 47; 1-step scores 83.35, 84.50, 78.75, 66, 5.412, 38, with total
  below Self Forcing and Causal Forcing [A1, A3, A4, A5, A7, A8] (Table 1, p. 11)
- C8: Frame-wise 2-step, causal CD vs causal ODE initialization: total 84.14 vs 83.77, quality
  84.89 vs 84.42, semantic 81.13 vs 81.19, dynamic 64 vs 57, VisionReward 6.661 vs 6.224,
  instruction 51 vs 46 [A1, A3, A4, A5, A7, A8] (Table 2, p. 14)
- C9: Frame-wise 4-step, CD vs ODE: 84.10 / 84.94 / 80.75 / 71 / 6.798 / 47 against 83.78 / 84.90 /
  79.28 / 75 / 6.435 / 42 (same metric order as C8; ODE has more motion)
  [A1, A3, A4, A5, A8] (Table 2, p. 14)
- C10: Frame-wise 1-step, CD vs ODE: 83.35 / 84.50 / 78.75 / 66 / 5.412 / 38 against 83.06 / 83.88 /
  79.77 / 46 / 5.464 / 40: CD is better on total, quality and dynamics, ODE on the other three
  [A1, A3, A4, A5, A7, A8] (Table 2, p. 14)
- C11: Before Stage 3, causal CD also scores higher VBench than causal ODE (about 81.5 vs 80.1,
  read off the figure; step setting not stated) [A1, A3, A4, A5] (Fig. 3a, p. 7)
- C12: Self-Forcing-style ODE initialization from a bidirectional teacher breaks frame-level
  injectivity, so it regresses to a conditional mean and gives blurred students
  [A1] (Sec. 3.1, p. 4)
- C13: Frame-wise, that initialization gives total 78.87 / 79.44 / 79.82 and dynamic 0 / 0 / 2 at
  1 / 2 / 4 steps, lowest total in each; Stage 2 costs 5,000 GPU-hours and 1,500 GiB
  [A1, A3, A4, A5, A7, A8] (Table 2, p. 11, p. 14)
- C14: Using the multi-step AR model directly as initialization gives total 80.54 / 82.43 / 83.41,
  dynamic 0 / 8 / 62, VisionReward 1.101 / 3.645 / 5.166 and instruction −14 / 16 / 30 at
  1 / 2 / 4 steps: DMD alone does not make up for missing few-step ability
  [A1, A3, A4, A5, A7, A8] (Table 2, Sec. 4.2, p. 11, p. 14)
- C15: Causal DMD initialization (same 2,900 GPU-hours as CD) gives total 82.34 / 83.73 / 83.49 and
  VisionReward 4.868 / 6.108 / 6.309 at 1 / 2 / 4 steps, about 0.5 below causal CD's VisionReward
  and total below causal ODE's in all three; dynamic degree beats CD only at 2 steps (69 vs 64)
  [A1, A3, A4, A5, A7, A8] (Table 2, Sec. 4.2, p. 12, p. 14)
- C16: At Stage 2, causal DMD gives sharper first frames than causal CD but drifts quickly in later
  ones and scores lower VBench (about 79.5 vs 81.5, read off the figure)
  [A1, A3, A4, A5] (Fig. 5a, Sec. 3.4.1, pp. 8-9)
- C17: The authors' explanation, argued intuitively and not measured: reverse-KL DMD is
  mode-seeking, so history drift moves most of its mass into bad regions, while forward-KL CD is
  mode-covering and less sensitive [] (Fig. 5b, Sec. 3.4.1, p. 9)
- C18: Causal Forcing++ distils a camera-pose-conditioned bidirectional model into a chunk-wise
  4-step action-conditioned world model (qualitative examples only); frame-wise 2-step for it is
  left to future work [A1] (Sec. 3.3, Fig. 4, pp. 7-8)
- C19: The paper claims to be the first to reach performance comparable to or better than prior
  SOTA in the frame-wise 2-step setting, at 50% lower latency
  [A1, A3, A4, A5, A6, A7, A8] (Sec. 5, p. 12)
- C20: The paper asserts causal CD gives a stronger few-step student than causal ODE because pairing
  adjacent timesteps shrinks the per-step optimization gap from the whole t → 0 interval to Δt, an
  easier target; this mechanism is argued, citing bidirectional distillation, not isolated by an
  experiment [A1] (Sec. 1, Sec. 3.2, p. 2, pp. 6-7)
- C21: The paper asserts causal CD's advantages over causal ODE (efficiency and quality) are
  structural and apply uniformly to chunk-wise and frame-wise settings; its CD-vs-ODE ablation
  (Table 2) is frame-wise only [A1, A3] (Sec. 3.2, Sec. 4.2, p. 6, p. 11)
- C22: Causal ODE's stored trajectories must be regenerated whenever the teacher, data distribution
  or chunk-size configuration changes [A1] (Sec. 3.1, Sec. 3.2, pp. 5-6)
- C23: Qualitatively, after DMD, Self-Forcing-style ODE initialization already collapses chunk-wise
  at 4 steps, is worse frame-wise at 4 steps and breaks down frame-wise at 1 step
  [A1, A4, A7, A8] (Fig. 2, Sec. 3.1, pp. 4-5)
- C24: Qualitatively, after DMD, the gap between multi-step AR initialization and causal ODE
  initialization is moderate chunk-wise 4-step, larger frame-wise 4-step and largest frame-wise
  1-step, where the former nearly collapses [A1, A4, A7, A8] (Fig. 2, Sec. 3.1, p. 5)

## Implementation notes

- CD weight w(t), EMA decay of θ⁻, learning rates, CFG in the teacher step, DMD details and how the 48 timesteps are spaced are not stated; the paper defers to Causal Forcing (arXiv 2602.02214) and its released code (source: Sec. 4.1, p. 10)
- The code repositories were not opened or checked (source: Abstract, p. 1)
- The 1-step sampler's timestep is presumably t = 1 (source: assumption)
- Stage 2 is one training run shared by the 1-, 2- and 4-step settings, but causal ODE is "trained under the 4-step setting" while causal CD learns the whole flow map (source: Sec. 4.2, p. 11)
- The batch size of 64 is given once for all stages; hardware count is not stated (source: Sec. 4.1, p. 10)
- Wan2.1 plays at 16 FPS, so of the rows in Table 1 only 1-step (20.7) exceeds playback rate on an A800, and before VAE time (source: assumption, 16 FPS is from Wan2.1's usual setup)

## Limitations / open questions

- The paper has no limitations section; the one stated future item is the action-conditioned frame-wise 2-step model (Sec. 3.3, p. 7)
- Reader: "causal CD matches or surpasses causal ODE across all step settings" does not hold per metric: ODE is higher on 1-step semantic, VisionReward and instruction, 2-step semantic (by 0.06) and 4-step dynamic (Table 2, Sec. 4.2, pp. 11-12, p. 14)
- Reader: Sec. 4.2 says 4-step AR-diffusion initialization (VisionReward 5.166) is far below all explicit few-step initializations, but Self Forcing ODE initialization scores 3.675 (Table 2, p. 11, p. 14)
- Reader: the "after asymmetric DMD" bars of Fig. 3a and Fig. 5a appear to be Table 2's 1-step rows (about 83.35, 83.06, 82.34), CD's largest total margin over DMD init (p. 7, p. 9, p. 14)
- Reader: the abstract's margins over Causal Forcing (+0.1 total, +0.3 quality, +0.335 VisionReward) leave out the three metrics where it is lower; "50%" latency is 0.27 vs 0.60 s (Table 1, p. 11)
- Reader: the latency comparison changes AR unit (chunk to frame) and keeps a 4-step first frame; it is not a gain from fewer steps (p. 10)
- Reader: the 4× saving is Stage 2 only, and Self Forcing's ODE stage (5,000 GPU-hours) is only about 1.7× causal CD's 2,900 (Table 2, p. 14)
- Reader: no error bars, seeds or user study; VBench total gaps of 0.04-0.1 separate several rows; nothing is measured beyond 81 frames, so long-rollout drift is untested (Table 1, Table 2, p. 11, p. 14)
- Reader: this paper's Self Forcing row (10.4 FPS, 0.60 s, total 83.74) is not Self Forcing's own report (17.0 FPS, 0.69 s, 84.31 on an H100, from that paper's note, huang2025self C1 and C2, not on main yet); GPU and VAE timing differ, so do not mix the numbers (Sec. 4.1, Table 1, pp. 10-11)
- Reader: causal CD vs causal ODE is measured frame-wise only (Fig. 3's setting is not stated); M2R ([[shin2026remember]]) uses causal CD with chunks and 4 steps, where the advantage is asserted (C21) but unmeasured (Sec. 3.2, Table 2, p. 6, p. 14)
- Reader: Fig. 3b draws a small non-zero storage bar for causal CD, while the text and Table 2 give zero (p. 6, p. 7, p. 14)
- Open question: does causal CD's advantage hold with actions, longer rollouts or a larger model? Only 1.3B text-to-video is measured

## Related

- related [[shin2026remember]]: M2R makes its renderer causal and four-step "following Causal Forcing++" (its Sec. 4.3): teacher forcing, then 500 iterations of causal CD, then Self Forcing (its App. E, Table A5), with 2-latent chunks rather than frame-wise and 2-step sampling at noise levels 1 and 0.625, not this paper's 1 and 0.8333; its two-vs-four-step finding is [[shin2026remember#C22]] and its speed [[shin2026remember#C5]]
- Self Forcing (huang2025self, not on main yet): supplies Stage 3 (self-rollout DMD) and is a baseline; this paper replaces its bidirectional-teacher ODE initialization
- related [[hafner2025scalable]]: not cited; shortcut forcing is another route to 4-step AR world-model sampling, trained directly rather than distilled ([[hafner2025scalable#C18]])
- related [[alonso2024diffusion]]: not cited; a 3-step diffusion world model where one step blurs unpredictable motion by averaging ([[alonso2024diffusion#C5]])
- related [[bruce2024genie]]: not cited (Genie 3, not that paper, is); an earlier action-conditioned world model at about 1 FPS ([[bruce2024genie#C8]])
- related [[spaitialteam2026echo]]: not cited; an interactive-world announcement with no latency or metrics to compare

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
