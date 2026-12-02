---
id: spaitialteam2026echo
title: "Introducing Echo-3 and the SpAItial app: your world, faithfully reconstructed"
authors: [SpAItial Team]
year: 2026
venue: SpAItial blog post (vendor announcement, no paper)
url: https://spaitial.ai/blog/echo-3-release
arxiv:
doi:
pdf_sha256:
tags: [world-model, 3d-reconstruction, gaussian-splatting, vendor-claims, web-source]
area: world-models
area2: graphics
status: read
read: 2026-12-01
---

<!-- Web source, no PDF. Read in full, fetched 2026-12-01 (HTML and extracted text in
papers/spaitialteam2026echo/): https://spaitial.ai/echo-3 (product page, Sec. 1) and the
announcement it links, https://spaitial.ai/blog/echo-3-release, dated 2026-10-27 (Sec. 2).
Neither links a paper or technical report; the only other outbound links are the app, API docs,
a capture guide, a Google Drive folder (gallery, not opened) and the Echo-2 post (not read). -->

# Introducing Echo-3 and the SpAItial app: your world, faithfully reconstructed

## TL;DR

Vendor announcement (no paper, no numbers): SpAItial's "physically grounded world model" turns
minutes of iPhone capture into a metric-scale Gaussian Splat scene, filling unseen regions.
Claims no visible floaters in a side-by-side with Polycam, KIRI Engine and Scaniverse; API open.

## Problem

Phone scans are incomplete: some surfaces are seen only briefly and others never (Sec. 2). Echo-3
is pitched as combining reconstruction (keep what was captured) with generation (complete what
wasn't), at real-world scale. Echo-2 (April 2026, not read) made an explorable 3D world from one
photo or panorama (Sec. 2).

## Method

Source numbering, reading order: Sec. 1 = the product page (spaitial.ai/echo-3: hero text, a
three-step "How it works", a footer blurb); Sec. 2 = the announcement post (sub-items: "A
side-by-side comparison", "Echo-3 in the Developer API", "Getting started").

The sources give no architecture, training data, training scale, model size, latency or metrics.
What they say about the system:
- Input: a phone capture made by walking slowly around a space in the SpAItial iOS app, with
  on-screen guides showing coverage; "a few minutes", no extra camera or tripod (Sec. 1, Sec. 2).
- Output: a photorealistic Gaussian Splat scene scaled to real-world dimensions, viewable in a
  browser via a shared link, with measurements possible (Sec. 1, steps 02-03). The post calls it
  "high-fidelity 3D environments" with "clean geometry" (Sec. 2).
- Behaviour: reconstructs from the capture, then fills missing regions "so they match the
  surroundings" (Sec. 2).
- Scope named: homes, classrooms, factories, equipment, outdoor spaces, multiple floors (Sec. 2).
- Access: iOS app (subscription, first month free; Android "coming soon") and the
  Developer API for every developer account; higher volume by contact (Sec. 2).
- Comparison: the same scene captured with SpAItial, Polycam, KIRI Engine and Niantic Scaniverse
  along a similar path, shown as video from matching viewpoints beside the real space; judged by
  eye (Sec. 2).
- Positioning: SpAItial "builds physically grounded world models" that generate real and imagined
  environments and "reason about their appearance and physics" (Sec. 1, footer blurb).

## Assumptions

- A1: The statements are the vendor's own, unreviewed, with no code, weights, data or paper to
  check them against (Sec. 1, Sec. 2).
- A2: The input is a deliberate, guided, slow walk-around capture with the iPhone app, a few
  minutes long, of one space (Sec. 1, Sec. 2).
- A3: The comparison is one scene, captured by a similar path in each app, judged visually from
  matching viewpoints; the vendor chose the scene and views (Sec. 2).
- A4: The output is a static Gaussian Splat scene; the pages don't describe time, actions or
  interaction beyond navigating and measuring it (reader's inference, Sec. 1).

## Claims

- C1: Echo-3 turns a few minutes of phone capture into a 3D world at real-world scale, rendered as
  a photorealistic Gaussian Splat scene. [A1, A2] (Sec. 1)
- C2: Reconstructions are metric: dimensions and distances match the real space. [A1, A2] (Sec. 2)
- C3: Echo-3 completes regions the capture missed so that they match the surroundings, while aiming
  to preserve what was captured. [A1, A2] (Sec. 2)
- C4: In one comparison scene against Polycam, KIRI Engine and Niantic Scaniverse, SpAItial gives
  sharp surfaces with no visible floaters. [A1, A3] (Sec. 2)
- C5: Echo-3 is a successor to Echo-2, which makes an explorable 3D world from one photo or
  panorama, and uses a more detailed capture to recreate real places with greater fidelity. [A1]
  (Sec. 2)
- C6: Echo-3 is available through the SpAItial Developer API to every developer account, with
  suggested uses in real estate visualisation, simulation inputs, and scene understanding and
  editing by AI agents. [A1] (Sec. 2)
- C7: Echo-3 is described as a "physically grounded world model" that combines reconstruction
  with generation. [A1] (Sec. 1, Sec. 2)

## Implementation notes

- Nothing is stated about the model's architecture, inputs beyond "phone capture" (video vs
  photos, poses from ARKit or estimated), training data or compute, or inference cost (source:
  assumption; the pages are silent, Sec. 1-2). The API's capture guide
  (docs.spaitial.ai/api/capture-worlds) would specify the input format; not read.
- Splat format, resolution and licence for the output are unstated (source: assumption).

## Limitations / open questions

- No paper, ablations, metrics, datasets or failure cases: every claim is marketing-grade and
  "faithful", "clean" and "no floaters" are not measured (Sec. 2).
- "World model" here means a 3D scene reconstructor/generator, not a learned dynamics model that
  predicts how a scene changes under actions; the pages describe no action conditioning or time
  (reader's inference, Sec. 1-2).
- Open question: for our track (game-state embedding and world models for shmups), nothing here
  is usable directly: the output is static 3D geometry of physical rooms, with no 2D game input,
  no latent state and no dynamics.
- Open question: whether a technical report appears later; none is linked as of 2026-12-01.

## Related

- related [[bruce2024genie]]: also called a "world model", but Genie is an action-conditioned
  interactive video model, while Echo-3 outputs a static reconstructed scene (Sec. 1 vs Genie's
  Sec. 2).

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
