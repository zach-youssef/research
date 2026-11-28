---
id: 2026-11-27-gw-couplings
title: Gromov-Wasserstein couplings between gunbird and s1945 sprite trajectories: role pairing and solver cost
claims: [fickinger2022cross#C2, fickinger2022cross#C10]
assumptions: [fickinger2022cross#A3, fickinger2022cross#A4, fickinger2022cross#A5, fickinger2022cross#A6, fickinger2022cross#A9]
status: abandoned
gpu: no
budget_wall_min: 120
budget_downloads_mb: 100
ci_smoke: true
approved: zyoussef 2026-11-27
---

# Gromov-Wasserstein couplings between gunbird and s1945 sprite trajectories: role pairing and solver cost

## Hypothesis

GWIL's guarantee is optimality up to isometry: when two MDPs are related by isometries that
preserve reward, dynamics and start states, minimising GW to an expert gives a policy isomorphic
to an optimal one, without knowing the isometry (C2, under A3, A4, A5, A9). The mechanism is
that the GW coupling recovers the correspondence from within-space distances alone. Gunbird
and Strikers 1945 run on the same Psikyo board with the same genre mechanics (one player ship,
its shots, enemies, enemy bullets, pickups) and different art and tile codes, so they are the
closest thing to an isometric pair two real games give. We expect a GW coupling between their
type-agnostic sprite point clouds (position, velocity, size; no tile codes) to put clearly more
than chance mass on same-role sprite pairs, about as much as a coupling between two windows of
the same game does. This tests C2's premise and mechanism on two near-isometric real games
(how far the correspondence survives when A3 holds only approximately), not its conclusion about
the optimality of a learned policy: no imitation learner is trained (that is deferred until this
shows pairing, per the design's row for A7 and A8).

GWIL also states that its cost is dominated by computing the coupling, which depends on the
number of time steps and not on the state-action dimension (C10, under A6). We expect the
coupling time of GWIL-style time-step couplings to grow at least linearly with the window length
T and to stay flat (within 2x) as the state-action dimension grows 16-fold.

## Success criteria

- fickinger2022cross#C2: supports if role_pairing_kappa >= 0.3 and the 95% CI low of role_pairing_kappa >= 0.1 and role_pairing_perm_p < 0.01 and control_kappa >= 0.3 and labelled_mass >= 0.8; contradicts if the 95% CI high of role_pairing_kappa < 0.1 and control_kappa >= 0.3 and labelled_mass >= 0.8; otherwise inconclusive.
- fickinger2022cross#C10: supports if coupling_time_slope >= 1.0 and dim_time_ratio >= 0.5 and dim_time_ratio <= 2.0; contradicts if coupling_time_slope < 0.5 or dim_time_ratio < 0.33 or dim_time_ratio > 3.0; otherwise inconclusive.
- tolerance role_pairing_kappa: 0.02
- tolerance role_pairing_perm_p: 0.005
- tolerance control_kappa: 0.02
- tolerance labelled_mass: 0.01
- tolerance coupling_time_slope: 0.3
- tolerance dim_time_ratio: 25%

The tolerance on `role_pairing_kappa` applies to its CI bounds too. The run is deterministic
given the seeds (fixed subsamples, a deterministic solver and initial coupling), so the role
tolerances only absorb floating-point differences; the timing tolerances absorb machine load on
the same Mac.

Metric definitions (all computed by the run; the names are the `results.json` names):
- `role_pairing_kappa`: per window pair, the coupling u (n x n, total mass 1) is summed into a
  role confusion matrix M[r, s] over the pairs whose two sprites both have a role label,
  renormalised to mass 1; with marginals a = M 1 and b = M^T 1, accuracy is trace(M), chance is
  a . b (the accuracy of the independent coupling a b^T), and kappa = (accuracy - chance) /
  (1 - chance). The metric is the mean over the 9 Psikyo window pairs (n = 9), with a 95%
  percentile bootstrap CI over the pairs (10,000 resamples, seed 0). Kappa is 0 for a coupling
  that ignores roles and 1 for one that pairs only same roles.
- `role_pairing_acc` (reported, not in a criterion): the mean accuracy trace(M), the design's
  metric, beside its mean chance a . b. The design's raw thresholds (0.6 and 0.4) are replaced
  by kappa because bullets dominate the sprite counts, so chance accuracy can already be near
  0.5; see Method.
- `role_pairing_perm_p`: permutation test of the mean kappa over the 9 pairs: the couplings
  stay fixed and the role labels of the s1945 side are permuted among its sampled sprites,
  independently per pair, 999 times (seed 1); p = (1 + #{null mean kappa >= observed}) / 1000.
  This is the stand-in negative control (below).
- `control_kappa`: the same mean kappa for the positive control, 9 pairs of disjoint windows of
  the same game (below). If GW cannot pair roles within one game, these features and distances
  can't speak to cross-game pairing, so the C2 verdict is inconclusive.
- `labelled_mass`: the smallest, over the 27 couplings, of the coupling mass on pairs whose two
  sprites both have a role label. Below 0.8 the role tables cover too little to score.
- `coupling_time_slope`: least-squares slope of log(coupling seconds) on log(T) for T in
  {125, 250, 500, 1000}, at the middle dimension (K = 16), each point the median of 3
  repetitions.
- `dim_time_ratio`: at T = 1000, the median coupling seconds at the largest dimension (K = 64)
  divided by that at the smallest (K = 4).
- Reported, not in a criterion: `gw_cost` per arm (the GW objective at the solution: the
  isometry failure measured directly, Psikyo pair against the same-game control),
  `swap_mass` (coupling mass on player shot <-> enemy bullet pairs, the confusion an
  up/down symmetry would cause), `distance_time_share` (distance-matrix seconds over distance
  plus coupling seconds) for the Euclidean and the Hungarian set distance, `solver_iterations`,
  and the per-pair kappa values.

## Method

**Abandoned (the user, 2026-11-28).** The plan won't be run. The user decided against further
role labelling: the role gallery stopped at 87.2% of gunbird's sprite instances and none for
s1945 (X3, `experiments/2026-11-27-sprite-grouping`), so the role-scored C2 arm cannot reach the
`labelled_mass >= 0.8` its criterion needs. GW coupling returns later as an unsupervised baseline
inside X4a's evaluation, judged by the same human-rated embedding atlas as the learned encoder.
The code in `src/` is kept for X4a to reuse; no full run was made and there are no results.

**Inputs.** The harness's random-play captures of gunbird and s1945 (harness main b3cd7ad,
`random-play-v1 seed=0`, 36,000 frames each at 59.29 fps, native 320 x 224, exported with
`--frameskip 1 --sprites yes`), read from `$GTH_SHARDS` (default
`~/code/.supervisor/scratch/attract-capture/shards`). They are ROM-derived and never committed;
`run.sh` checks each shard's sha256 against the values committed in `src/` (fixed when the code
is written) and stops if they differ. Only the sprite members (`sprite_offsets.npy`,
`sprites_*.zst`, decoded with `zstandard` and the documented 18-byte record dtype) and
`meta.json` are read; no pixels, no RAM. The two shards share the same scripted input sequence
(same script, seed and action space), which is noted but not used. The attract captures are not
used: their windows mix title screens and demo play, which only RAM could tell apart.

**Windows.** Each shard splits into 9 disjoint windows of 4,000 frames (frames 4000k to
4000k + 3999, k = 0..8), sampled every 4th frame: 1,000 steps at frameskip 4, as designed.

**Points and roles (C2 arm).** A point is one visible hardware sprite (flag bit 2) in one
sampled frame, with type-agnostic features: box centre (x, y), velocity (vx, vy) in pixels per
frame, and box size (w, h). The tile code and palette are never features. Velocity comes from
matching the frame's sprites to the previous frame's (f - 1) by Hungarian assignment on centre
distance among sprites of the same box size, gated at 16 pixels; unmatched sprites get zero
velocity (the fraction is reported). Sprites are not grouped into objects: a multi-sprite
object contributes several points with the same velocity, which keeps this experiment
independent of X3's grouping rule. Per window, n = 1,000 points are drawn uniformly without
replacement (seed = 100 * arm + k for window k). Per pair, the features of both sides are
z-scored with the pooled mean and standard deviation of the union (one board and one screen,
so no per-game rescaling hides a difference), and each side's within-space cost matrix is the
Euclidean distance between its points.

**Coupling.** POT's `ot.gromov.gromov_wasserstein` (square loss, uniform weights, the default
product initial coupling, conditional gradient with exact OT line steps, as GWIL used: no
entropic regulariser, C10's setting; max 1,000 iterations, tolerances at POT's defaults). The
design said entropic GW; the exact solver is chosen because C10 is stated for it and it needs
no epsilon to tune. Arms:
- **Psikyo pair:** gunbird window k with s1945 window k, k = 0..8.
- **Positive control:** gunbird window k with gunbird window (k + 1) mod 9 for k = 0..3, and the
  same for s1945 for k = 0..4 (9 pairs, every pair disjoint in time).
- **Negative control (stand-in):** the role-label permutation null of `role_pairing_perm_p`.

**Why no cross-board arm now.** The design's negative arm is gunbird against gunhed (PCE, yoko,
different weapon system), and its criterion's contradiction branch needs both arms. Gunhed has
no sprite labels yet (the PCE decoder is later), so that arm is staged for a follow-up plan once
labels exist, with its own fixed criterion, rather than kept here as an arm that can't run. The
stand-ins the captures allow were weighed: time reversal and screen mirroring are isometries of
these features, so GW gives bitwise the same coupling (that is a correctness check, below, not a
control); shuffling time doesn't change a point cloud with no time coordinate; attract against
random-play of the same game is a second positive control, not a negative one. The label
permutation null is the honest negative control available: it says whether the coupling's role
agreement exceeds what its marginals produce, which is what "above chance" means. Without the
cross-board arm, this plan can support or contradict "GW pairs roles between near-isometric
games", but not the design's "and not between dissimilar ones".

**Role labels and the dependency on X3.** Roles are targets for scoring only, never inputs:
`player`, `player_shot`, `enemy`, `enemy_bullet`, `pickup`, `other` (HUD, text, explosions and
effects). Hardware sprites carry a tile code and palette, not a role, so the run needs one table
per game, `(code, palette) -> role`, covering at least 90% of the visible sprite instances in
that game's random-play capture (instance-weighted). Codes outside the table are unlabelled:
they are still GW points (the solver sees everything), and are left out only when scoring.
- Preferred source: X3's labelling session (exp-sprite-grouping), if its approved plan has the
  user label both gunbird and s1945 with roles: its labelled boxes give each covered
  `(code, palette)` its majority role, and the user fills the most frequent remaining codes in
  the same tool. The supervisor can fold this into X3's labelling brief so the user labels once.
- Otherwise, X6's run starts with a labelling step: `src/label_roles.py` writes, under `runs/`,
  a gallery of one example crop per `(code, palette)` (from the shard's own frames), sorted by
  instance count, and the user assigns a role to each until 90% of instances are covered. The
  design estimates minutes per game (Section D1); with Psikyo's animated tile codes, expect
  100-300 entries and 15-30 minutes per game, about 1 hour for both.
- Either way, the tables (tile numbers and role names only, nothing ROM-derived) are committed
  as `src/data/roles_gunbird.json` and `src/data/roles_s1945.json` before the full run, so the
  `inputs` fingerprint covers them. X6 does not need X3's grouping rule or its results: only
  the role labels. The run waits for the tables.

**Cost arm (C10).** GWIL-style time-step points: one window pair (gunbird and s1945 window 0),
truncated to its first T steps, T in {125, 250, 500, 1000}. Each step's state-action vector is
the K visible sprites nearest the top-left in (y, x) order (sorted, so list order can't matter),
each as (x, y, vx, vy, w, h), zero-padded to K, plus the step's action (the 8-way direction as a
unit vector, zero for neutral, and the shot and bomb bits), so d = 6K + 4 for K in {4, 16, 64}
(d = 28 to 388, a 14-fold range), with d = d^S + d^A Euclidean as in A4. Weights are uniform over
the steps (A6). Timed separately: the two cost matrices (`scipy.spatial.distance.cdist`) and the
coupling (the solver above), with BLAS limited to one thread in that process, 3 repetitions per
cell, median reported. For `distance_time_share` the same is timed with the Hungarian set
distance between two steps' sprite sets (assignment on the 6 features, unmatched sprites
costing a fixed 1.0 in z-units), the design's distance, for T up to 1,000.

**Assumptions.**
- A3 (isometries preserving reward, dynamics and start states) is the condition under test, met
  only approximately and on purpose: gunbird and s1945 share board and genre, not exact
  dynamics; `gw_cost` against the same-game control says how far from isometric they are.
- A4 (d = d^S + d^A, Euclidean on raw vectors): met in the cost arm. The C2 arm breaks it on
  purpose: points are single sprites, not state-action pairs, because roles live on sprites and
  the question is whether the coupling pairs them; the features are Euclidean as in A4.
- A5 (optimal expert): not met; random play is not an expert, and no policy is learned. The
  coupling's correspondence doesn't depend on the policy being optimal; the optimality
  conclusion of C2 is out of scope (Hypothesis).
- A6 (uniform occupancy over one trajectory's steps, all distinct): met in the cost arm with
  uniform weights; repeated states (paused or static screens) are counted and reported rather
  than removed, and the C2 arm's points are uniform over each window's subsample.
- A9 (finite state-action spaces): met: every point set is finite.

**Correctness checks** (`src/checks/`, run first by `./run.sh` and `./run.sh --smoke`):
- `test_invariance` (Hypothesis, derandomized): applying an isometry to one side's features
  (random permutation of the points, reflection of x or y, time reversal that negates
  velocities, translation) leaves its cost matrix and the GW cost unchanged and permutes the
  coupling accordingly (to 1e-9); the sorted state vector and the Hungarian set distance are
  invariant to sprite list order.
- `test_kappa` (Hypothesis): kappa is 1 for a coupling supported on same-role pairs, 0 for any
  product coupling a b^T, and matches a direct per-pair computation on random small couplings.
- `test_velocity` (Hypothesis): the frame-to-frame matcher recovers known displacements of
  synthetic sprite lists under random list order.
- No SymPy check: no custom solver or gradient is written (POT's is used as is).

**Smoke mode** (`./run.sh --smoke`, under a minute, no shards, as CI has none): the checks, then
the whole pipeline on synthetic sprite lists from a small simulated shmup with known roles in two
variants (different tile codes, same dynamics), at n = 200 points and T up to 250, writing only
under `runs/2026-11-27-gw-couplings/smoke/`.

**Code.** All in this experiment's `src/` (numpy, scipy, POT, zstandard, hypothesis, pinned with
`==`); no domain-repo code: the shards are read from the documented format, not through the
harness package, so the run needs no harness build. Nothing vendored. No figures beyond what
the tables in `results.md` show; if one is made (per-pair kappa), it is a small PNG.

## Budget

- **Wall clock, 120 min = run 60 + reproduction 60.** The run: venv 2 min; reading the sprite
  members of two shards and matching velocities for 2 x 9,000 sampled frames, about 2 min; 27
  exact GW solves at n = 1,000 (about 2n^3 = 2e9 flops per tensor product plus a 1,000 x 1,000
  exact OT per iteration, tens of iterations: 30-60 s each), 15-27 min; the cost arm (4 lengths
  x 3 dimensions x 3 repetitions, single-threaded, dominated by the T = 1,000 cells at about
  30 s each, plus the Hungarian distances, about 10^6 small assignments), about 10 min;
  bootstrap and permutations, under a minute. About 40 min, budgeted 60 with smoke runs while
  developing. The reproduction repeats it in a fresh clone: 60.
- **Downloads, 100 MB = run 50 + reproduction 50.** numpy (about 5 MB), scipy (about 30 MB),
  POT (about 1 MB), zstandard (about 1 MB), hypothesis and its dependencies (about 1 MB): about
  40 MB of wheels for the run's venv, counted again for the reproduction's fresh `runs/` in
  case pip's cache doesn't serve them. No datasets or models are downloaded: the shards are
  already on disk (2 GB, not counted, never committed).
- **GPU: no.** Everything is CPU numpy and scipy; GW at these sizes is seconds to a minute per
  solve.
- **User time (not in the budget keys):** the role tables, about 1 hour for both games if X3's
  session doesn't produce them (Method).
