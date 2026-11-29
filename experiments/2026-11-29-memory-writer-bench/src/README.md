# src

The layout is in `../plan.md` ("Code layout"); conventions live in each module's docstring.

## Caveats for results.md

Each item here is a known limitation that the results write-up must state. None of them
changes the plan's criteria.

- **The tier S and R0 oracles differ in label noise.** A death's `cause` on tier S is the true
  killer. On R0 it is the cluster overlapping the player at the lives decrement, because RAM
  gives no killer. About 15% of S deaths have a killer that doesn't overlap the player
  (`synth/generate.py`, `OVERLAP_KILLER_P`), so S labels are cleaner than R0's.
  - The leakage comparison (known-game R0 F1 minus tier S F1 > 0.15) therefore also carries
    R0's label noise.
  - The direction depends on the writer. An evidence-faithful writer scores higher against an
    overlap oracle, which inflates the gap, and a writer whose priors name the true killer
    scores lower on R0, which shrinks it. The size is small (C 0.840 vs 0.837, E 0.992 vs
    1.000 on seeds 0-47).
  - Report this next to the leakage gap. Also score S against an
    overlap-based oracle built from the summaries' `overlap` field, and report the
    difference.

## Gotchas

- Never `sort_keys` a json_schema request: llama-server's grammar follows key order, and
  sorting puts `cluster` before `op`, so only `clear` ops could finish (`clients/local.py`,
  checked by `check_clients_stub`).
