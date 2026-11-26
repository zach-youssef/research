# Vendored: AdaWorld latent action model

From https://github.com/Little-Podi/AdaWorld at commit
`fe3701e607d025376b54aad28d04121f592ddbb3`, Apache-2.0 (`LICENSE`).

| Here | Upstream |
|---|---|
| `lam/modules/__init__.py`, `lam.py`, `blocks.py`, `embeddings.py` | `lam/lam/modules/` (unchanged) |
| `lam.yaml` | `lam/config/lam.yaml` (unchanged; the model config) |
| `lam/__init__.py` | empty, added so the upstream `lam.modules.*` imports resolve |

The files are unchanged. One runtime patch is applied by `src/features.py`, not here:
`PositionalEncoding.forward` hard-codes `.cuda()`, so it is replaced with the same sum on the
input's device (identical on CUDA; needed for the CPU smoke mode and the checks).
