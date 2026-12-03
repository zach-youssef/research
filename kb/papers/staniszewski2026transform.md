---
id: staniszewski2026transform
title: "KV Cache Transform Coding for Compact Storage in LLM Inference"
authors: [Konrad Staniszewski, Adrian Łańcucki]
year: 2026
venue: ICLR 2026
url: https://arxiv.org/abs/2511.01815
arxiv: 2511.01815
doi:
pdf_sha256: 770542c24a9aa762ef341b85ca5eb29ed652d33abecd33f9321368a72688975b
tags: [kv-cache, compression, transform-coding, pca, quantization, entropy-coding, llm, inference, long-context]
area: memory
area2:
status: read
read: 2026-12-03
---

# KV Cache Transform Coding for Compact Storage in LLM Inference

## TL;DR

KVTC compresses LLM KV caches for storage: a once-fitted cross-layer PCA, DP-chosen bit widths and
DEFLATE, leaving recent and first tokens raw. About 20× keeps five benchmark scores of three 8–12B
base models within 1 point of vanilla or above; reasoning-model coding scores drop at that ratio.

## Problem

Stale KV caches of multi-turn conversations occupy GPU memory, must be offloaded, or are recomputed
(Sec. 1, pp. 1-2). Inference-time compression (quantization, eviction, pooling, layer sharing) is
brittle at high ratios and seldom uses the low-rank structure of KV tensors; CacheGen reaches at
most 8.6× against 16 bit, and SVDq and xKV need an SVD per prompt (Sec. 1, p. 2).

## Method

Version read: arXiv v2 (11 Mar 2026), "Published as a conference paper at ICLR 2026", CC BY 4.0 per
the abstract page. NVIDIA and University of Warsaw.

- **Scope:** storage and transfer only. Decoding attends to decompressed caches; compression runs
  between prefill and decoding or after decoding, on GPU or CPU (Sec. 3, p. 5).
- **Motivation:** heads' keys, and less so values, become similar after an orthogonal (Procrustes)
  alignment, from typically below 0.2 cosine before (Eq. 1, Fig. 3, pp. 2-3).
- **Left uncompressed:** the w = 128 newest tokens and s = 4 oldest (attention sinks) (Sec. 2, p. 3);
  the ratio formula counts the 4 sinks as stored in FP8 (App. B.15, p. 45).
- **Calibration (once per model; the bit allocation once per model and ratio, Sec. 3, p. 5):** sample token positions from calibration caches (sinks excluded),
  remove rotary position from keys, concatenate all l layers × h heads into p = l·h·d_head features;
  keys and values separately. Centre and take a randomized SVD (8 iterations), giving mean μ and
  basis V (Eq. 2-3, Sec. 3.1, App. B.1, p. 5, p. 29).
- **Data:** 160K tokens (Llama, Mistral NeMo, Minitron; 10K components) or 200K (Qwen; 8K), a
  50/50 mix of FineWeb (quality ≥ 0.95) and OpenR1Math, documents of 1K–32K tokens, about half the
  tokens from documents under 8K (Sec. 4, App. B.1, p. 7, p. 29).
- **Quantization:** D = (X − μ)V, coefficient-wise. A dynamic program assigns each group of
  consecutive components a size in {1, 16, 64, 256, 1024} and a type in {none (0 bits), int2, int4,
  FP8}, minimizing squared Frobenius error under a bit budget that includes a 16-bit shift and scale
  per group. Trailing components get zero bits (Eq. 4-5, Sec. 3.2, App. B.17, p. 6, p. 47).
- **Entropy coding:** the packed bytes go through DEFLATE (nvCOMP, GPU); lossless, gain depends on
  content (Sec. 3.3, p. 6).
- **Decompression:** inverse steps; the inverse projection can run layer by layer (Sec. 3, p. 5).
- **Ratios:** `kvtcN×` means a DP target of N× before DEFLATE, against 16 bit, same target for keys
  and values; reported CR counts only compressed tokens, not the window (Sec. 4, Sec. 4.1, p. 7, p. 8).
- **Evaluation:** a multi-turn setting is simulated: prefill at full precision, then compression
  every 16 new tokens, leaving 112–128 uncompressed (Sec. 4, p. 6). Baselines: GEAR and KIVI
  (2 bit, CR 5), H2O and TOVA (eviction, up to 8×), xKV (per-prompt SVD, prefill only), FP8 (2×),
  DMS (trained eviction, published numbers) (Sec. 4, App. A.2, p. 6, p. 27). One seed, greedy,
  except the Qwen models (App. B.12, p. 43). H100 80 GB; batch 1 except Qwen and vLLM (App. A.3, p. 27).

## Assumptions

- A1: the model is a dense decoder-only Transformer, 1.5B–70B, from the Llama 3, Mistral NeMo
  (incl. MN-Minitron) or R1-distilled Qwen 2.5 families (Sec. 4, Sec. 5, p. 6, p. 9)
- A2: PCA basis and bit allocation are calibrated for that model before use, by default on a 50/50
  FineWeb and OpenR1Math mix of 160K–200K tokens (Sec. 3, App. B.1, p. 5, p. 29)
- A3: the cache is only stored in compressed form; attention runs on decompressed keys and values
  (Sec. 3, p. 5)
- A4: the newest tokens (w = 128 unless stated) and the 4 first tokens stay uncompressed
  (Sec. 2, p. 3)
- A5: positional rotation can be removed from keys before projection (Sec. 3.1, p. 5)
- A6: benchmark scores under a simulated multi-turn protocol (full-precision prefill, compression
  only after attention) stand for deployed quality (Sec. 4, Sec. 5, p. 6, p. 9)
- A7: timings are on NVIDIA H100 GPUs with nvCOMP and the authors' software stack (Table 5,
  App. B.16, p. 9, p. 46)

## Claims

- C1: Before orthogonal alignment, cosine similarity between different heads' keys (or values) is
  typically below 0.2; after it, similarity rises substantially for keys and moderately for values
  (Llama 3.1 8B, Qasper inputs) [A1] (Sec. 2, Fig. 3, pp. 2-3)
- C2: At the 16× target (17–22× after DEFLATE) every score on GSM8K, MMLU, Qasper, LITM and RULER-VT
  for Llama 3.1 8B, MN-Minitron 8B and Mistral NeMo 12B is less than 1 point below vanilla or above
  it [A1, A2, A3, A4, A5, A6] (Table 2, Sec. 4.1, pp. 7-8)
- C3: Higher targets lose on some tasks: at 32× (31–46×) MN-Minitron LITM falls 99.8 → 86.9; at 64×
  (51–95×) LITM is 90.2 / 59.5 / 95.3 (Llama / Minitron / NeMo, vanilla 99.4 / 99.8 / 99.5), while
  GSM8K stays within 1.3 points of vanilla or above [A1, A2, A3, A4, A5, A6] (Table 2, p. 7)
- C4: DEFLATE adds on average about 1.23× on top of quantization [A1, A2] (Sec. 4.1, p. 8)
- C5: On the three base models at 5×, KIVI and GEAR lose on GSM8K (1.1–4.0 points) and LITM
  (KIVI 7.6–13.5, GEAR 2.5–3.8), and H2O and TOVA at 8× lose heavily on several tasks; xKV (1–5×)
  does well except on Qasper (33.5–35.6 vs 38.2–40.4) [A1, A6] (Table 2, Sec. 4.1, pp. 7-8)
- C6: Averaged over ten further LongBench and RULER tasks, kvtc16× (18–20×) scores 59.2 / 57.3 /
  52.2 against vanilla 59.9 / 58.1 / 52.8 (Llama / Minitron / NeMo); GEAR (5×: 59.7 / 58.0 / 52.8)
  and FP8 (2×: 59.9 / 58.2 / 52.7) are higher; 32× and 64× give 58.5 / 55.6 / 51.2 and
  57.6 / 54.6 / 51.3 [A1, A2, A3, A4, A5, A6] (Table 20, App. B.13, p. 44)
- C7: Qwen 2.5 R1 1.5B on AIME24 / AIME25 / LiveCodeBench: vanilla 26.2 / 21.7 / 16.4, 8× (9×)
  25.4 / 24.2 / 16.1, 16× (18×) 27.9 / 22.5 / 13.3; AIME is a mean of 8 runs with std 2.9–6.7
  [A1, A2, A3, A4, A5, A6] (Table 3, p. 8)
- C8: Qwen 2.5 R1 7B on the same: vanilla 50.9 / 40.8 / 36.7, 8× (9–11×) 52.5 / 40.8 / 36.5, 16×
  (18–21×) 50.9 / 38.3 / 31.6; DMS at 8× has 50.0 AIME24 and 33.4 LiveCodeBench
  [A1, A2, A3, A4, A5, A6] (Table 3, p. 8)
- C9: Llama 3.3 70B split over four GPUs, each part compressed separately: MATH-500 75.6 (stderr
  1.92) vanilla, 73.2 / 74.4 / 73.2 / 72.6 at 8× / 10× / 16× / 20× targets; NIAH and LITM stay 100.0
  (w = 256 for MATH-500) [A1, A2, A3, A4, A5, A6] (Table 4, App. A.1.11, p. 9, p. 25)
- C10: Mistral NeMo 12B on one H100: compress / decompress takes 379 / 267 ms at batch 8, 8K context
  and 194 / 143 ms at batch 2, 16K; time to first token with decompression is 380 and 208 ms against
  3098 and 1780 ms for recomputing the cache, about 8× less [A1, A2, A7] (Table 5, p. 9)
- C11: vLLM + LMCache, Llama 3.3 70B FP8 on two H100s, ~64K-token contexts, 128 GiB host cache per
  GPU: with 1–10 clients kvtc16× is no faster than vanilla (TTFT at 10: 4.5 vs 3.4 s); from 12
  clients vanilla must recompute (TTFT 136.6–181.6 s) while kvtc takes 5.6–7.3 s
  [A1, A2, A3, A7] (Table 22, App. B.16, p. 46)
- C12: Calibrating a 12B model takes under 10 minutes on an H100: PCA 86 s for 160K tokens, DP at
  most 7.2 minutes per ratio on CPU (DP data capped at 32K tokens)
  [A1, A2, A7] (Sec. 3, Table 8, App. B.5, p. 5, p. 34)
- C13: The stored key and value bases (16 bit, before DP trimming) are 2.4% (Llama 3.3 70B) to 8.7%
  (Llama 3.1 8B) of model parameters: 2 × 328M for the 8B, 2 × 819M for the 70B
  [A1, A2] (Table 21, App. B.14, p. 45)
- C14: More calibration tokens lower reconstruction error; on Mistral NeMo, going 20K → 160K raises
  the five-task average from 71.6 to 72.6 at 32×, 68.6 to 70.8 at 64× and 42.3 to 51.0 at 256×; over
  these runs perplexity and key / value error correlate with that average at −0.99, −0.95, −0.94
  [A1, A2, A3, A4, A5, A6] (Table 8, Fig. 6, App. B.5, p. 4, p. 34)
- C15: The calibration domain matters at high ratios: on NeMo at 64×, FineWeb only / OpenR1Math only
  / mix give MMLU 59.9 / 63.7 / 61.4 and LITM 92.0 / 98.5 / 95.3; at 32× all are competitive; at
  256× LITM is 14.1 / 21.0 / 40.0 [A1, A3, A4, A5, A6] (Table 9, App. B.6, p. 36)
- C16: Calibrating on code only (Python, C or Assembly) degrades GSM8K (at 16×: 55.0–59.4 against
  63.5 for the mix) but keeps LITM at 95.4 or more and RULER-VT at 97.4 or more up to 64×
  (NeMo, 1K–8K calibration documents) [A1, A3, A4, A5, A6] (Table 12, App. B.6, p. 37)
- C17: Compressing the 4 sink tokens too collapses Llama 3.1 8B at 64× (GSM8K 57.2 → 1.6, MMLU
  60.7 → 9.9, LITM 90.2 → 0.0); NeMo LITM drops 95.3 → 84.8 and Minitron's 59.5 → 55.1; at 16× on
  Llama the difference is small [A1, A2, A3, A4, A5, A6] (Table 6, Fig. 4a, App. B.3, p. 3, p. 32)
- C18: A larger uncompressed window helps at 64×: from w = 1 to 64, Llama LITM goes 68.3 → 89.8 and
  GSM8K 41.2 → 55.8, NeMo LITM 88.6 → 93.0 and GSM8K 53.0 → 62.2 (compression after every token)
  [A1, A2, A3, A5, A6] (Table 13, App. B.7, p. 38)
- C19: Replacing DP quantization with dropping trailing components is much worse at high ratios:
  Llama, w = 128, 64×: LITM 13.1 vs 99.4, MMLU 49.3 vs 60.5, RULER-VT 58.7 vs 99.8, at a lower CR
  (47–68 vs 60–88) [A1, A2, A3, A4, A5, A6] (Table 15, App. B.9, p. 40)
- C20: Concatenating more layers before PCA helps: Llama at the 16× target without DP, w = 16,
  GSM8K goes 2.5 → 13.9 → 33.3 → 49.6 → 51.6 → 52.0 and LITM 0.0 → 0.7 → 32.0 → 60.7 → 72.7 → 69.2
  for 1, 2, 4, 8, 16, 32 layers [A1, A2, A3, A5, A6] (Table 16, App. B.10, p. 41)
- C21: A PCA basis fitted per prompt, whose storage counts into the ratio, reaches only 1.0–1.1× to
  1.3–12.4× at 8×–64× targets, against 7.9–63.4× for the shared basis; when compression continues
  during generation its GSM8K falls to 28.4–31.4, though without it GSM8K is 56.7–58.3; its LITM
  stays 98.8–99.5 throughout, against 5.1–5.3 for the shared basis at 64× (Llama, no DP, w = 16)
  [A1, A3, A5, A6] (Table 18, App. B.11, p. 42)
- C22: GDeflate's ratio is within 0.1 of DEFLATE's; ANS, DEFLATE, GDeflate and Zstandard clearly beat
  no lossless stage on all tasks tested (NeMo kvtc32×: DEFLATE 34.7–42.9 vs 29.6–32.4)
  [A1, A2] (Table 14, App. B.8, p. 39)
- C23: Key and value targets can differ: on Llama, keys 32× / values 256× gives LITM 71.9 vs 48.6 and
  RULER-VT 95.9 vs 91.9 for the reverse; on NeMo (sinks compressed) the reverse keeps GSM8K 62.2 vs
  57.1 [A1, A2, A3, A5, A6] (Table 7, App. B.4, p. 33)
- C24: The authors summarize kvtc as compressing up to 20× with negligible quality loss, with 40× or
  more available for specific use cases, and as consistently outperforming inference-time baselines
  (token eviction, quantization, SVD-based methods) at higher compression ratios
  [A1, A2, A3, A4, A5, A6] (Abstract, Sec. 7, p. 1, p. 10)

## Implementation notes

- Calibration set: 8 randomized-SVD iterations; component caps 10K (Llama, NeMo, Minitron) and 8K
  (Qwen); the same basis serves all ratios, only the bit allocation changes (source: App. B.1)
- DP pseudocode and complexity O(features × bit budget × batch) (source: App. B.17)
- Ratio with window: ctx / ((ctx − w − 4)/cr + w + 2) (source: App. B.15)
- With the window counted, Table 2's main runs give 3–10× (8×), 3–17× (16×), 3–29× (32×) and 3–47×
  (64×) across the three base models and five tasks (source: Table 19)
- Whether shift and scale are fitted per token group at compression time or fixed at calibration is
  not spelled out; the text counts them in the bit budget, so per stored token is the reading used
  here (source: assumption, from Sec. 3.2)
- The basis is dense: for Llama 3.1 8B, 32,768 × 10,000 per cache, about 1.3 GB for keys and values
  at 16 bit (source: assumption, arithmetic from Table 21)
- No code release is mentioned (source: this paper)
- Baseline settings (group sizes, xKV ranks, eviction fractions) (source: App. A.2)

## Limitations / open questions

- Tasks and multi-turn use are simulated; dense decoder-only models up to 70B only (Sec. 5, p. 9)
- Calibration is about 200K tokens (160K for non-Qwen models, App. B.1) on one H100; scaling the PCA further is future work (Sec. 5, p. 9)
- Reconstruction error is only a proxy for task accuracy (Sec. 5, p. 9)
- Inference directly in PCA space and faster kernels or hierarchical PCA are future work
  (Sec. 5, pp. 8-9)
- Reader: the abstract's "up to 20×" with reasoning accuracy kept holds for AIME and (within about
  1.5 stderr) MATH-500, not LiveCodeBench, which loses 3.1 and 5.1 points at 18–21× (Table 3, p. 8);
  the text reports the coding drops only for 8× (Sec. 4.1, p. 8)
- Reader: "high accuracy at 32× and 64×" (Sec. 4.1, p. 8) does not hold for all tasks (C3, C6)
- Reader: "consistently outperforms" baselines is at higher ratios; at lower ratios FP8 and GEAR
  match or beat kvtc on some tables (C6)
- Reader, inconsistency: the Llama 3.1 8B w = 128, 64× row of Tables 13 and 15 (GSM8K 56.8, MMLU
  60.5, Qasper 40.4, LITM 99.4, VT 99.8) equals the vanilla row of Table 2 exactly and differs from
  its kvtc64× row (57.2, 60.7, 37.8, 90.2, 95.9). The protocol differs (compression every token), but
  NeMo's Table 13 row equals its Table 2 kvtc64× row. So C19's Llama w = 128 gap is doubtful in size;
  the w = 16 rows show the same direction (LITM 80.0 vs 5.1) (Table 2, Table 13, Table 15)
- Reader, inconsistency: Table 5's totals exceed the sums of their rows (e.g. 153 + 67 + 137 = 357 ms
  against 379); unexplained (Table 5, p. 9)
- Reader, unit slip: Sec. 4.1's "29 KiB/token" (Qwen 1.5B) and "131 KiB/token" (Llama 3.1 8B) are
  decimal kB under a KiB label; Table 1's 28 and 128 MiB per 1K tokens differ by the factor 1.024
- Reader, inconsistency: App. B.6 says the mixed calibration is best at 256×, but OpenR1Math alone
  has higher MMLU there (54.0 vs 52.2) (Table 9, p. 36)
- Reader: Sec. 3 quotes the basis as 2.4% of parameters, the smallest of the five models in Table 21
- Reader: main tables are one seed; xKV is applied to prefill tokens only, which the authors say
  favours it; eviction baselines' ratios are upper bounds (Sec. 4, App. A.2, p. 6, p. 27)
- Open question: nothing is tested on non-text models; whether the same cross-layer redundancy and
  ratios hold for video diffusion transformers rests on M2R's own measurements, not on this paper
- Relation to M2R (reader): M2R's 18× ([[shin2026remember#C3]]) is not a ratio from this paper and not
  its full pipeline. M2R says it is "inspired by" it (M2R Sec. 1, p. 2)
  - shared: one PCA basis fitted once over keys and values of all layers and heads, 8-bit storage,
    and keys kept without rotary position (M2R App. D, p. 18, p. 19, App. E, p. 20)
  - M2R's arithmetic: 73,728 → 8,192 components (9×) and 16 → 8 bit (2×) (M2R App. D, p. 18)
  - not in M2R's description: DP bit allocation, int2 / int4 groups, shift and scale per group,
    DEFLATE or any entropy coding (M2R Eq. A4, p. 18)
  - different in M2R: keys and values go in one vector (here two bases); inputs are standardized per
    head and coefficients scaled to unit variance (M2R Eq. A4, p. 18)
  - M2R's scheme resembles this paper's no-DP variant, which C19 finds much weaker at high ratios,
    but its ratio, data and model differ, so C19 doesn't carry over (reader's judgement)
  - unlike here (A3, storage only), M2R reads decompressed tokens as extra attention context for
    later frames, tokens that would otherwise be dropped (shin2026remember Method)

## Related

- related [[shin2026remember]]: M2R cites this as the inspiration for its 18× token compression
  ([[shin2026remember#C3]], [[shin2026remember#C16]]); it takes the PCA step with 8-bit storage, not
  DP allocation or DEFLATE
- related [[zhang2024beacon]]: shrinks the KV cache with trained tokens that the model attends to
  directly; KVTC leaves weights unchanged and compresses only for storage
- related [[mu2023learning]]: gist tokens, another trained route to storing less KV cache per prompt

## Experiments

<!-- kb:begin experiments -->
- none
<!-- kb:end experiments -->
