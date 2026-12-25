# DFly2.1 and ExpertNet calibration, December 25, 2026

The 512-token screen retained both leading IDs at all 10,542 positions
scored on six generated answers. Russian still averaged 1.53 decode tokens
per target pass. The best calibrated policy gained only 0.10 on this panel.
Keep the existing screen and serving defaults.

## Direct head comparison

The diagnostic in [dfly_replay.md](dfly_replay.md) ran on two RTX 3090s
with the fully resident Maya-XS target, 194 and 318 experts per layer,
4K context, Q8 KV, DFly2.1 Q8_0, K=7 and no suffix copy. The single-card
attempts timed out at startup. The two-card run took about 55 s including
model load. Each answer started with a fresh prompt from the dev group
in capture_dfly.py. The tree policy below was already fixed using other
data. Each generated token was greedy. Both proposals saw the same target
state and independently applied logit correction.

Each answer supplied 254 anchors, 1,757 scored positions and 255 transitions
after prefill. The full Q6_K target head and the two-bit screen with 512
rescored candidates agreed on all three leading IDs, both leading scores
and confidence. The two columns of tau below apply to both heads. W4 uses
the first three proposals from the K=7 run. Next-token counts measure
agreement with the target on the **first** proposal at each anchor.

| Answer | W4 tau | W8 tau | W8 passes | Top 1 / 254 | Top 2 / 254 |
|---|---:|---:|---:|---:|---:|
| Python | 3.110 | 4.722 | 54 | 236 | 249 |
| JSON | 3.493 | 5.795 | 44 | 238 | 246 |
| English prose | 2.742 | 3.493 | 73 | 209 | 220 |
| Math reasoning | 2.452 | 2.833 | 90 | 195 | 219 |
| Russian | 1.527 | 1.527 | 167 | 107 | 132 |
| Chinese | 2.040 | 2.297 | 111 | 168 | 178 |

The Russian answer contained 556 Cyrillic characters and Chinese had
305 Han characters. The JSON answer drifted into English, and prose
and Chinese repeated phrases near the end. Truncating the replay to
128 tokens gave W8 tau 1.443 for Russian and 1.608 for Chinese. The sample
has one continuation per domain. It cannot bound rare shortlist errors.

Separate projection microbenchmark on one RTX 3090 at 300 W with Maya-S
contexts, median of three CUDA Graph timings of 50 replays after ten
warmups, K=7. Full head 0.767 ms, screened head 0.560 ms. Both include
activation quantization and seven correction adds using one fixed residual.
The screened time includes selection and rescore. The correction network
and remaining drafter work are excluded.

## Tap and position checks at 1d44b48ea

- The target applies Engram to the residual streams before attention on
  blocks 1, 11, 21 and 31. The final head reduces four streams by iHC
  pre-mixing and applies weighted output RMSNorm before exporting the
  3,072-wide row. See forward.cu around 5990 and 7212 and head.cu around
  205. The RMS epsilon is 1e-5 and the iHC epsilon is 1e-6.
- The draft inputs at anchor a are its embedding and that exported row at
  a-1. The normalized pair drives fuse012. The five target blocks
  25, 29, 33, 37 and 41 supply sparse KV and index selections. The
  schema checks adjacent RoPE and the sparse frequency base 1e7. Draft
  queries use absolute positions a+j. The first proposal comes from
  the anchor, with rank-128 logit correction. See dfly.cu around 360,
  720, 793 and 933. A reasoning tag passes through the same token path.
- The prompt tail supplies the initial row after any prefix restoration.
  A verify committing m tokens supplies row m-1 for the next pass.
  See dfly_loop.cpp around 217, 268 and 418. The synthetic GPU fixture
  passed 56 eager/graph comparisons and 224 greedy IDs including a parked
  second turn, K=1..7, rejection and a 4096-position ring wrap.
- On 112 sampled reconstructed Maya-S anchors, baseline cumulative
  accepted prefix length was 395. Moving the hidden one row earlier
  yielded 298. Doubling the hidden gave 398, paired epsilon 1e-6 gave
  402, and query-only RoPE shifts of -1 and +1 gave 399 and 402.
  These local controls have no independent training-time hidden oracle.
  They do not justify a change to the serving tap.

## Sequential policy evaluation

Seven archived W12 D3S Maya-S continuations contributed 256 generated
IDs each. The CPU reference reconstructed target contexts on the logged
history and matched 1,763 of 1,792 target argmax IDs. The replay used
the original IDs and CUDA DFly proposals on these reconstructed contexts.
The fit used code, architecture, math and tool prompts. Russian, refactoring
and bilingual prompts were held out. The Russian prompt produced English
reasoning throughout the first 256 tokens. The direct panel above is an
additional evaluation on new prompts and a different target.

| Budget | Maya-S dev linear / selected | Maya-S held-out linear / selected | Direct XS linear / selected |
|---|---:|---:|---:|
| W4 | 2.931 / 2.982 | 2.429 / 2.476 | 2.376 / 2.436 |
| W8 | 3.938 / 4.215 | 2.865 / 3.048 | 2.839 / 2.942 |

W4 selected up to three root children with gap 1.0 and unit scale.
W8 selected up to 2,2,1,2 children, gap 2.0, scales
0.75,0.75,0.75,1,0.75,0.75,0.5. In both cases suffix copy was off.
Unused nodes extend the primary path. No sibling reuses another branch's
descendants. On the direct panel fixed root top-two with five more
primary tokens scored 2.903, fixed 1,2,2,2 scored 2.661 and fixed
1,3,2,1 scored 2.680. No policy met the +0.35 gate. No live adapter
throughput or parity claim follows from this replay.

## Router calibration

The [INT8 experiment](expertnet_tree.md) used 992 generated dev anchors
and 744 held-out anchors on the same Maya-S reconstruction. On 464,256
held-out expert picks v1 scored 40.51% without history, 39.21% with the
source layer's IDs and 41.90% with the preceding layer's IDs. The refit
scored 48.45% when zeroing the learned tree term and 48.88% with it.
With 128 popular experts per layer, v1 without history covered 50,804
of 186,205 cold picks and v2 covered 37,793. With 396 per layer the
counts were 2,706 and 408 out of 30,179. Overall recall rose while
coverage of the missing experts fell.

The W01 teacher control has a different distribution. The shipped delta-3
v1 on 768 teacher rows and source blocks 1..38 reached 64.13%, 62.85%
and 64.86% respectively for no history, current IDs and preceding IDs
on the device. CUDA Graph time in microseconds per layer for T=1/4/8 was
10.665/16.082/23.922 for v1 and 11.459/16.731/24.372 for v2, including
the synthetic tree update once per graph. Only T=1 met 12 microseconds.

## Frozen routing on one RTX 3090

Maya-S with a 12.5 GiB expert budget, SMART_FREEZE=1, DFly K=7 and
suffix copy disabled produced the same 344 greedy IDs with prediction
off, v1 and v2. This includes all 256 IDs for code, the first turn,
rollback and the restored second turn, plus 24 distractor and 64 Chinese
tokens. Rollback and the second turn both reused 152 tokens. All three
arms recorded 166,655 hits in 296,512 picks (56.21%). Each predictor
issued 2,379 hints. With moves frozen, both recorded zero matched moves,
zero commits and zero evictions. This checks parity under a fixed cache.
It cannot measure whether hints improve cache admission.

The 16-thread, spread-bound STREAM Triad before and after the repeat
measured 22.15/22.66 GB/s with prediction off, 22.55/21.38 with v1 and
21.43/8.78 with v2. All missed the 50 GB/s minimum for host throughput
comparisons. The partially resident two-card Maya-S attempt stopped at
prompt growth after the first 64 IDs on 20e658749. There is no valid
two-card router throughput comparison.

## Two-card resident head verification

The [paired CUDA test](dfly_replay.md#paired-cuda-graph-timings) used the
engine at aa4094589 with the prompt growth fix 9595bb8b0, plus the isolated
timing hook from 14b1064ca. Both RTX 3090s together held all 20,992 expert
slots for Maya-XS. There were zero CPU expert picks and zero draft fallbacks.
Each of six prompts generated 24 IDs, followed by an interruption and
24 more IDs after restoring the prefix. The two heads made identical
acceptance decisions at all 82 anchors. Each matched greedy decoding on
144/144 IDs in turn one and 144/144 IDs in turn two.

| Head | Accepted / offered | Decode tokens / pass | Proposal ms | Verify ms |
|---|---:|---:|---:|---:|
| Full | 194 / 485 | 276 / 82 = 3.366 | 3.638 | 36.976 |
| Two-bit + 512 | 194 / 485 | 276 / 82 = 3.366 | 3.252 | 37.302 |

Times are mean CUDA event intervals for the same 45 paired K=7, W=8
graph replays per head. Acceptance includes short final windows. The
screen reduced mean proposal time by 0.386 ms in this run. Verifier time
also varied between processes. Host STREAM measured 20.53/16.45 GB/s
before and after, so these measurements give no end-to-end speed claim.
