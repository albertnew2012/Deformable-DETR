# Deformable DETR — Study Plan (for someone who knows DETR cold)

> Goal: learn Deformable DETR by **diffing it against DETR**, not from scratch.
> Everything below is anchored to exact `file:line` in *this* repo, paired with the
> DETR concept you already know. Run things with the VS Code debug configs in
> [.vscode/launch.json](.vscode/launch.json) and set the breakpoints suggested in each session.

---

## 0. The one-paragraph "why"

DETR works but has two pains: (1) **slow convergence** (~500 epochs) because global
attention must learn, from uniform init, to focus on a few relevant pixels; and
(2) **weak small-object detection** because it runs on a single low-res feature map
(C5, stride 32) — full self-attention over a high-res map is O(N²) and unaffordable.

Deformable DETR fixes both with **one idea**: replace dense attention with
**Multi-Scale Deformable Attention (MSDeformAttn)**. Each query, instead of
attending to *all* HW locations, predicts a small set of **sampling offsets**
(default 4 points) around a **reference point**, on **each of 4 feature levels**,
and attends only there. Cost becomes linear in HW, multi-scale becomes affordable,
and convergence drops to ~50 epochs. Two optional add-ons — **iterative box
refinement** and **two-stage** — build on the reference-point machinery.

**Result: 50 epochs instead of 500, and multi-scale features → better small objects.**

---

## 1. What is UNCHANGED from DETR (skip these — you know them)

You can read these as "identical in spirit"; don't spend study time here.

| Concept | Where | Note |
|---|---|---|
| Set prediction + bipartite Hungarian matching | [models/matcher.py](models/matcher.py) | Same structure; only the **class cost term** changes (Session 5). |
| Box loss = L1 + GIoU | [models/deformable_detr.py:260](models/deformable_detr.py#L260) | Identical to DETR. |
| Cardinality "loss" (logged, not backprop'd) | [models/deformable_detr.py:247](models/deformable_detr.py#L247) | Identical. |
| Auxiliary losses on every decoder layer | [models/deformable_detr.py:181](models/deformable_detr.py#L181) | Same `_{i}` suffix scheme (plus a new `_enc`, Session 6). |
| ResNet backbone + frozen BN + `NestedTensor` masks | [models/backbone.py](models/backbone.py) | Same, but returns **3 levels** not 1 (Session 1). |
| Sine positional embedding | [models/position_encoding.py](models/position_encoding.py) | Same, with a tiny `-0.5` centering tweak (Session 1). |
| AdamW, StepLR, gradient clipping, distributed scaffolding | [main.py](main.py), [engine.py](engine.py) | Same shape; **param groups** differ (Session 7). |

---

## 2. The change map (the heart of it)

Seven subsystems changed. Each is a study session below. Quick index:

1. **Inputs** — single C5 → multi-scale feature pyramid (+ level embeddings).
2. **Attention** — `nn.MultiheadAttention` → `MSDeformAttn` (the core).
3. **Encoder** — reference grids, valid ratios, flattened multi-level memory.
4. **Decoder + head** — reference points, query split, box refinement.
5. **Classification** — softmax+no-object → **sigmoid focal loss**.
6. **Two-stage** — encoder proposes regions (optional).
7. **Training** — 3 param-group LRs, focal prior init, 50-epoch schedule.

---

## Session 1 — Inputs: single level → multi-scale pyramid
**Debug config:** `1. Train r50_deformable_detr`. Breakpoint: [models/deformable_detr.py:114](models/deformable_detr.py#L114) (`forward`).

| Concept | DETR | Deformable DETR | Location |
|---|---|---|---|
| Backbone return layers | `{'layer4':'0'}` (C5 only, stride 32) | `{'layer2':'0','layer3':'1','layer4':'2'}` (C3/C4/C5, strides 8/16/32) | [models/backbone.py:76](models/backbone.py#L76) |
| `input_proj` | one bare `Conv2d(2048→256,1×1)` | `ModuleList` of `Conv1×1+GroupNorm`, **plus** extra levels via `Conv3×3 stride-2+GroupNorm` | [models/deformable_detr.py:59-80](models/deformable_detr.py#L59-L80) |
| Extra level (4th) | — | built in `forward` from C5 (then from previous level) with stride-2 conv; mask re-interpolated; pos recomputed | [models/deformable_detr.py:140-152](models/deformable_detr.py#L140-L152) |
| `--num_feature_levels` | n/a | new arg, default **4** | [main.py:64](main.py#L64) |
| Sine pos embed | `y/(y[-1]+eps)*scale` | `(y-0.5)/(y[-1]+eps)*scale` (centers cell coords) | [models/position_encoding.py:45](models/position_encoding.py#L45) |
| **Level embedding** (new) | — | learned `nn.Parameter(num_levels, d_model)`, added to pos per level | def [models/deformable_transformer.py:46](models/deformable_transformer.py#L46), used [:141](models/deformable_transformer.py#L141) |

**Exercise:** at the breakpoint, inspect `len(srcs)` and each `srcs[i].shape`. You
should see 4 tensors at strides 8/16/32/64. Confirm the 4th comes from a stride-2
conv on the 3rd. Note how all levels get **flattened and concatenated** into one
long sequence in the transformer (next session).

---

## Session 2 — The core: Multi-Scale Deformable Attention
**This is the paper.** Read the pure-Python fallback first — it's the clearest spec.
**File:** [models/ops/modules/ms_deform_attn.py](models/ops/modules/ms_deform_attn.py) and [models/ops/functions/ms_deform_attn_func.py](models/ops/functions/ms_deform_attn_func.py).
**Breakpoint:** [models/ops/modules/ms_deform_attn.py:78](models/ops/modules/ms_deform_attn.py#L78) (`forward`).

### 2a. What replaces Q·Kᵀ
DETR computes attention as softmax(QKᵀ/√d)·V — a dense `Len_q × Len_k` matrix.
MSDeformAttn never forms that matrix. Instead, **from the query alone**, two linear
layers directly produce *where to look* and *how much*:

```
sampling_offsets : Linear(d_model → n_heads·n_levels·n_points·2)   # WHERE  (Δx,Δy)
attention_weights: Linear(d_model → n_heads·n_levels·n_points)     # HOW MUCH (softmax)
value_proj       : Linear(d_model → d_model)                       # the V
output_proj      : Linear(d_model → d_model)
```
[models/ops/modules/ms_deform_attn.py:55-58](models/ops/modules/ms_deform_attn.py#L55-L58)

`attention_weights` is softmax-normalized over the `n_levels·n_points` axis
([:100](models/ops/modules/ms_deform_attn.py#L100)) — so each query spreads a budget of
attention across just `4 levels × 4 points = 16` locations, **not** over all ~13k
pixels. That's the whole efficiency story.

### 2b. Reference point + offset → sample location
Two cases (this recurs everywhere):
- **2-D reference** (a point): `loc = ref + offset/[W,H]` — [:104-105](models/ops/modules/ms_deform_attn.py#L104-L105)
- **4-D reference** (a box, used with box-refine/two-stage): `loc = ref_xy + (offset/n_points)·(ref_wh·0.5)` — offsets scale with box size. [:107-108](models/ops/modules/ms_deform_attn.py#L107-L108)

### 2c. The algorithm, via the readable fallback
[ms_deform_attn_core_pytorch](models/ops/functions/ms_deform_attn_func.py#L41): for each
level, reshape `value` to an image and `F.grid_sample` (bilinear) at the sampling
locations; stack across levels; multiply by `attention_weights`; sum. That's it —
the CUDA kernel just fuses this for speed. **Read lines 41-61 line by line.**

### 2d. The clever init
`sampling_offsets.bias` is initialized so the `n_heads` heads point in evenly-spaced
compass directions, and point `i` sits `i+1` cells out — heads start by looking in
different directions at increasing radius. [:62-76](models/ops/modules/ms_deform_attn.py#L62-L76).
This is *why* it converges fast: attention starts "spread sensibly" instead of uniform.

**Exercise:** run `python models/ops/test.py` (already passes here) — it checks the
CUDA op against this exact pytorch fallback. Then at the forward breakpoint, print
`sampling_offsets.shape` → `(N, Len_q, n_heads, n_levels, n_points, 2)` and
`attention_weights.sum(-1)` → all ones.

| Complexity | DETR encoder | Deformable encoder |
|---|---|---|
| per layer | O((ΣHW)²) | O(ΣHW · n_heads · n_levels · n_points) — **linear in HW** |

---

## Session 3 — Encoder: reference grids & valid ratios
**File:** [models/deformable_transformer.py](models/deformable_transformer.py). Breakpoints: `forward` [:126](models/deformable_transformer.py#L126), `get_reference_points` [:238](models/deformable_transformer.py#L238).

- Encoder self-attn layer **is** an `MSDeformAttn` ([:197](models/deformable_transformer.py#L197)), called with query=src+pos. There is no `nn.MultiheadAttention` in the encoder anymore.
- All levels are flattened to one sequence; the model tracks structure with three tensors threaded everywhere: `spatial_shapes` (per-level H,W), `level_start_index` (offsets into the flat sequence), `valid_ratios` (fraction of non-padded H/W per image). [:148-153](models/deformable_transformer.py#L148-L153).
- **Encoder reference points** are just the normalized pixel-center grid of each level (every token attends "around itself"), scaled by `valid_ratios` so padding doesn't shift them. [get_reference_points:238-250](models/deformable_transformer.py#L238-L250).
- `get_valid_ratio` [:117-124](models/deformable_transformer.py#L117-L124): counts non-padded pixels — needed because images are padded to a common size in the batch.

**Exercise:** print `spatial_shapes`, `level_start_index`. Verify
`level_start_index` equals the cumulative sum of `H*W` per level, and that the flat
memory length equals `sum(H*W)` over the 4 levels.

---

## Session 4 — Decoder + detection head: reference points & box refinement
**File:** [models/deformable_detr.py](models/deformable_detr.py) `forward` + decoder in [models/deformable_transformer.py](models/deformable_transformer.py). Breakpoint: [models/deformable_detr.py:155](models/deformable_detr.py#L155).

- **Query embedding is doubled:** `nn.Embedding(num_queries, hidden_dim*2)` ([:58](models/deformable_detr.py#L58)), then `torch.split` into `query_pos` and `tgt` inside the transformer ([deformable_transformer.py:172-176](models/deformable_transformer.py#L172-L176)). In DETR the single embedding was only positional; here one half seeds the decoder *content*, the other the *position*.
- **Reference points exist now:** a learnable `nn.Linear(d_model, 2)` maps `query_pos → sigmoid → initial (x,y)` per query ([deformable_transformer.py:54](models/deformable_transformer.py#L54), used [:176](models/deformable_transformer.py#L176)). DETR had no such anchor.
- **Decoder cross-attn = MSDeformAttn** (queries sample encoder memory around their reference point); **decoder self-attn is still `nn.MultiheadAttention`** among the 300 queries ([deformable_transformer.py:268,273](models/deformable_transformer.py#L268-L273)). This is the one place standard attention survives.
- **Box prediction is residual, not absolute:**
  - DETR: `boxes = bbox_embed(hs).sigmoid()` (absolute).
  - Deformable: `boxes = (bbox_embed(hs) + inverse_sigmoid(reference)).sigmoid()` — predict an **offset from the reference point**. [models/deformable_detr.py:161-174](models/deformable_detr.py#L161-L174).
- **Iterative box refinement** (`--with_box_refine`): clone a separate head per decoder layer ([:97-99](models/deformable_detr.py#L97-L99)), and feed each layer's predicted box back as the next layer's reference (detached) — [deformable_transformer.py:341-351](models/deformable_transformer.py#L341-L351). DETR applies one shared head to each layer with no feedback.
- **Focal prior init** on the classifier bias: `bias = -log((1-0.01)/0.01) ≈ -4.6` so the model starts predicting "almost everything is background" — standard for sigmoid/focal. [:86-88](models/deformable_detr.py#L86-L88).

**Exercise:** with `with_box_refine` off then on (use the two debug configs),
compare `inter_references` across the 6 layers — refinement should make them move.

---

## Session 5 — Classification: softmax+no-object → sigmoid focal
**Files:** [models/deformable_detr.py](models/deformable_detr.py), [models/matcher.py](models/matcher.py). Breakpoints: `loss_labels` [:220](models/deformable_detr.py#L220), matcher `forward` [matcher.py:45](models/matcher.py#L45).

- **No background class.** `class_embed = nn.Linear(hidden_dim, num_classes)` — *not* `num_classes+1` ([:54](models/deformable_detr.py#L54)). Each class is an independent sigmoid; "background" = all sigmoids low.
- **Loss = `sigmoid_focal_loss`** (α=0.25, γ=2) over a one-hot target with the background column built then dropped. [models/deformable_detr.py:220-244](models/deformable_detr.py#L220-L244); the focal fn lives in [models/segmentation.py](models/segmentation.py). Replaces DETR's `cross_entropy(..., empty_weight)`.
- **Matcher class cost is focal too**, not `-softmax_prob`: `cost = pos_focal[tgt] - neg_focal[tgt]` with sigmoid probs. [models/matcher.py:69-81](models/matcher.py#L69-L81).
- **PostProcess uses sigmoid + top-k**, not per-query argmax: flatten `(queries×classes)`, take top-100, then `idx // num_classes` = which query, `idx % num_classes` = which label. One query can yield several detections. [models/deformable_detr.py:411-417](models/deformable_detr.py#L411-L417).

**Exercise:** in PostProcess, inspect `topk_indexes` and confirm the `//` and `%`
decode back to plausible (query, class) pairs.

---

## Session 6 — Two-stage (optional)
**Debug config:** `Variant: + box_refine + two_stage`. **File:** [models/deformable_transformer.py](models/deformable_transformer.py).

When `--two_stage`, the encoder itself proposes regions; the decoder's queries are
*derived from the best proposals* instead of being a learned `nn.Embedding`:
- `gen_encoder_output_proposals` builds a grid of anchor boxes from encoder memory ([:85-115](models/deformable_transformer.py#L85-L115)).
- An extra classification/box head scores every encoder location; **top-k** proposals are selected ([:157-170](models/deformable_transformer.py#L157-L170)).
- Their positional encodings go through `pos_trans`/`pos_trans_norm` to produce `query_pos`+`tgt` ([:170-171](models/deformable_transformer.py#L170-L171)).
- A matching **encoder loss** (`_enc` suffix; targets relabeled to a single class) is added in the criterion ([models/deformable_detr.py:373-389](models/deformable_detr.py#L373-L389)).

This is the closest thing to a classic RPN; it's why two-stage Deformable DETR
scores highest. Study it *after* you're comfortable with reference points.

---

## Session 7 — Training setup
**File:** [main.py](main.py), [engine.py](engine.py).

- **Three param-group LRs** (DETR had two): backbone (`lr_backbone`, 2e-5), the deformable projection params `reference_points`/`sampling_offsets` (`lr × lr_linear_proj_mult=0.1`), and everything else (`lr`, 2e-4). See `match_name_keywords` + `param_dicts` [main.py:177-203](main.py#L177-L203). The offset/reference params get a **10× lower LR** so the sampling geometry stays stable early.
- **Schedule:** 50 epochs, drop at 40 (DETR: 300/200). `dim_feedforward` 1024 (DETR 2048). `num_queries` 300 (DETR 100). [main.py:31-79](main.py#L31-L79).
- **Engine:** logs `grad_norm`, uses a CUDA `data_prefetcher` ([datasets/data_prefetcher.py](datasets/data_prefetcher.py)), otherwise the train/eval loop matches DETR. [engine.py:33-73](engine.py#L33-L73).
- **Launch:** multi-GPU via `tools/run_dist_launch.sh` / `tools/launch.py` (`GPUS_PER_NODE`) instead of `torch.distributed.launch`. For single-GPU study just run `main.py` directly (the debug configs do this).

---

## Suggested order & pacing

1. **Read this file + the paper's Fig. 2** (deformable attention diagram).
2. **Session 2 first** (the op) — it's the keystone; everything else is plumbing around reference points. Read the pytorch fallback, run `models/ops/test.py`.
3. Sessions **1 → 3 → 4** (data → encoder → decoder/head) following one `forward` in the debugger end to end.
4. Session **5** (loss/matcher/postprocess).
5. Session **6** (two-stage) and **7** (training) last.

Hands-on spine: launch `1. Train r50_deformable_detr`, set the breakpoints named in
each session, and watch tensor shapes flow. coco_mini is tiny so a step is fast.

---

## Open questions worth answering yourself (good comprehension checks)

- Why does softmax over `levels×points` (not per-level) matter for multi-scale fusion?
- Why are decoder reference points *detached* between layers during refinement?
- Why does two-stage need the `4-D` (box) reference-point branch in MSDeformAttn?
- Where exactly does the O(N²)→O(N) saving happen, in tensor terms, in the fallback?
- Why 300 queries here vs 100 in DETR — what changed to make 300 affordable/useful?
