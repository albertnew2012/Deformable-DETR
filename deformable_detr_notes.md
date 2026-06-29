# Deformable DETR notes — how it differs from DETR

A short summary of how Deformable DETR produces boxes & class scores, and the
exact role **multi-scale deformable attention** plays. Written as a **delta from
DETR** — if you know `../detr/detr_notes.md`, read this for what changed.
Companion to [STUDY_PLAN.md](STUDY_PLAN.md) (the deeper, session-by-session guide).

## 0. The two problems it solves

DETR is elegant but (1) trains for ~500 epochs and (2) is weak on small objects.
Both come from **global attention on a single feature map**: attention starts
uniform and must slowly learn to focus (slow), and full self-attention is O((HW)²)
so you can only afford the coarse C5 map (bad for small objects). Deformable DETR
replaces global attention with **sparse, learned, multi-scale sampling** and gets
~50-epoch training + a real feature pyramid.

## 1. Architecture at a glance

```mermaid
flowchart LR
    IMG[image] --> BB[ResNet backbone]
    BB --> F3[C3 stride 8]
    BB --> F4[C4 stride 16]
    BB --> F5[C5 stride 32]
    F5 -.stride-2 conv.-> F6[level 4 stride 64]
    F3 & F4 & F5 & F6 -->|1x1 conv + GroupNorm<br/>+ level embed + pos| FLAT[flatten & concat<br/>all levels → one sequence]
    FLAT --> ENC[Deformable encoder<br/>MSDeformAttn x6]
    ENC --> MEM[memory<br/>ΣHW x d]
    Q[300 queries → split<br/>query_pos + tgt] --> REF[reference points<br/>Linear → sigmoid]
    REF --> DEC[Deformable decoder<br/>self-attn MHA + cross-attn MSDeformAttn x6]
    MEM -->|sampled values| DEC
    DEC --> HS[6 x 300 x d]
    HS --> CLS[class_embed → sigmoid → logits]
    HS --> BOX[bbox_embed + inverse_sigmoid ref → sigmoid → boxes]
```

Differences from DETR's diagram, in order:
- **Backbone returns 3 levels** (C3/C4/C5), not just C5; a **4th level** is synthesized with a stride-2 conv. [models/backbone.py:76](models/backbone.py#L76), [models/deformable_detr.py:140-152](models/deformable_detr.py#L140-L152).
- All levels are **flattened into one sequence**; a learned **level embedding** is added so the model can tell levels apart. [models/deformable_transformer.py:46](models/deformable_transformer.py#L46), [:141](models/deformable_transformer.py#L141).
- Encoder/decoder attention is **MSDeformAttn**, not `nn.MultiheadAttention` — except the decoder's query-to-query self-attention, which stays standard MHA. [models/deformable_transformer.py:197](models/deformable_transformer.py#L197), [:268-273](models/deformable_transformer.py#L268-L273).
- Each query carries a **reference point** (an (x,y), or a box for two-stage), which anchors where it samples and what its box is regressed *relative to*.

## 2. How class probabilities and boxes are created

The decoder output `hs` has shape `[n_layers, B, 300, d]` — one vector per query
per layer. The two heads read the **last** layer (and every layer, for aux loss):

```python
outputs_class = self.class_embed[lvl](hs[lvl])               # [B, 300, num_classes]
tmp = self.bbox_embed[lvl](hs[lvl])
tmp[..., :2] += inverse_sigmoid(reference)                   # box is RELATIVE to ref point
outputs_coord = tmp.sigmoid()                                # [B, 300, 4] cxcywh in [0,1]
```
[models/deformable_detr.py:161-174](models/deformable_detr.py#L161-L174)

Two changes from DETR's `{linear_class(h), linear_bbox(h).sigmoid()}`:

- **Classification is sigmoid, not softmax, and there is NO ∅ class.** `class_embed`
  outputs `num_classes` logits (not `num_classes+1`); each is an independent
  sigmoid "is this query class *k*?". "Background" = all sigmoids low. This pairs
  with **focal loss** (see [deformable_detr_losses.md](deformable_detr_losses.md)).
  [models/deformable_detr.py:54](models/deformable_detr.py#L54).
- **Boxes are predicted relative to the reference point**, not in absolute image
  coords. `bbox_embed` outputs a delta added (in logit space, via
  `inverse_sigmoid`) to the query's reference point, then squashed by sigmoid.
  This is what makes the box "start near the right place" and converge fast.

## 3. How (deformable) attention is used — the core idea

In DETR cross-attention, query `q` attends over **all** `HW` memory cells:

$$h_q = \sum_{i=1}^{HW} a_{q,i} V_i, \qquad a_{q,i} = \mathrm{softmax}_i\!\Big(\tfrac{Q_q\cdot K_i}{\sqrt d}\Big)$$

Deformable attention never forms that dense `Q × HW` map. Instead, **from the
query vector alone**, two linear layers predict *where to look* and *how much*:

$$h_q = \sum_{m=1}^{M}W_m\!\left[\sum_{\ell=1}^{L}\sum_{p=1}^{P} A_{m\ell qp}\; V_m\big(\phi_\ell(\hat r_q) + \Delta_{m\ell qp}\big)\right]$$

- $M$ heads, $L$ feature levels, $P$ points (defaults `8, 4, 4` → **16 samples per
  level-head**, ~128 total — vs DETR's thousands).
- $\hat r_q$ = the query's **reference point** (normalized); $\phi_\ell$ maps it into
  level $\ell$'s grid.
- $\Delta_{m\ell qp}$ = **learned sampling offsets** = `Linear(d → M·L·P·2)(query)`.
- $A_{m\ell qp}$ = **attention weights** = `softmax(Linear(d → M·L·P)(query))`,
  normalized over the $L\cdot P$ axis. The "softmax over keys" is replaced by a
  softmax over *this query's own* sampling slots.
- $V_m(\cdot)$ = **bilinear sample** (`F.grid_sample`) of the value map at a
  fractional location.

Code: the module is [models/ops/modules/ms_deform_attn.py](models/ops/modules/ms_deform_attn.py#L78);
the **clearest spec** is the pure-python reference
[`ms_deform_attn_core_pytorch`](models/ops/functions/ms_deform_attn_func.py#L41) —
read those 20 lines. The CUDA kernel in `models/ops/` just fuses them for speed.

**Why this gives fast convergence:** `sampling_offsets.bias` is initialized so the
8 heads fan out in 8 compass directions at increasing radius
([models/ops/modules/ms_deform_attn.py:62-76](models/ops/modules/ms_deform_attn.py#L62-L76)), so
attention starts "spread sensibly around the reference point" instead of uniform —
it has far less to learn than DETR's from-scratch global attention.

**Where each attention lives:**

| Attention | DETR | Deformable DETR | Location |
|---|---|---|---|
| Encoder self-attn | MHA, O((HW)²) | **MSDeformAttn**, O(HW) — each token samples around itself across all 4 levels | [deformable_transformer.py:197](models/deformable_transformer.py#L197) |
| Decoder cross-attn | MHA over memory | **MSDeformAttn** — query samples memory around its reference point | [deformable_transformer.py:268](models/deformable_transformer.py#L268) |
| Decoder self-attn (query↔query) | MHA | **MHA (unchanged)** — de-duplicates the 300 slots, no NMS | [deformable_transformer.py:273](models/deformable_transformer.py#L273) |

## 4. Reference points & multi-scale — the two new "nouns"

- **Reference point**: a per-query normalized location (and, with box-refine /
  two-stage, a full box). It's the anchor that deformable attention samples around
  and that the box head regresses from. In the encoder it's just each token's own
  grid position ([get_reference_points](models/deformable_transformer.py#L238)); in the
  decoder it comes from a learned `Linear(d, 2)` on the query, or from encoder
  proposals in two-stage. DETR has no such concept.
- **Multi-scale**: because attention is now O(HW), the model can afford a 4-level
  pyramid. The same query samples **all levels at once** and the softmax over
  `L·P` lets it *choose* which levels matter — automatic feature fusion, the thing
  that fixes small objects. `valid_ratios` keep sampling correct under padding
  ([get_valid_ratio](models/deformable_transformer.py#L117)).

**One-line summary:** DETR routes *all* image evidence into each slot via a dense
attention map; Deformable DETR routes only a *handful of learned, multi-scale
sample points* per slot — same "attention assembles `h`, heads turn `h` into
class+box" story, but sparse, pyramidal, and ~10× faster to converge.

## 5. Two optional upgrades (build on reference points)

- `--with_box_refine`: each decoder layer gets its **own** box head and feeds its
  predicted box back as the next layer's reference point (detached) — iterative
  refinement. [models/deformable_detr.py:97-99](models/deformable_detr.py#L97-L99), [deformable_transformer.py:341-351](models/deformable_transformer.py#L341-L351).
- `--two_stage`: the **encoder** proposes region boxes (RPN-like); the top-300
  become the decoder's reference points and queries, instead of a learned
  `nn.Embedding`. [deformable_transformer.py:85-115](models/deformable_transformer.py#L85-L115), [:157-171](models/deformable_transformer.py#L157-L171).

## 6. Where this lives in the repo

| File | What it shows |
| --- | --- |
| [models/deformable_detr.py](models/deformable_detr.py) | `DeformableDETR` module, the two heads, `SetCriterion`, `PostProcess` |
| [models/deformable_transformer.py](models/deformable_transformer.py) | encoder/decoder, reference points, valid ratios, two-stage |
| [models/ops/modules/ms_deform_attn.py](models/ops/modules/ms_deform_attn.py) | the MSDeformAttn module (projections, offset init) |
| [models/ops/functions/ms_deform_attn_func.py](models/ops/functions/ms_deform_attn_func.py) | autograd wrapper + readable pytorch reference |
| [models/ops/src/](models/ops/src/) | the CUDA/CPU kernel (`make.sh` to build; see [STUDY_PLAN.md](STUDY_PLAN.md)) |
| [models/backbone.py](models/backbone.py) | multi-level ResNet feature extraction |
| [models/matcher.py](models/matcher.py) | Hungarian matching with the focal class cost |

> Loss details (focal loss, focal matcher cost, two-stage encoder loss):
> [deformable_detr_losses.md](deformable_detr_losses.md). Training run & tricks:
> [deformable_detr_training_notes.md](deformable_detr_training_notes.md).
