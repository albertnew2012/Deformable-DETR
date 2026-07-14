# Deformable DETR — Model Structure

A complete walk-through of the Deformable DETR architecture as implemented in this
repo. Source files referenced throughout:

- [models/deformable_detr.py](models/deformable_detr.py) — top-level `DeformableDETR`, loss, post-processing
- [models/backbone.py](models/backbone.py) — ResNet backbone + position encoding
- [models/deformable_transformer.py](models/deformable_transformer.py) — encoder / decoder
- [models/ops/modules/ms_deform_attn.py](models/ops/modules/ms_deform_attn.py) — the deformable attention module
- [models/matcher.py](models/matcher.py) — Hungarian matcher used by the loss

---

## 1. The one-paragraph summary

Deformable DETR is an end-to-end object detector. A CNN backbone (ResNet-50) turns
an image into **multi-scale feature maps**. These are flattened into one long token
sequence and refined by a **deformable-attention encoder**. A set of **object
queries** then attend to that memory through a **deformable-attention decoder**, and
each query is decoded into one `(class, box)` prediction. Training matches the fixed
set of predictions to ground-truth boxes one-to-one with the **Hungarian algorithm**,
so there is no NMS and no anchors.

The key idea vs. the original DETR: standard attention looks at **every** spatial
location (quadratic cost, slow convergence). **Deformable attention** instead makes
each query look at only a small fixed number (`n_points = 4`) of **learned sampling
offsets** per feature level — turning global attention into sparse, local, multi-scale
sampling. This is what makes it fast to converge and able to use high-resolution
multi-scale features.

---

## 2. High-level data flow

```mermaid
flowchart TD
    IMG["Image batch<br/>[B, 3, H, W]<br/>(NestedTensor: tensors + padding mask)"] --> BB

    subgraph Backbone["Backbone (ResNet-50, frozen BN)"]
        BB["IntermediateLayerGetter<br/>layer2 / layer3 / layer4"]
        BB --> F0["feat C3<br/>stride 8, 512ch"]
        BB --> F1["feat C4<br/>stride 16, 1024ch"]
        BB --> F2["feat C5<br/>stride 32, 2048ch"]
    end

    F0 --> P["input_proj (1x1 conv + GroupNorm)<br/>-> 256ch each"]
    F1 --> P
    F2 --> P
    P --> EXTRA["extra level (3x3 stride-2 conv on C5)<br/>-> 4th level, stride 64"]

    P --> POS["Sine position embedding<br/>+ per-level level_embed"]
    EXTRA --> POS

    POS --> FLAT["Flatten every level to tokens<br/>and concatenate -> [B, sum(H_l*W_l), 256]"]

    FLAT --> ENC

    subgraph Transformer["Deformable Transformer"]
        ENC["Encoder x6<br/>(deformable self-attention)"]
        ENC --> MEM["memory<br/>[B, sum(H_l*W_l), 256]"]
        MEM --> DEC["Decoder x6<br/>(self-attn + deformable cross-attn)"]
        Q["Object queries<br/>300 x (query_pos, tgt)"] --> DEC
    end

    DEC --> HS["decoder outputs<br/>[num_layers, B, 300, 256]"]
    HS --> HEADS

    subgraph Heads["Prediction heads (per decoder layer)"]
        HEADS["class_embed (Linear -> num_classes)<br/>bbox_embed (3-layer MLP -> 4)"]
    end

    HEADS --> OUT["pred_logits [B, 300, num_classes]<br/>pred_boxes  [B, 300, 4] (cx,cy,w,h)"]
```

---

## 3. Backbone + multi-scale features

Defined in [models/backbone.py](models/backbone.py).

- **ResNet-50** with **frozen BatchNorm** (`FrozenBatchNorm2d`). Stages `layer2/3/4`
  are returned (`return_interm_layers=True` whenever `num_feature_levels > 1`).
- Feature maps and their strides / channels:

  | Name | Source | Stride | Channels |
  |------|--------|--------|----------|
  | C3 | `layer2` | 8 | 512 |
  | C4 | `layer3` | 16 | 1024 |
  | C5 | `layer4` | 32 | 2048 |

- Each map is projected to `hidden_dim = 256` by a `1x1 conv + GroupNorm(32)`
  (`input_proj`). When `num_feature_levels = 4`, a **4th level** is synthesized with a
  `3x3 stride-2 conv` on C5 (stride 64).
- A **sine position embedding** is added, plus a learned per-level `level_embed` so the
  attention can tell the four levels apart.
- Every level is flattened to `[B, H_l*W_l, 256]` and all levels are concatenated into
  one token sequence. `spatial_shapes` and `level_start_index` record where each level
  lives inside the concatenated sequence.

The `NestedTensor` (`util/misc.py`) carries the batched image tensor **and** a padding
mask so variable-sized images can be batched; the mask is downsampled to every feature
level so padded pixels are ignored by attention.

---

## 4. Deformable attention — the core operation

Defined in [models/ops/modules/ms_deform_attn.py](models/ops/modules/ms_deform_attn.py),
with the heavy lifting in a custom CUDA kernel (`MultiScaleDeformableAttention`).

Instead of computing attention against all `sum(H_l*W_l)` tokens, each query:

1. Projects its `value` from the input features (`value_proj`), split across `n_heads = 8`.
2. Predicts, from the query vector:
   - **sampling offsets** — `n_heads x n_levels x n_points x 2` numbers
     (`sampling_offsets` linear layer). With `n_levels = 4`, `n_points = 4` that is
     `8 x 4 x 4 = 128` sampling locations per query.
   - **attention weights** — one scalar per sampled point, softmax-normalized over the
     `n_levels * n_points` samples (`attention_weights` linear layer).
3. Adds the offsets to a **reference point** to get absolute sampling locations, then
   bilinearly samples the value maps at those locations and takes the
   attention-weighted sum. `output_proj` mixes the heads back to 256-d.

```mermaid
flowchart LR
    Q["query token<br/>[256]"] --> SO["sampling_offsets<br/>Linear -> 8x4x4x2"]
    Q --> AW["attention_weights<br/>Linear -> softmax(8 x (4*4))"]
    RP["reference point<br/>(cx,cy) per level"] --> ADD

    SO --> ADD["sampling locations<br/>= ref + offset / normalizer"]
    VAL["value maps<br/>(multi-scale, 8 heads)"] --> SAMP["bilinear sample<br/>at 128 locations"]
    ADD --> SAMP
    AW --> WSUM["weighted sum"]
    SAMP --> WSUM
    WSUM --> OP["output_proj -> [256]"]
```

Two reference-point conventions appear in the code:
- **2-D reference** `(cx, cy)` — offsets are normalized by the level's `(W, H)`.
- **4-D reference** `(cx, cy, w, h)` — used with **iterative box refinement**; offsets
  are scaled by the box size so sampling follows the current box estimate.

### 4.1 How the query interacts with `attention_weights`

This is the crucial difference from standard (DETR / Transformer) attention:

| | Standard attention | Deformable attention |
|---|---|---|
| weights come from | `softmax(Q · Kᵀ)` — compare query to **every** key | `softmax(Linear(Q))` — query **directly regresses** its weights |
| cost | quadratic in #tokens | linear (only `n_levels*n_points` samples) |
| keys used | all tokens | none — no key dot-product at all |

In code (`MSDeformAttn.forward`):

```python
# attention_weights is just a learned Linear applied to the query:
#   self.attention_weights = nn.Linear(256, n_heads*n_levels*n_points)  # 256 -> 128
attention_weights = self.attention_weights(query)                 # [N, Len_q, 128]
attention_weights = attention_weights.view(N, Len_q, n_heads, n_levels*n_points)
attention_weights = F.softmax(attention_weights, -1)              # softmax over the 16 samples
attention_weights = attention_weights.view(N, Len_q, n_heads, n_levels, n_points)
```

So each query outputs `8*(4*4) = 128` numbers; for **each head** the 16 values
(4 levels × 4 points) are softmax-normalized to sum to 1. The head's output is the
weighted sum of the sampled values:

$$\text{out}_{\text{head}} = \sum_{l=1}^{4}\sum_{p=1}^{4} A_{lp}\cdot V\big(\text{location}_{lp}\big)$$

The query never dot-products against keys — it **predicts** both *where* to look
(`sampling_offsets`) and *how much each look counts* (`attention_weights`).

### 4.2 Where do reference points come from? (learned / grid / proposals)

A reference point is the normalized `(x, y)` anchor **in `[0, 1]`** that the offsets are
added to. **Its source differs by module** — this is the part the diagram abstracts away:

| Where | Source of reference point | Learned? |
|-------|---------------------------|----------|
| **Encoder** | a **fixed grid** — each token references its own pixel location (`get_reference_points`) | No — pure geometry, deterministic |
| **Decoder (single-stage)** | `Linear(query_embed).sigmoid()` where `query_embed = nn.Embedding(300, 512)` | **Yes** — random init → learned during training |
| **Decoder (two-stage)** | centers of the **top-300 encoder proposals** (`gen_encoder_output_proposals`) | Data-dependent — computed from the image |

```python
# Encoder: reference = normalized grid location of each token (fixed)
ref_y, ref_x = torch.meshgrid(torch.linspace(0.5, H-0.5, H), torch.linspace(0.5, W-0.5, W))
# ... normalized by valid_ratios -> [0,1]

# Decoder (single-stage): reference = learned projection of the learned query embedding
reference_points = self.reference_points(query_embed).sigmoid()   # Linear(256 -> 2)

# Decoder (two-stage): reference = top-300 encoder box proposals
reference_points = topk_coords_unact.sigmoid()
```

So in the single-stage model you actually run, the **300 decoder reference points are
learned parameters** — randomly initialized, then trained until each object query settles
on a preferred region of the image. The **encoder** reference points are never learned;
they are just the grid.

### 4.3 What is learned vs. fixed inside the module

| Piece | Role | Learned? |
|-------|------|----------|
| `value_proj` (Linear 256→256) | "what is read" at each sample | learned |
| `sampling_offsets` (Linear 256→256) | query → 128 offset positions | learned (weights init **0**; bias pre-patterned so the 4 points fan out in 8 directions) |
| `attention_weights` (Linear 256→128) | query → 128 weights (softmax/head) | learned (init **0** ⇒ starts uniform 1/16) |
| `output_proj` (Linear 256→256) | mix heads back to 256-d | learned |
| reference point (encoder) | anchor for offsets | **fixed grid** |
| reference point (decoder, 1-stage) | anchor for offsets | **learned** |
| reference point (decoder, 2-stage) | anchor for offsets | from image (encoder proposals) |

The offset/weight init (`_reset_parameters`) is deliberate: because both linear layers
start at zero-weight, on the very first step every query samples a fixed symmetric
"look-around" pattern with **uniform** weights, and training gradually shapes both the
sampling locations and their weights.



`DeformableTransformerEncoder` / `...EncoderLayer` in
[models/deformable_transformer.py](models/deformable_transformer.py).

- **6 identical layers**. Each layer is: **deformable self-attention** over the token
  sequence → residual + `LayerNorm` → **FFN** (`Linear 256→1024 → ReLU → Linear 1024→256`)
  → residual + `LayerNorm`.
- Reference points for the encoder are a **regular grid** over each level
  (`get_reference_points`), scaled by the per-image `valid_ratios` so padding is handled.
- The encoder is pure self-attention: queries = keys = the flattened multi-scale tokens.
  Output is called **`memory`** — the same shape as the input token sequence.

```mermaid
flowchart TD
    IN["tokens + pos<br/>[B, S, 256]"] --> SA["MSDeformAttn<br/>(self, grid reference points)"]
    SA --> A1["+ residual, LayerNorm"]
    A1 --> FFN["FFN 256->1024->256"]
    FFN --> A2["+ residual, LayerNorm"]
    A2 --> OUTe["to next layer / memory"]
```

---

## 6. Decoder + object queries

`DeformableTransformerDecoder` / `...DecoderLayer`.

- **300 object queries**. In the single-stage model, `query_embed` is an
  `nn.Embedding(300, 512)` split into two 256-d halves: `query_pos` (a learned
  positional code) and `tgt` (the initial query content). A linear layer
  (`reference_points`) maps `query_pos` to an initial 2-D reference point per query.
- **6 identical layers**. Each layer is:
  1. **Self-attention** among the 300 queries (standard `nn.MultiheadAttention`) — lets
     queries talk to each other and avoid duplicate detections.
  2. **Deformable cross-attention** — each query samples the encoder `memory` around its
     reference point (multi-scale).
  3. **FFN**, each with residual + `LayerNorm`.
- The decoder returns the stack of per-layer outputs `hs`
  (`[num_layers, B, 300, 256]`) and the per-layer reference points.

```mermaid
flowchart TD
    TGT["queries tgt<br/>[B, 300, 256]"] --> SELF["Self-Attention<br/>(query <-> query)"]
    QP["query_pos"] --> SELF
    SELF --> N1["+ residual, LayerNorm"]
    N1 --> CROSS["MSDeformAttn cross-attn<br/>(query -> memory, around reference point)"]
    MEM["encoder memory"] --> CROSS
    REF["reference points"] --> CROSS
    CROSS --> N2["+ residual, LayerNorm"]
    N2 --> FFN["FFN 256->1024->256"]
    FFN --> N3["+ residual, LayerNorm"]
    N3 --> OUTd["layer output -> heads + next layer"]
```

---

## 7. Prediction heads & the two variants

Back in `DeformableDETR.forward`:

- For **each decoder layer** `lvl`, the output `hs[lvl]` goes through:
  - `class_embed[lvl]` — `Linear(256 → num_classes)` (COCO: 91). Scores use a **sigmoid /
    focal-loss** formulation (no explicit "no-object" softmax class).
  - `bbox_embed[lvl]` — 3-layer MLP → 4 numbers, **added to the (inverse-sigmoid)
    reference point**, then `sigmoid` → normalized `(cx, cy, w, h)`.
- Only the **last layer** feeds `pred_logits` / `pred_boxes`; earlier layers become
  `aux_outputs` for **auxiliary losses** (`aux_loss=True`).

### What "variant" means here

The base Deformable DETR (what you run) is the default. The code has **two optional
add-ons** you enable with command-line flags. They are **not different architectures** —
they are small modifications bolted onto the same backbone + encoder + decoder to improve
accuracy. You can enable either, both, or neither (they stack):

| Flags | Model | COCO AP |
|-------|-------|---------|
| (none) | base Deformable DETR | 44.5 |
| `--with_box_refine` | + iterative box refinement | 46.2 |
| `--with_box_refine --two_stage` | ++ two-stage | 46.9 |

`--two_stage` is normally used **together with** `--with_box_refine`.

### Are the variants the same model? Architecture / weights — NOT the same

Each flag actually **adds or swaps modules**, so the `state_dict` differs and checkpoints
are **not interchangeable** (loading one config's `.pth` into another gives missing /
unexpected keys — which is why the README ships a separate `.pth` per variant).

| | base | `--with_box_refine` | `--two_stage` |
|---|---|---|---|
| `bbox_embed` heads | 1 shared, reused 6× | **6 independent clones** (`_get_clones`) | 6 clones (with box-refine) |
| `decoder.bbox_embed` | `None` | set → boxes feed forward | set |
| `query_embed` | `nn.Embedding(300, 512)` | `nn.Embedding(300, 512)` | **removed** |
| extra modules | — | — | **`enc_output`, `enc_output_norm`, `pos_trans`, `pos_trans_norm`** + extra `(num_layers+1)`-th det head |
| reference points | 2-D, learned | 4-D, iterated | from encoder proposals |

What they **do share** (the "same chassis"): the ResNet-50 backbone, the 6-layer
deformable encoder, the 6-layer decoder structure, `MSDeformAttn`, and the loss/matcher.
The variants only change the **query / box machinery** around that skeleton:

- `--with_box_refine` changes the box heads from *shared* to *6 separate* modules and wires
  each layer's box into the next layer's reference point.
- `--two_stage` removes `query_embed` and **adds** the proposal-generation layers.

They are **orthogonal** — variant 1 changes refinement *inside* the decoder, variant 2
changes *where the queries come from* — so each combination is a distinct model with its
own, non-interchangeable weights:

```text
base                            → checkpoint A  (44.5 AP)
--with_box_refine               → checkpoint B  (46.2 AP)
--with_box_refine --two_stage   → checkpoint C  (46.9 AP)
```

Two optional variants (flags `--with_box_refine`, `--two_stage`):

```mermaid
flowchart LR
    subgraph BR["Iterative box refinement (--with_box_refine)"]
        d1["layer l box"] --> d2["layer l+1 refines it"]
        d2 --> d3["layer l+2 refines again"]
    end

    subgraph TS["Two-stage (--two_stage)"]
        enc["encoder memory"] --> prop["generate region proposals<br/>(gen_encoder_output_proposals)"]
        prop --> topk["top-300 proposals<br/>become the queries"]
        topk --> dec["decoder"]
    end
```

- **Iterative bounding box refinement**: each decoder layer has its **own** `bbox_embed`
  (cloned, not shared) and the predicted box of layer *l* becomes the **reference point**
  of layer *l+1* (detached), so boxes are progressively refined. Reference points become
  4-D here.
- **Two-stage**: the encoder itself proposes boxes; the **top-300** scoring proposals are
  encoded into the decoder queries (`pos_trans`) instead of a learned `query_embed`. The
  proposal head is the `(num_layers+1)`-th class/box head.

### 7.1 Single-stage vs. two-stage — where do the queries come from?

The decoder always needs 300 object queries, each with a **reference point** (a starting
guess of *where* to look). Single-stage and two-stage differ **only** in how those
starting points are produced.

**Single-stage (default — the model you run).** The 300 queries are **learned
parameters**, fixed after training and **identical for every image**:

```python
# not two_stage:
self.query_embed = nn.Embedding(num_queries, hidden_dim * 2)     # 300 x 512, LEARNED
...
query_embed, tgt = torch.split(query_embed, c, dim=1)            # split 512 -> 256 + 256
reference_points = self.reference_points(query_embed).sigmoid()  # Linear(256 -> 2), LEARNED
```

- `query_embed` (a learned embedding) splits into `query_pos` (256) + `tgt` (256).
- The reference point is a learned `Linear(256 -> 2)` on `query_pos`.
- The same 300 reference points apply to **every** image — the model just learns
  "query 0 tends to look top-left, query 5 bottom-center, ..." They do **not** depend on
  the input. Think of them as 300 generic slots, each with a learned preferred region.

**Two-stage (`--two_stage`).** The encoder first does a cheap detection pass (like an RPN
in Faster R-CNN) and the **top-300 proposals become the queries**, so the starting points
are **image-specific**:

```python
# two_stage:
output_memory, output_proposals = self.gen_encoder_output_proposals(memory, ...)
# run the det heads on EVERY encoder token (Stage 1 / region proposals):
enc_outputs_class = self.decoder.class_embed[...](output_memory)              # objectness per token
enc_outputs_coord_unact = self.decoder.bbox_embed[...](output_memory) + output_proposals

topk = 300
topk_proposals = torch.topk(enc_outputs_class[..., 0], topk, dim=1)[1]        # pick 300 best
topk_coords_unact = torch.gather(enc_outputs_coord_unact, 1, ...)
reference_points = topk_coords_unact.sigmoid()                               # image-specific!
query_embed, tgt = torch.split(pos_trans_out, c, dim=2)                       # queries FROM proposals
```

- Every encoder token is scored ("object here?") and given a rough box — **Stage 1**.
- The **top-300** proposals are selected; their centers become the decoder reference
  points, and the queries are generated from those boxes (`pos_trans`), not from a learned
  embedding.
- **Stage 2** is the normal decoder refining those 300 image-specific proposals.

| | Single-stage (default) | Two-stage (`--two_stage`) |
|---|---|---|
| Where queries come from | learned `nn.Embedding(300, 512)` | top-300 **encoder proposals** |
| Reference points | learned `Linear(256->2)`, **same every image** | proposal centers, **per-image** |
| `query_embed` used? | yes | **no** (queries built from proposals) |
| Extra modules | — | `enc_output`, `pos_trans`, an extra `(num_layers+1)`-th det head |
| Analogy | 300 fixed generic slots | RPN -> region refinement (Faster R-CNN style) |
| COCO AP (paper) | 44.5 | 46.9 (with box-refine too) |

```mermaid
flowchart TD
    subgraph S2["Two-stage"]
        E2["encoder memory"] --> PROP["score EVERY token +<br/>rough box (Stage 1 / RPN)"]
        PROP --> TOP["pick top-300 proposals<br/>(image-specific)"]
        TOP --> D2["decoder (Stage 2)"]
        E2 --> D2
        D2 --> O2["300 refined detections"]
    end

    subgraph S1["Single-stage"]
        E1["encoder memory"] --> D1["decoder"]
        LQ["300 LEARNED queries<br/>(same every image)"] --> D1
        D1 --> O1["300 detections"]
    end
```

**One-line summary:** single-stage starts from **300 fixed learned guesses**; two-stage
first uses the encoder to **propose 300 image-specific boxes** and then refines them.
Two-stage is a bit more accurate (better starting points) but adds the proposal machinery.

### 7.2 The three shipped configurations

Single-stage vs. two-stage is only *one* of the two switches. Combined with
`--with_box_refine`, the repo ships **three** trained configurations, each a distinct
model with its own checkpoint:

```text
base                            → checkpoint A  (44.5 AP)   fixed queries, one box per layer
--with_box_refine               → checkpoint B  (46.2 AP)   fixed queries, box refined layer-by-layer
--with_box_refine --two_stage   → checkpoint C  (46.9 AP)   encoder-proposed queries + refinement
```

```mermaid
flowchart TD
    subgraph C["C — ++ two-stage (46.9 AP)"]
        EncC["encoder proposes boxes<br/>→ top-300 become queries"] --> DecC["decoder<br/>(image-specific queries<br/>+ box refinement)"]
        DecC --> OutC["detections"]
    end

    subgraph B["B — + box refine (46.2 AP)"]
        LqB["300 LEARNED queries"] --> DecB["decoder<br/>(layer l box → layer l+1 reference,<br/>progressively refined)"]
        DecB --> OutB["detections"]
    end

    subgraph A["A — base (44.5 AP)"]
        LqA["300 LEARNED queries"] --> DecA["decoder<br/>(each layer predicts a box<br/>from the SAME reference)"]
        DecA --> OutA["detections"]
    end
```

| Config | `--with_box_refine` | `--two_stage` | queries | box prediction | AP |
|--------|:---:|:---:|---------|----------------|----|
| **A** base | ✗ | ✗ | learned, fixed | one shot per layer (shared head) | 44.5 |
| **B** + box refine | ✓ | ✗ | learned, fixed | refined layer-by-layer (6 heads) | 46.2 |
| **C** ++ two-stage | ✓ | ✓ | encoder proposals (per-image) | refined layer-by-layer | 46.9 |

The launch configs mirror these (`configs/*.sh` and the "Variant:" entries in
`.vscode/launch.json`). Each needs its **own** checkpoint — weights are not interchangeable
across A / B / C.



`SetCriterion` + `HungarianMatcher` ([models/matcher.py](models/matcher.py)).

```mermaid
flowchart TD
    PREDS["300 predictions<br/>(class, box) per image"] --> COST["pairwise cost matrix<br/>class + L1(box) + GIoU"]
    GT["ground-truth objects"] --> COST
    COST --> HUNG["Hungarian matching<br/>(one prediction <-> one GT)"]
    HUNG --> L1["classification: sigmoid focal loss"]
    HUNG --> L2["box: L1 loss"]
    HUNG --> L3["box: GIoU loss"]
    L1 --> TOT["total loss<br/>(summed over all decoder layers via aux_loss)"]
    L2 --> TOT
    L3 --> TOT
```

- The matcher finds a **one-to-one** assignment between the 300 predictions and the GT
  boxes minimizing `set_cost_class * class + set_cost_bbox * L1 + set_cost_giou * GIoU`
  (`2 / 5 / 2` by default).
- Losses: **sigmoid focal loss** for classification (`focal_alpha = 0.25`), **L1** and
  **GIoU** for boxes (weights `cls=2`, `bbox=5`, `giou=2`). Unmatched predictions are
  trained toward "background". With `aux_loss`, the same loss is applied to every decoder
  layer's output.

---

## 9. Inference / post-processing

`PostProcess.forward` in [models/deformable_detr.py](models/deformable_detr.py):

1. `sigmoid` the logits, take the **top-100** scores across all `query x class` pairs.
2. Recover which query and which class each came from; gather the boxes.
3. Convert `(cx, cy, w, h)` normalized → `(x0, y0, x1, y1)` absolute pixels using the
   original image size.

No NMS is used — the set-based training already suppresses duplicates. See
[demo.py](demo.py) for a runnable single-image example that visualizes these boxes.

---

## 10. Default configuration (from [main.py](main.py))

| Hyper-parameter | Value |
|-----------------|-------|
| backbone | ResNet-50, frozen BN |
| `hidden_dim` (d_model) | 256 |
| `num_feature_levels` | 4 |
| encoder / decoder layers | 6 / 6 |
| `nheads` | 8 |
| `dim_feedforward` | 1024 |
| `num_queries` | 300 |
| `enc_n_points` / `dec_n_points` | 4 / 4 |
| `num_classes` (COCO) | 91 |
| classification loss | sigmoid focal (`alpha=0.25`) |
| matcher costs (class/bbox/giou) | 2 / 5 / 2 |
| loss weights (cls/bbox/giou) | 2 / 5 / 2 |

---

## 11. Module map (who builds what)

```mermaid
flowchart TD
    build["build() in deformable_detr.py"] --> bb["build_backbone()"]
    build --> tr["build_deforamble_transformer()"]
    build --> mt["build_matcher()"]
    build --> DD["DeformableDETR(backbone, transformer, ...)"]
    build --> crit["SetCriterion"]
    build --> pp["PostProcess"]

    bb --> resnet["Backbone (ResNet + FrozenBN)"]
    bb --> pe["PositionEmbeddingSine"]
    bb --> join["Joiner (backbone + pos)"]

    tr --> enc["DeformableTransformerEncoder x6"]
    tr --> dec["DeformableTransformerDecoder x6"]
    enc --> msa1["MSDeformAttn (self)"]
    dec --> msa2["MSDeformAttn (cross)"]
    dec --> mha["nn.MultiheadAttention (self)"]
```

---

## 12. `nn.Module` tree (what you actually see in the debugger)

`model.named_children()` only lists the **direct** children of the top-level
`DeformableDETR`. The encoder and decoder are **not** top-level — they live one level
down inside `transformer`, which is why a truncated debugger repr of `transformer`
(`(layers): Modul...`) can hide the decoder. Full tree:

```text
model (DeformableDETR)
├── transformer (DeformableTransformer)          <-- top-level child
│   ├── encoder (DeformableTransformerEncoder)    ← 6 layers
│   ├── decoder (DeformableTransformerDecoder)    ← 6 layers  ← HERE (often truncated)
│   ├── level_embed (Parameter)                   ← per-level embedding [4, 256]
│   └── reference_points (Linear 256→2)           ← only when NOT two-stage
├── class_embed (ModuleList: 6 × Linear 256→91)
├── bbox_embed  (ModuleList: 6 × MLP →4)
├── query_embed (Embedding 300×512)               ← only when NOT two-stage
├── input_proj  (ModuleList of conv projections)
└── backbone    (Joiner: Backbone + PositionEmbeddingSine)
```

To inspect the decoder in the debug console, go one level down instead of relying on the
truncated top-level repr:

```python
list(model.transformer.named_children())   # [('encoder', ...), ('decoder', ...), ('reference_points', ...)]
model.transformer.decoder                  # DeformableTransformerDecoder
len(model.transformer.decoder.layers)      # 6
print(model.transformer.decoder)           # full (untruncated) repr
```

### 12.1 Encoder tree (expanded)

Each of the 6 encoder layers has the same structure (`DeformableTransformerEncoderLayer`):

```text
transformer.encoder (DeformableTransformerEncoder)
└── layers (ModuleList: 6 × DeformableTransformerEncoderLayer)
    └── each layer:
        ├── self_attn (MSDeformAttn)              ← deformable self-attention
        │   ├── sampling_offsets (Linear 256→256) ← 8 heads×4 levels×4 pts×2 = 256
        │   ├── attention_weights (Linear 256→128)← 8 heads×(4 levels×4 pts) = 128
        │   ├── value_proj  (Linear 256→256)
        │   └── output_proj (Linear 256→256)
        ├── dropout1 (Dropout)
        ├── norm1 (LayerNorm 256)                 ← after self-attn residual
        ├── linear1 (Linear 256→1024)             ┐
        ├── activation (ReLU)                     │ FFN
        ├── dropout2 (Dropout)                    │
        ├── linear2 (Linear 1024→256)             ┘
        ├── dropout3 (Dropout)
        └── norm2 (LayerNorm 256)                 ← after FFN residual
```

Per-layer computation (see `DeformableTransformerEncoderLayer.forward`):

```text
src ──► self_attn(src + pos, grid_reference_points, src) ──► +src ──► norm1 ──► FFN ──► +. ──► norm2 ──► out
```

- **Query = Key = Value = the flattened multi-scale tokens** (pure self-attention).
- The reference points are a fixed grid over each level (`get_reference_points`), so every
  token samples around its own location across all 4 levels.
- Output `memory` has the exact same shape as the input token sequence.

### 12.2 Decoder tree (expanded)

Each of the 6 decoder layers (`DeformableTransformerDecoderLayer`) adds a **query
self-attention** block before the deformable cross-attention:

```text
transformer.decoder (DeformableTransformerDecoder)
├── layers (ModuleList: 6 × DeformableTransformerDecoderLayer)
│   └── each layer:
│       ├── self_attn (nn.MultiheadAttention 256, 8 heads)  ← query ↔ query (standard attn)
│       ├── dropout2 (Dropout)
│       ├── norm2 (LayerNorm 256)                           ← after self-attn residual
│       ├── cross_attn (MSDeformAttn)                       ← query → memory (deformable)
│       │   ├── sampling_offsets (Linear 256→256)
│       │   ├── attention_weights (Linear 256→128)
│       │   ├── value_proj  (Linear 256→256)
│       │   └── output_proj (Linear 256→256)
│       ├── dropout1 (Dropout)
│       ├── norm1 (LayerNorm 256)                           ← after cross-attn residual
│       ├── linear1 (Linear 256→1024)                       ┐
│       ├── activation (ReLU)                               │ FFN
│       ├── dropout3 (Dropout)                              │
│       ├── linear2 (Linear 1024→256)                       ┘
│       ├── dropout4 (Dropout)
│       └── norm3 (LayerNorm 256)                           ← after FFN residual
├── bbox_embed  ← reference (shared with model.bbox_embed; used for box refinement)
└── class_embed ← reference (only set for two-stage proposal generation)
```

Per-layer computation (see `DeformableTransformerDecoderLayer.forward`):

```text
tgt ─► self_attn(tgt+query_pos) ─► +tgt ─► norm2
    ─► cross_attn(tgt+query_pos, reference_points, memory) ─► +. ─► norm1
    ─► FFN ─► +. ─► norm3 ─► out
```

- **Self-attention** (`nn.MultiheadAttention`) lets the 300 queries communicate and
  de-duplicate — this is a *standard* dense attention because there are only 300 queries.
- **Cross-attention** (`MSDeformAttn`) is where queries read the image: each query samples
  the encoder `memory` at a few points around its `reference_points`.
- `decoder.bbox_embed` / `decoder.class_embed` are **references** to the heads in section 7
  — they are attached here (not new modules) so the decoder can do iterative box refinement
  (bbox_embed) and two-stage proposals (class_embed). That is why the parameter count does
  not double.

> Note on the two `MSDeformAttn` roles: in the **encoder** it is `self_attn` (tokens attend
> to tokens); in the **decoder** it is `cross_attn` (queries attend to `memory`). Same module
> class, different query/value wiring.
