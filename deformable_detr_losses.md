# Deformable DETR losses — complete reference

Everything about how Deformable DETR computes its training loss, written as a
**delta from DETR** (`../detr/detr_losses.md`). All of this lives in `SetCriterion`
in [models/deformable_detr.py](models/deformable_detr.py), with assignment by the
matcher in [models/matcher.py](models/matcher.py) and the focal helper in
[models/segmentation.py](models/segmentation.py).

**TL;DR — what changed vs DETR**
1. Classification: **softmax + ∅ class** → **sigmoid focal loss, no ∅ class**.
2. Matcher class cost: **`-softmax_prob`** → **focal-style pos−neg cost**.
3. Box losses (L1 + GIoU), aux losses, `num_boxes` normalization: **unchanged**.
4. New: an **encoder-proposal loss** (`*_enc`) when `--two_stage`.
5. PostProcess: **per-query argmax** → **top-100 over (query × class)**.

**Contents**
1. [The pipeline](#1-the-pipeline)
2. [Hungarian matching with focal cost](#2-hungarian-matching-with-focal-cost)
3. [Which loss sees what](#3-which-loss-sees-what)
4. [Classification loss `loss_ce` — sigmoid focal](#4-classification-loss-loss_ce--sigmoid-focal)
5. [Box L1 loss `loss_bbox` (unchanged)](#5-box-l1-loss-loss_bbox-unchanged)
6. [GIoU loss `loss_giou` (unchanged)](#6-giou-loss-loss_giou-unchanged)
7. [Loss weighting (the total)](#7-loss-weighting-the-total)
8. [Auxiliary + encoder losses](#8-auxiliary--encoder-losses)
9. [Logged-only metrics](#9-logged-only-metrics)
10. [PostProcess (sigmoid + top-k)](#10-postprocess-sigmoid--top-k)
11. [Code map](#11-code-map)

---

## 1. The pipeline

```mermaid
flowchart LR
    A[Deformable DETR: 300 query predictions<br/>sigmoid logits + boxes] --> B[Hungarian matching<br/>focal cost, 1 query ↔ 1 GT]
    B --> C["focal classification loss<br/>(ALL 300 queries, sigmoid)"]
    B --> D["box losses L1 + GIoU<br/>(matched queries only)"]
    C --> E[weighted sum → backward]
    D --> E
```

Same set-prediction skeleton as DETR — 300 (not 100) predictions, no anchors, no
NMS, loss computed *after* matching. The only structural change is **how
classification works**: every logit is an independent sigmoid, so there is no
"no-object" class to predict; an unmatched query is simply one whose every class
sigmoid should be ~0.

---

## 2. Hungarian matching with focal cost

[models/matcher.py:45](models/matcher.py#L45) builds a cost matrix and solves the
one-to-one assignment with `scipy.linear_sum_assignment` — same as DETR. Only the
**class cost term** changed.

$$\mathcal{C}(i,j) = \lambda_{cls}\,\underbrace{\big(\text{pos}_i(c_j) - \text{neg}_i(c_j)\big)}_{\text{cost\_class (focal)}} \;+\; \lambda_{L1}\,\lVert b_i - b_j\rVert_1 \;+\; \lambda_{giou}\,(-\,\mathrm{GIoU})$$

with `set_cost_*` weights $\lambda_{cls}=2,\ \lambda_{L1}=5,\ \lambda_{giou}=2$
(DETR used $\lambda_{cls}=1$).

The class cost is **sigmoid + focal**, not `-softmax_prob`
([models/matcher.py:69-81](models/matcher.py#L69-L81)):
```python
out_prob = outputs["pred_logits"].flatten(0, 1).sigmoid()        # not softmax
alpha, gamma = 0.25, 2.0
neg_cost_class = (1-alpha) * (out_prob**gamma)     * (-(1-out_prob+1e-8).log())
pos_cost_class = alpha     * ((1-out_prob)**gamma) * (-(out_prob+1e-8).log())
cost_class = pos_cost_class[:, tgt_ids] - neg_cost_class[:, tgt_ids]
```
Read it as: "cost of *calling query i class c_j*" = `pos` (the focal penalty for not
being confident in `c_j`) minus `neg` (the focal penalty already paid for that class
being on). A query that strongly predicts `c_j` gets a **low/negative** cost → it's
cheap to match there.

Key facts (same spirit as DETR):
- Matching is **`@torch.no_grad()`** — decides the pairing only, no gradient.
- `set_cost_*` (matching) are **separate knobs** from `*_loss_coef` (loss).
- **Result:** 300 queries split into **matched** = K (paired with a GT) and
  **unmatched** = the rest (target = "all classes off").

---

## 3. Which loss sees what

| loss | computed over | targets | gradient |
|---|---|---|---|
| `loss_ce` (focal) | **ALL 300 queries** | matched → one-hot GT class; unmatched → all-zeros | ✅ |
| `loss_bbox` (L1) | **matched queries only** | matched GT box | ✅ |
| `loss_giou` | **matched queries only** | matched GT box | ✅ |
| `class_error` | matched only | — | ❌ (logging) |
| `cardinality_error` | per image | — | ❌ (logging) |

Same split as DETR. The difference is purely *inside* `loss_ce`: DETR feeds
unmatched queries the ∅ class (down-weighted by `eos_coef`); Deformable feeds them
an **all-zero target vector** and relies on focal loss's `(1-p)^γ` term to keep the
easy negatives from dominating.

---

## 4. Classification loss `loss_ce` — sigmoid focal

Method `loss_labels` ([models/deformable_detr.py:220](models/deformable_detr.py#L220)).
COCO: `num_classes = 91` → **91** sigmoid logits per query (DETR had **92** = 91 + ∅).

**Step 1 — a per-query target class, then a one-hot WITHOUT the ∅ column**
([:229-237](models/deformable_detr.py#L229-L237)):
```python
target_classes = torch.full(src_logits.shape[:2], self.num_classes)   # [B,300] all = 91
target_classes[idx] = target_classes_o                                # matched → real class
# one-hot of width num_classes+1 (a temporary background column at index 91)…
target_classes_onehot = torch.zeros([B, 300, num_classes + 1], …)
target_classes_onehot.scatter_(2, target_classes.unsqueeze(-1), 1)
target_classes_onehot = target_classes_onehot[:, :, :-1]              # …then DROP it
```
So a **matched** query gets a one-hot row (its class = 1, rest = 0); an
**unmatched** query gets an **all-zero** row (the background column was created and
immediately discarded). There is no class the model is trained to *fire* for
background — it just learns to keep every sigmoid low.

**Step 2 — sigmoid focal loss** ([:238](models/deformable_detr.py#L238)), defined in
[models/segmentation.py:196](models/segmentation.py#L196):
```python
loss_ce = sigmoid_focal_loss(src_logits, target_classes_onehot,
                             num_boxes, alpha=self.focal_alpha, gamma=2) * src_logits.shape[1]
```
```python
prob   = inputs.sigmoid()
ce     = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
p_t    = prob*targets + (1-prob)*(1-targets)            # prob of the TRUE binary label
loss   = ce * (1 - p_t)**gamma                          # ↓ down-weight easy examples
alpha_t = alpha*targets + (1-alpha)*(1-targets)
loss   = alpha_t * loss                                 # ↓ balance pos/neg
return loss.mean(1).sum() / num_boxes
```

The math, per query `q`, class `k`:
$$\mathcal{L}^{focal}_{q,k} = -\,\alpha_t\,(1-p_t)^{\gamma}\,\log p_t,\qquad
p_t=\begin{cases}\sigma(z_{q,k}) & y_{q,k}=1\\ 1-\sigma(z_{q,k}) & y_{q,k}=0\end{cases},\quad
\alpha_t=\begin{cases}\alpha & y=1\\ 1-\alpha & y=0\end{cases}$$

with $\alpha=0.25$, $\gamma=2$. Two knobs doing two jobs:
- **`(1-p_t)^γ` (focusing)**: an easy negative (`p_t≈1`, sigmoid already low)
  contributes ≈0 — this is what replaces DETR's `eos_coef` trick for the
  background-imbalance problem, but per-example and adaptively.
- **`α` (balancing)**: weights the rare positives (0.25) vs the many negatives
  (0.75)… note α<0.5 *down*-weights positives, the focusing term does the heavy
  lifting.
- `.mean(1)` averages over the 91 classes; the trailing `* num_queries` (300)
  rescales so the term is comparable to DETR's per-query CE in the logs.

**Why the classifier bias is pre-set to −4.6** (in the model, not the loss):
`class_embed.bias = -log((1-0.01)/0.01)` ([models/deformable_detr.py:86-88](models/deformable_detr.py#L86-L88))
so at init every sigmoid ≈ 0.01. Without it, 300×91 logits at 0.5 would make the
focal loss enormous and unstable on step 1.

---

## 5. Box L1 loss `loss_bbox` (unchanged)

Method `loss_boxes` ([models/deformable_detr.py:260](models/deformable_detr.py#L260)).
**Identical to DETR.** Boxes are normalized `cxcywh ∈ [0,1]`, matched pairs only:
```python
loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction='none')
losses['loss_bbox'] = loss_bbox.sum() / num_boxes
```
$$\mathcal{L}_{bbox} = \frac{1}{N_{box}}\sum_{(i,j)\in\text{match}} \lVert b_i - \hat b_j\rVert_1$$

(The only model-side difference, invisible here: `b_i` is produced as
`(Δ + inverse_sigmoid(reference)).sigmoid()`, so L1 is regressing a *refinement of
the reference point*, not an absolute box — see [deformable_detr_notes.md](deformable_detr_notes.md) §2.)

---

## 6. GIoU loss `loss_giou` (unchanged)

Same `loss_boxes` method ([models/deformable_detr.py:275](models/deformable_detr.py#L275)).
**Identical to DETR:**
```python
loss_giou = 1 - torch.diag(box_ops.generalized_box_iou(
    box_ops.box_cxcywh_to_xyxy(src_boxes),
    box_ops.box_cxcywh_to_xyxy(target_boxes)))
losses['loss_giou'] = loss_giou.sum() / num_boxes
```
$$\mathrm{GIoU} = \mathrm{IoU} - \frac{|C\setminus(A\cup B)|}{|C|},\qquad \mathcal{L}_{giou}=1-\mathrm{GIoU}\in[0,2]$$
Scale-invariant and gives gradient even for non-overlapping boxes.

---

## 7. Loss weighting (the total)

`weight_dict` in `build()` ([models/deformable_detr.py:466-468](models/deformable_detr.py#L466-L468)):

| term | weight | arg | DETR |
|---|---|---|---|
| `loss_ce` | **2** | `cls_loss_coef` | 1 (hardcoded) |
| `loss_bbox` | 5 | `bbox_loss_coef` | 5 |
| `loss_giou` | 2 | `giou_loss_coef` | 2 |

$$\mathcal{L} = \sum_{\ell=0}^{5}\big(2\,\mathcal{L}^{(\ell)}_{ce} + 5\,\mathcal{L}^{(\ell)}_{bbox} + 2\,\mathcal{L}^{(\ell)}_{giou}\big)\;\;(+\;\text{the }*\_enc\text{ terms if two-stage})$$

DETR hardcoded `loss_ce`×1; Deformable makes it a configurable
`cls_loss_coef` (default 2), reflecting the different scale of focal vs CE.

---

## 8. Auxiliary + encoder losses

**Aux (deep supervision) — same as DETR.** The 6 decoder layers each predict
logits/boxes; the same losses are applied to every layer, re-matched per layer,
with an `_{i}` suffix ([models/deformable_detr.py:358-371](models/deformable_detr.py#L358-L371)):
```python
for i, aux_outputs in enumerate(outputs['aux_outputs']):
    indices = self.matcher(aux_outputs, targets)          # re-match per layer
    l_dict = {k + f'_{i}': v for k, v in l_dict.items()}  # loss_ce → loss_ce_0 …
```
With `with_box_refine`, each layer additionally uses its **own** head (DETR shares
one head across layers) — but the loss bookkeeping is identical.

**Encoder loss `*_enc` — NEW, two-stage only**
([models/deformable_detr.py:373-389](models/deformable_detr.py#L373-L389)):
```python
if 'enc_outputs' in outputs:                      # only when --two_stage
    bin_targets = copy.deepcopy(targets)
    for bt in bin_targets:
        bt['labels'] = torch.zeros_like(bt['labels'])   # collapse all classes → class 0
    indices = self.matcher(enc_outputs, bin_targets)
    l_dict = {k + '_enc': v for k, v in l_dict.items()}  # loss_ce_enc, loss_bbox_enc, …
```
The encoder's region-proposal head is supervised as a **class-agnostic**
objectness + box regressor (every GT relabeled to a single class) — this is the
RPN-like first stage. Off by default.

**So the total term count:**
- single-stage: 6 layers × {ce, bbox, giou} = **18 loss terms**.
- two-stage: 18 + 3 `_enc` terms = **21**.

---

## 9. Logged-only metrics

Unchanged from DETR — not in `weight_dict`, no gradient:
- `class_error` = `100 − top1-accuracy` on matched queries
  ([:243](models/deformable_detr.py#L243)).
- `cardinality_error` = `|#predicted-non-background − #GT|`
  ([loss_cardinality:247](models/deformable_detr.py#L247)). Note: it still counts
  "argmax ≠ last index" — a holdover from the ∅-class formulation; with 300 queries
  and sigmoid scoring this number is large and only loosely meaningful here.

---

## 10. PostProcess (sigmoid + top-k)

[models/deformable_detr.py:411-417](models/deformable_detr.py#L411-L417). DETR did
`softmax` then per-query `argmax` over the 91 real classes. Deformable does:
```python
prob = out_logits.sigmoid()                                   # [B, 300, 91]
topk_values, topk_indexes = torch.topk(prob.view(B, -1), 100, dim=1)   # top-100 over 300*91
scores      = topk_values
topk_boxes  = topk_indexes // out_logits.shape[2]             # which query  (// 91)
labels      = topk_indexes %  out_logits.shape[2]             # which class  (% 91)
boxes       = torch.gather(box_cxcywh_to_xyxy(out_bbox), 1, topk_boxes…)  # box per chosen query
```
Because scoring is per-(query, class), **one query can yield several detections**
(its box reported under multiple labels). The `// num_classes` / `% num_classes`
trick decodes the flattened index back into `(query, class)`. No ∅ filtering is
needed — low scores simply don't make the top-100.

---

## 11. Code map

| piece | location |
|---|---|
| Loss orchestration (`SetCriterion.forward`) | [models/deformable_detr.py:332](models/deformable_detr.py#L332) |
| last-layer matching call | [models/deformable_detr.py:342](models/deformable_detr.py#L342) |
| aux-layer loop | [models/deformable_detr.py:358](models/deformable_detr.py#L358) |
| **encoder-proposal loss** (`_enc`) | [models/deformable_detr.py:373](models/deformable_detr.py#L373) |
| `loss_ce` (focal) | [models/deformable_detr.py:238](models/deformable_detr.py#L238) |
| `sigmoid_focal_loss` def | [models/segmentation.py:196](models/segmentation.py#L196) |
| `loss_bbox` / `loss_giou` | [models/deformable_detr.py:270](models/deformable_detr.py#L270) / [:275](models/deformable_detr.py#L275) |
| `cardinality_error` (metric) | [models/deformable_detr.py:247](models/deformable_detr.py#L247) |
| `weight_dict` (loss weights) | [models/deformable_detr.py:466](models/deformable_detr.py#L466) |
| classifier focal-prior bias init | [models/deformable_detr.py:86](models/deformable_detr.py#L86) |
| Hungarian matcher focal cost | [models/matcher.py:69](models/matcher.py#L69) |
| assignment (`linear_sum_assignment`) | [models/matcher.py:95](models/matcher.py#L95) |
| `PostProcess` (sigmoid + top-k) | [models/deformable_detr.py:411](models/deformable_detr.py#L411) |

> Empirical loss curve from the real `coco_mini` run is in
> [deformable_detr_training_notes.md](deformable_detr_training_notes.md).
