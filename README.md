# TMLPN v3: Multimodal RGB-D-T Semantic Segmentation via Joint-Embedding Predictive Pre-Training

**TMLPN v3** (`TMLPN_Downstream_v3` / `MultimodalJEPA`) is an end-to-end multimodal semantic segmentation framework for aligned **RGB**, **16-bit Metric Depth (`D16`)**, and **16-bit Long-Wave Infrared Thermal (`T16`)** imagery. The architecture combines a Joint-Embedding Predictive Architecture (JEPA) self-supervised pre-training stage with an in-graph `float32` dual-scale physical calibration stem, a hierarchical SegFormer Mix Vision Transformer (MiT) encoder (`mit_b1`–`mit_b5`), and a batch-size-invariant All-MLP segmentation decoder.

The system is designed for real-time edge inference without offline sensor preprocessing. All dynamic-range conditioning for narrow-span 16-bit LWIR thermal and metric depth signals executes directly inside the exported ONNX Opset 16 graph.

---

## 1. Architecture Overview

![TMLPN v3 Multimodal Segmentation Architecture](assets/diagram_v3.png)

TMLPN v3 enforces a strict boundary between the **Data Plane** (raw 5-channel sensor ingestion) and the **Model Compute Graph** (in-graph physical calibration, tokenization, cross-modal fusion, hierarchical encoding, and multi-scale decoding):

1. **Raw Multimodal Ingestion (`[B, 5, H, W]`):** Ingests Z-score normalized 3-channel RGB alongside linear `[0, 1]` scaled single-channel `D16` depth and `T16` thermal frames with zero offline multi-channel conversion.
2. **In-Graph `float32` Dual-Scale Physical Calibration:** Expands raw `D16` and `T16` into 4 calibrated physical channels (`d_coarse`, `d_fine`, `t_coarse`, `t_fine`) under explicit `float32` execution before any low-precision convolution.
3. **Modality-Isolated Tokenization & Fusion:** Projects RGB through an ImageNet-pretrained patch embedding and calibrated Depth+Thermal through a parallel 4-channel convolutional stem followed by a Dirac-initialized $1 \times 1$ alignment projection, additive fusion, and Concurrent Spatial and Channel Squeeze & Excitation (`scSE`).
4. **Hierarchical Transformer Backbone (`mit_b1`–`mit_b5`):** Extracts four multi-scale feature pyramids (`C = [64, 128, 320, 512]` at strides `[4, 8, 16, 32]`) with optional precision-safe Low-Rank Adaptation (`LoRALinear`) on attention query and key-value projections.
5. **SegFormer All-MLP Decoder:** Aggregates all four feature stages at stride 4 (`H/4 x W/4`) via `GroupNorm(1, 256)` fusion and predicts full-resolution class logits (`[B, NumClasses, H, W]`).

---

## 2. Component-by-Component Specification

### 2.1 Data-Plane Input Contract (`dataset_jepa.py`)

All dataset loaders (`JEPAPretrainDataset`, `DownstreamSegmentationDataset`, and `TTA_DownstreamSegmentationDataset`) output a uniform 5-channel tensor `[5, H, W]` (default `480 x 640`, strictly constrained to multiples of `32` to align with MiT Stage-4 tokens):

| Channel Index | Modality | Disk Ingestion | Resize / Rotation Interpolation | Scaling & Normalization |
| :---: | :--- | :--- | :--- | :--- |
| **`0:3`** | RGB | 8-bit `IMREAD_COLOR` (BGR $\to$ RGB) | `INTER_LINEAR` / `BILINEAR` | Dataset Z-score standardization from cached `train.csv` statistics |
| **`3`** | Depth (`D16`) | Native 16-bit `IMREAD_ANYDEPTH` | `INTER_NEAREST` / `NEAREST` (zero-fill) | Linear division by `depth_max_mm` (from `metadata.json`, default `10000.0`) |
| **`4`** | LWIR Thermal (`T16`) | Native 16-bit `IMREAD_ANYDEPTH` | `INTER_NEAREST` / `NEAREST` (zero-fill) | Linear division by `thermal_max_raw` (from `metadata.json`, default `65535.0`) |

* **Domain-Isolated Normalization:** Z-score normalization applies strictly to RGB channels `0:3`. Depth and Thermal remain in their linear `[0, 1]` physical domain so `0.0` unambiguously represents invalid pixels, rotation borders, or dropped sensor streams without mean-shift distortion.
* **Domain-Isolated Augmentations:** Training applies synchronized horizontal flipping (`p = 0.5`) and planar rotation ($\theta \in [-15^\circ, +15^\circ]$, `p = 0.5`, with `fill = 255` ignore index on ground-truth masks). Vertical flipping is disabled to preserve gravity priors. Photometric jitter (brightness, contrast, saturation, hue) alters only RGB channels `0:3`.
* **Modality Dropout:** Independent `15%` channel-zeroing (`modality_dropout_prob = 0.15`; Neverova et al., 2015) drops Depth or Thermal during training so the network remains robust under single-sensor occlusion or failure. In Phase 1, dropout applies exclusively to the online context input (`x_visible`) while keeping the EMA target input (`x_full`) clean.

---

### 2.2 In-Graph `float32` Dual-Scale Physical Calibration (`models.py`)

Inside `ModalityIsolatedPatchEmbed._calibrate_physical_streams`, raw Depth (`x_depth`) and Thermal (`x_therm`) slices execute inside an explicit `torch.amp.autocast(enabled=False)` `float32` block prior to entering `depth_therm_proj`. Valid pixels are identified strictly via $M_D = \mathbb{I}(x_{\text{depth}} > 10^{-6})$ and $M_T = \mathbb{I}(x_{\text{therm}} > 10^{-6})$ so zero-filled borders and dropped modalities never corrupt frame statistics.

For each frame, the module computes four orthogonal physical representations (`[B, 4, H, W]`):

1. **Coarse Standoff-Normalized Depth (`d_coarse`):** Divides valid depth pixels by the per-frame valid mean $\mu_D$ to remove global camera standoff distance, then applies learnable affine calibration ($\gamma_{\text{depth}}$ initialized to `1.0`, $\beta_{\text{depth}}$ initialized to `0.0`):
   $$d_{\text{coarse}} = \left(\frac{x_{\text{depth}}}{\max(\mu_D, 10^{-4})} \cdot \gamma_{\text{depth}} + \beta_{\text{depth}}\right) \odot M_D$$

2. **Fine Standardized Depth Relief (`d_fine`):** Standardizes valid depth deviations around $\mu_D$ and clamps extreme far-background outliers to $[-4.0, 4.0]$ to preserve sub-5 mm local surface geometry:
   $$d_{\text{fine}} = \text{clip}\!\left(\frac{(x_{\text{depth}} - \mu_D) \odot M_D}{\max\!\left(\sqrt{\sigma_D^2 + 10^{-12}},\; 10^{-6}\right)},\; -4.0,\; 4.0\right) \odot M_D$$

3. **Coarse Radiometric Thermal Anchor (`t_coarse`):** Preserves absolute scene-temperature regime via an identity-centered bounded sigmoid gain $2\sigma(\gamma_{\text{therm}}) \in (0, 2)$ ($\gamma_{\text{therm}}$ initialized to `0.0` so initial gain equals `1.0`) plus $\beta_{\text{therm}}$:
   $$t_{\text{coarse}} = \left(x_{\text{therm}} \cdot 2\sigma(\gamma_{\text{therm}}) + \beta_{\text{therm}}\right) \odot M_T$$

4. **Fine Standardized Thermal Contrast (`t_fine`):** Removes the ambient DC thermal pedestal and expands narrow 16-bit LWIR temperature gradients to unit variance before clamping hot outliers to $[-4.0, 4.0]$:
   $$t_{\text{fine}} = \text{clip}\!\left(\frac{(x_{\text{therm}} - \mu_T) \odot M_T}{\max\!\left(\sqrt{\sigma_T^2 + 10^{-12}},\; 10^{-6}\right)},\; -4.0,\; 4.0\right) \odot M_T$$

The `1e-12` variance stabilizer is strictly smaller than narrow-span `T16` variance ($\sigma_T^2 \approx 3.1 \times 10^{-7}$ on MM5) so thermal contrast remains unbiased, while the `1e-6` denominator floor prevents division by zero on uniform constant-temperature or 100% dropped frames.

---

### 2.3 Modality-Isolated Stem, Dirac Alignment & `scSE` Gating (`models.py`)

`ModalityIsolatedPatchEmbed` replaces `patch_embed1.proj` of the Mix Vision Transformer encoder to preserve ImageNet-pretrained photometric filters while integrating physical geometry and thermal contrast:

* **RGB Stream (`rgb_proj`):** Retains the pretrained `Conv2d(3, 64, kernel_size=7, stride=4, padding=3)` weights without altering input channel topology, producing `rgb_aligned` (`[B, 64, H/4, W/4]`).
* **Physical Stream (`depth_therm_proj` $\to$ `dt_alignment`):** Projects `[d_coarse, d_fine, t_coarse, t_fine]` (`[B, 4, H, W]`) through a Kaiming-initialized `Conv2d(4, 64, kernel_size=7, stride=4, padding=3)` (He et al., 2015), followed by a bias-free $1 \times 1$ `Conv2d(64, 64)` initialized with a Dirac delta identity kernel (`nn.init.dirac_`; Zagoruyko & Komodakis, 2017) to align physical token distributions to the RGB feature manifold (`dt_aligned`).
* **Additive Fusion & `scSE` Gating:** Combines streams element-wise (`fused = rgb_aligned + dt_aligned`) and applies Concurrent Spatial and Channel Squeeze & Excitation (`ConcurrentSpatialChannelSE`, reduction ratio `16`; Roy et al., 2018):
  $$F_{\text{out}} = \left(F_{\text{fused}} \odot \sigma(\text{MLP}(\text{GAP}(F_{\text{fused}})))\right) + \left(F_{\text{fused}} \odot \sigma(\text{Conv}_{1\times 1}(F_{\text{fused}}))\right)$$
  The channel branch (`cSE`) dynamically reweights modality-specific feature channels globally, while the spatial branch (`sSE`) suppresses noisy or missing sensor regions per pixel (for example, low-light RGB shadows or specular depth dropouts).
* **Dedicated Manifold Introspection (`forward_split`):** Exposes `(rgb_aligned, dt_aligned)` before additive fusion so `analyse_results.py` can project RGB and Depth+Thermal stem manifolds directly onto shared UMAP/t-SNE spaces.

---

### 2.4 Hierarchical SegFormer Backbone & Precision-Safe LoRA (`models.py`)

The fused `[B, 64, H/4, W/4]` stem tokens enter a 4-stage Mix Vision Transformer (`mit_b1` through `mit_b5`; Xie et al., 2021) backed by `segmentation_models_pytorch`, generating hierarchical feature maps at four spatial resolutions (for `480 x 640` inputs):

| Stage | Spatial Resolution | Stride | Channel Width (`mit_b1`–`mit_b5`) | Role |
| :---: | :---: | :---: | :---: | :--- |
| **Stage 1 (`c1`)** | `120 x 160` | 4 | `64` | High-resolution edges and fine surface boundaries |
| **Stage 2 (`c2`)** | `60 x 80` | 8 | `128` | Local part geometry and thermal-depth junctions |
| **Stage 3 (`c3`)** | `30 x 40` | 16 | `320` | Mid-level object structure and multi-modal context |
| **Stage 4 (`c4`)** | `15 x 20` | 32 | `512` | Global semantic context and Phase 1 JEPA latent target grid |

* **Optional Low-Rank Adaptation (`LoRALinear`):** When enabled (`use_lora: true`), `apply_lora_to_mit` wraps every attention query (`.q`) and key-value (`.kv`) linear projection with right-multiplied low-rank matrices $A \in \mathbb{R}^{d_{\text{in}} \times r}$ (Kaiming-uniform initialized) and $B \in \mathbb{R}^{r \times d_{\text{out}}}$ (zero initialized), computing $W_0 x + (x A B) \cdot (\alpha / r)$ (Hu et al., 2022).
* **Mixed-Precision & Serialization Integrity:** `LoRALinear` casts the adapter output and scaling factor to `base_out.dtype` so `bfloat16` autocast never silently upcasts attention outputs to `float32`, and registers `lora_alpha` as a persistent buffer so `instantiate_model_from_checkpoint` reconstructs exact rank and alpha values strictly from saved weights.
* **Dynamic Capacity Scaling:** When `dynamic_lora_rank: true` is active on high-capacity backbones (`mit_b3`, `mit_b4`, `mit_b5`), adapter rank and alpha automatically halve (`r: 8 -> 4`, `alpha: 16 -> 8`) to mitigate overfitting on compact multimodal datasets.

---

### 2.5 Batch-Size-Invariant All-MLP Decoder (`models.py`)

`SegFormerAllMLPDecoder` (Xie et al., 2021) aggregates multi-scale encoder representations into dense semantic predictions:

1. Four independent $1 \times 1$ convolutions project `c1`–`c4` (`[64, 128, 320, 512]`) to a shared embedding width (`embedding_dim = 256`).
2. Stages `c2`, `c3`, and `c4` bilinearly upsample (`align_corners=False`) to `c1`'s stride-4 resolution (`120 x 160`) and concatenate into `[B, 1024, H/4, W/4]`.
3. `linear_fuse` compresses the 1024-channel stack via `Conv2d(1024, 256, k=1, bias=False) -> GroupNorm(1, 256) -> ReLU(inplace=False) -> Dropout2d(0.1)`. Using `GroupNorm(1, 256)` (equivalent to per-sample LayerNorm across $C \times H \times W$; Wu & He, 2018) eliminates small-batch `BatchNorm2d` statistics drift under `batch_size = 6` and gradient accumulation, while out-of-place `ReLU` provides a clean intermediate feature hook for gated Grad-CAM.
4. `linear_pred` (`Conv2d(256, NumClasses, k=1)`) projects to class logits, followed by bilinear upsampling to the full input resolution `[B, NumClasses, H, W]`.

---

## 3. Phase 1: Self-Supervised MM-JEPA Pre-Training (`pretrain_jepa.py`)

Phase 1 adapts the ImageNet-initialized RGB backbone and randomly initialized physical stem to aligned RGB-D-T scenes without segmentation labels. Following the Joint-Embedding Predictive Architecture paradigm (Assran et al., 2023), `MultimodalJEPA` predicts missing scene representations strictly in Stage-4 latent space rather than reconstructing raw pixels.

### 3.1 Context Masking, EMA Target & Non-Leaking Predictor

* **Stride-32 Spatial Masking:** `JEPAPretrainDataset` samples non-overlapping $32 \times 32$ pixel patches (`mask_ratio = 0.60`, matching MiT Stage-4 stride 32) so every masked pixel patch maps 1-to-1 to a binary token in `latent_mask` (`[B, 1, 15, 20]`). On masked regions, RGB receives a learnable `encoder_mask_token` (`[1, 3, 1, 1]`), while Depth and Thermal remain `0.0` (treated as masked/invalid by $M_D$ and $M_T$).
* **Asymmetric Online / EMA Encoders:** The online `context_encoder` processes `x_visible` (masked + 15% Modality Dropout). The frozen `target_encoder` stays in `.eval()` mode, receives the clean unmasked `x_full`, and updates every optimizer step via an Exponential Moving Average (EMA) with a cosine momentum schedule from $\tau_{\text{base}} = 0.996$ to $1.0$ (Grill et al., 2020):
  $$\tau(t) = 1 - (1 - \tau_{\text{base}}) \cdot \frac{\cos(\pi t / T) + 1}{2}$$
  Both parameters and floating-point buffers follow EMA updates; non-floating-point buffers synchronize directly.
* **Non-Leaking `SpatialJEPAPredictor`:** Replaces masked spatial tokens in `z_context` with a learnable `mask_token` via `z_context * (1 - latent_mask) + mask_token * latent_mask` before adding asymmetric 2D sinusoidal positional encodings (`PositionalEncoding2D`, which allocates disjoint channel halves to X and Y coordinates). A residual depthwise-separable convolutional bottleneck (`3x3 DW -> BN -> GELU -> 3x3 DW -> BN -> GELU -> 1x1 (512 -> 1024) -> BN -> GELU -> 1x1 (1024 -> 512)`) outputs `z_pred`.

### 3.2 Pre-Training Objective & Schedule

All latent losses execute in `float32` outside `bfloat16` autocast for numerical stability:

$$\mathcal{L}_{\text{Phase1}} = \mathcal{L}_{\text{Target}} + 0.5\,\mathcal{L}_{\text{Ctx}} + 0.1\,\left(\mathcal{L}_{\text{Var}} + 0.05\,\mathcal{L}_{\text{Cov}}\right) + \mathcal{L}_{\text{Phys}}$$

1. **Hyperspherical Target Prediction (`Target`) & Context Consistency (`Ctx`):** Both `z_pred` and detached `z_target` are $L_2$-normalized along the channel dimension (`dim=1`) and evaluated using **channel-summed** squared Euclidean distance ($\|\hat{z}_{\text{pred}} - \hat{z}_{\text{target}}\|_2^2 = 2 - 2\cos\theta \in [0, 4]$; Grill et al., 2020), averaged separately over masked tokens (`Target`) and unmasked tokens (`Ctx`).
2. **Encoder-Level Spatial VICReg (`Var`, `Cov`):** Computed directly on unnormalized online representations `z_context` flattened across batch and spatial tokens ($N = B \times H_4 \times W_4 = 2400$ tokens per batch at `batch_size = 8`; Bardes et al., 2022):
   $$\mathcal{L}_{\text{Var}} = \frac{1}{C} \sum_{c=1}^{C} \max\!\left(0,\; 1 - \sqrt{\text{Var}(z_c) + 10^{-4}}\right), \qquad \mathcal{L}_{\text{Cov}} = \frac{1}{C} \sum_{i \neq j} \text{Cov}(z_i, z_j)^2$$
   Applying VICReg directly to `z_context` injects anti-collapse gradients into the encoder trunk rather than allowing the predictor to absorb them.
3. **Physical Calibration Prior (`Phys`):** Anchors the four learnable stem scalars around exact physical identity (`depth_scale = 1.0`, `depth_bias = 0.0`, `therm_scale = 0.0`, `therm_bias = 0.0`):
   $$\mathcal{L}_{\text{Phys}} = 0.01 \left[ (\gamma_{\text{depth}} - 1)^2 + \beta_{\text{depth}}^2 + \gamma_{\text{therm}}^2 + \beta_{\text{therm}}^2 \right]$$
4. **Optimization (`config.yaml`):** `AdamW` (`lr = 1e-4`, `min_lr = 1e-6`, `weight_decay = 0.04`; Loshchilov & Hutter, 2019), `batch_size = 8` (`drop_last = True`), `300` epochs, 15-epoch linear warmup followed by cosine decay, gradient clipping at `max_norm = 1.0`. The standalone foundation encoder (`jepa_context_encoder_{backbone}.pt`) exports atomically strictly after Epoch 300 completes.

---

## 4. Phase 2: Supervised Downstream Lifecycle (`train_downstream.py`)

`ExperimentManager` orchestrates a crash-resumable, five-stage finite state machine per `(backbone, trial, seed)`:

| Stage | Trainable Parameters | Objective & Schedule | Purpose |
| :--- | :--- | :--- | :--- |
| **1. `baseline`** | Decoder + `patch_embed1.proj` (MiT trunk frozen) | Up to `200` epochs, `lr = 1e-4`, patience `30` | Warm-start the All-MLP decoder atop the Phase 1 MM-JEPA encoder |
| **2. `hpo`** | Decoder + `patch_embed1.proj` (MiT trunk frozen) | Optuna TPE + Hyperband (`30` trials $\times$ `30` epochs, SQLite-backed) | Optimize `lr`, `weight_decay`, `gamma`, `dice_weight`, and `boundary_weight` on `val.csv` |
| **3. `hero`** | Decoder + `patch_embed1.proj` (MiT trunk frozen) | Up to `300` epochs, HPO-optimal params, patience `40` | Converge frozen-backbone decoder under optimal loss/LR hyperparameters |
| **4. `microtune`** | Full network with LLRD (or LoRA + Decoder + Stem if `use_lora=True`) | Up to `300` epochs, `lr = 1e-5`, multiplicative cosine decay, patience `35` | End-to-end joint adaptation followed by one-shot Blind Test TTA evaluation |
| **5. `export`** | Frozen `best_model.pt` | ONNX Opset 16 trace (`1 x 5 x H x W`, dynamic batch axis) | Produce deployment graph (`TMLPN_Downstream_v3.onnx`) for edge compilers |

### 4.1 Phase 1 $\to$ Phase 2 Transfer & Composite Segmentation Loss

* **Safe Foundation Transfer (`load_phase1_encoder_weights`):** Injects `jepa_context_encoder_{backbone}.pt` via `nn.Module.load_state_dict` (bypassing SMP's wrapper signature), automatically remapping unwrapped `.q.*`/`.kv.*` keys into `.original_layer.*` whenever LoRA is enabled. Fallback to `baseline_seed{seed}` weights is strictly restricted to `baseline` and `Control_Optimal` trials so Phase-1-divergent ablations never inherit mismatched foundation weights.
* **Deterministic Full-Split Class Statistics (`compute_dataset_statistics`):** Scans the unaugmented `train.csv` split once and caches Median Frequency Balancing weights ($\alpha_c = \text{median}(f) / f_c$; Eigen & Fergus, 2015) and median-normalized Global Volume Anchored Generalized Dice weights ($w_c \propto 1 / f_c^2$, clamped to $[10^{-6}, 10^{6}]$; Sudre et al., 2017), keyed by resolution, class count, and `train.csv` SHA-256 hash.
* **Composite Objective (`AlphaBalancedFocalGDLLoss`):** Combines three pixel-masked terms (clamping logits to $[-20, 20]$ and excluding `ignore_index = 255` and out-of-range labels):
  $$\mathcal{L}_{\text{Seg}} = \mathcal{L}_{\text{Focal}}(\alpha, \gamma) + \lambda_{\text{dice}}\,\mathcal{L}_{\text{GDL}}(w) + \lambda_{\text{bnd}}\,\mathcal{L}_{\text{Sobel}}$$
  * **Alpha-Balanced Focal Loss** (Lin et al., 2017) averaged strictly over valid pixels.
  * **Global Volume Anchored GDL** (Sudre et al., 2017) preventing rare-class gradient explosion on small micro-batches.
  * **Eroded-Interior Sobel Boundary Loss** applying grouped $3 \times 3$ Sobel filters to class probabilities and one-hot targets while eroding invalid masks by 1 pixel (`1 - max_pool2d(invalid, 3, 1, 1) > 0.5`) so rotation/ignore borders never generate spurious edge gradients.

### 4.2 Feature-Level Knowledge Distillation, LLRD & Blind Test Evaluation

* **Hierarchical Feature-Level KD (`feature_distillation_loss`):** `ml_pipeline.py` trains the teacher backbone (`mit_b5`) first within each seed cycle. Smaller student backbones (`mit_b1`–`mit_b4`) reconstruct the converged teacher strictly from its checkpoint topology (`instantiate_model_from_checkpoint`), freeze it in `.eval()` mode, and align all four matched MiT stages (`[64, 128, 320, 512]`) using scale-invariant channel-summed cosine MSE ($\lambda_{\text{kd}} = 0.25$; Romero et al., 2015).
* **Layer-Wise Learning Rate Decay & Multiplicative Cosine Schedule:** During `microtune`, `build_llrd_optimizer` retains `base_lr` (`1e-5`) on `decode_head`, `patch_embed1.proj`, and `lora_` parameters while decaying earlier transformer stages exponentially by `decay_rate` (`0.85`, or `0.75` under `adaptive_llrd_decay` for `mit_b3`/`b4`/`b5`; Clark et al., 2020): `block4` ($\times d^1$), `block3` ($\times d^2$), `block2` ($\times d^3$), `block1` ($\times d^4$). `build_cosine_scheduler` uses a multiplicative `LambdaLR` annealing to `min_lr_ratio = 0.01` (Loshchilov & Hutter, 2017) so exact inter-layer LLRD ratios stay invariant across all 300 epochs.
* **Gradient Accumulation & Guarded Stepping:** Trains with `batch_size = 6` and `gradient_accumulation_steps = 4` (effective batch size `24`), clipping gradients at `max_norm = 1.0`, verifying `torch.isfinite(p.grad).all()` before each optimizer step, and explicitly releasing per-batch output tensors to preserve VRAM headroom on `mit_b5`.
* **Gated Zero-Retention Explainability (`SegmentationGradCAM`):** Hooks `decode_head.linear_fuse[2]` (post-ReLU fused decoder features; Selvaraju et al., 2017) behind a gated `self._enabled` flag that remains `False` throughout training and toggles `True` strictly inside `generate_cam()` (`try/finally` with immediate `.detach()`), logging validation overlays to TensorBoard every 5 epochs with zero training VRAM overhead.
* **Blind Test-Set Isolation & TTA:** Early stopping, Optuna HPO, and automated optimal-backbone selection use `val.csv` (`val_mIoU_checkpoint`) exclusively. `test.csv` is evaluated strictly once after `microtune` finishes by loading `best_model.pt` and averaging Base and Horizontally-Flipped probability logits (Test-Time Augmentation).

---

## 5. First-Principles Design Considerations

### 5.1 Resolving `bfloat16` & INT8 Quantization Collapse on Narrow-Span `T16` / `D16`

Brenner et al. (2026) showed that raw single-channel depth and thermal encodings underperform multi-resolution encodings on MM5 (`70.66% -> 76.33%` depth mIoU; `72.67% -> 79.08%` thermal mIoU). Direct dynamic-range profiling of MM5's raw 16-bit `D16` and `T16` splits reveals the underlying numerical bottleneck:

* **Measured MM5 `T16` Distribution:** `p1 = 18241`, `p50 = 18358`, `p99 = 18411`, `max = 21663` (`p1`–`p99` spans `170` counts, or `0.0026` of `[0, 65535]`, with standard deviation $\sigma_T \approx 5.6 \times 10^{-4}$).
* **Collapse Without In-Graph Dual-Scaling:** Linear scaling by `65535.0` places `98%` of thermal pixels in `[0.27834, 0.28093]`. Under `bfloat16` (7 mantissa bits, $\text{ULP} = 2^{-9} = 0.001953$ on $[0.25, 0.5)$; Kalamkar et al., 2019), the entire `170`-level thermal scene collapses into **2 discrete values**. Under symmetric INT8 quantization calibrated to `max = 0.33056` ($\Delta = 0.002603$; Jacob et al., 2018; Nagel et al., 2021), it collapses into **1–2 integer bins** with a Signal-to-Quantization-Noise Ratio (SQNR) of **`-2.6 dB`** (Gray & Neuhoff, 1998).
* **Recovery via In-Graph `float32` Dual-Scaling:** Executing valid-pixel DC pedestal removal (`t_f - t_mean`), unit-variance expansion (`t_diff / sqrt(t_var + 1e-12)`), and `[-4.0, 4.0]` outlier clamping inside an explicit `float32` subgraph ($\text{ULP} = 2^{-25} \approx 2.98 \times 10^{-8}$, $512\times$ finer than one 16-bit count) preserves all `170` `T16` counts under `bfloat16` and expands active thermal scenes to **`~148` symmetric INT8 bins (`+40.8 dB` SQNR, a `+43.4 dB` gain)** while improving `D16` symmetric INT8 step resolution from `~34.4 mm` to **`~5.9 mm`**. Pairing `d_coarse`/`t_coarse` with `d_fine`/`t_fine` retains global standoff and absolute temperature regimes without requiring offline CPU preprocessing.

### 5.2 Eliminating Self-Supervised Latent Scale Distortion & Collapse

* **Why Channel-Summed Cosine MSE:** Naive `F.mse_loss` on $L_2$-normalized 512-channel Stage-4 vectors divides by $C = 512$, shrinking prediction gradients by $512\times$ relative to VICReg and physical priors. Summing across channels yields exact squared geodesic chord length $2 - 2\cos\theta \in [0, 4]$ independent of backbone width (`mit_b1`–`mit_b5`).
* **Why Encoder-Level Spatial VICReg:** Regularizing `z_pred` allows the predictor head to inflate output variance while `context_encoder` still collapses. Computing spatial VICReg across $2400$ unnormalized `z_context` tokens per batch directly enforces full-rank encoder representations even at small batch sizes (`batch_size = 8`).

### 5.3 Structural Boundaries, Reproducibility & Statistical Rigor

* **Control Plane vs. Data Plane Isolation:** `ml_pipeline.py` never mutates `config.yaml` in place; it writes isolated per-trial YAML files under `.pipeline_configs/` and injects process-level determinism (`PYTHONHASHSEED`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) and UTF-8 I/O (`PYTHONUTF8=1`, `PYTHONIOENCODING=utf-8:replace`) prior to spawning child Python interpreters. All checkpoints and JSON summaries write atomically via `.tmp` + `os.replace()`.
* **Multi-Seed Validation & Unconfounded Ablations:** All primary backbones and ablations execute across $N = 5$ fixed seeds (`[42, 1024, 2048, 4096, 8192]`; Bouthillier et al., 2021). `analyse_results.py` evaluates ablations against `Control_Optimal` (or dedicated unconfounded reference controls such as `Ablation_NoDynamicLoRA` vs. `Ablation_WithLoRA`) using paired two-sided t-tests, 95% confidence intervals, unbiased sample standard deviation (`ddof=1`), and Benjamini-Hochberg FDR correction ($\alpha = 0.05$; Benjamini & Hochberg, 1995), while explicitly skipping degenerate trials (e.g., self-distillation when optimal backbone equals `teacher_backbone`) so they never dilute corrected p-values.

---

## 6. Repository Structure

```text
.
├── config.yaml                  # Master training, HPO, KD, and ONNX export configuration
├── config_utils.py              # YAML loader and CLI runtime override parser
├── dataset_jepa.py              # 5-channel RGB-D-T loaders, stats cache, and TTA wrapper
├── freeze_splits.py             # Canonical split adapter with rarest-mask stratification & audit
├── models.py                    # ModalityIsolatedPatchEmbed, MultimodalJEPA, TMLPN_Downstream_v3
├── pretrain_jepa.py             # Phase 1 self-supervised MM-JEPA + encoder VICReg trainer
├── train_downstream.py          # Phase 2 5-stage downstream engine (Baseline -> Export)
├── ml_pipeline.py               # Multi-seed (N=5) orchestrator, Phase 1 reuse, UTF-8 I/O & alerts
├── analyse_results.py           # Paired-t + BH-FDR evaluator and Stage-2 UMAP/t-SNE renderer
├── validate_pipeline.py         # 9-check pre-flight architectural, T16 bf16, and ONNX validator
├── diagram_v3.png               # TMLPN v3 forward-pass architecture diagram
├── dataset/
│   └── MM5/                     # Raw canonical benchmark data (RGB, D16 Depth, T16 Thermal, Masks)
├── data/
│   └── splits/MM5/              # Frozen train/val/test CSVs, classes.txt, stats & weight caches
├── weights/
│   └── TMLPN_Downstream_v3/     # Phase 1 checkpoints and converged context encoder exports
├── results/
│   └── TMLPN_Downstream_v3/     # Phase 2 run artifacts, TensorBoard logs, ONNX graphs & plots
└── .pipeline_configs/           # Immutable per-trial YAML snapshots generated by ml_pipeline.py
```

---

## 7. Environment & Dataset Preparation

### 7.1 Environment Setup

Dependencies are managed with `uv`. Install the project environment and optional ONNX parity verification packages:

```bash
uv sync
# Optional: verify exported ONNX Opset 16 graph structure and numerical parity
uv add --dev onnx onnxruntime
```

For automated crash notifications from `ml_pipeline.py`, define SMTP credentials in a local `.env` file (excluded from version control):

```env
SMTP_SERVER=smtp.gmail.com
SMTP_PORT=587
SMTP_SENDER=sender@example.com
SMTP_PASSWORD=app_specific_password
ALERT_RECIPIENT=recipient@example.com
```

### 7.2 Canonical Dataset Directory Layout

Map raw 8-bit RGB, single-channel 16-bit Depth (`D16`), single-channel 16-bit Thermal (`T16`), and single-channel integer segmentation masks (`0..C-1`, `255` = ignore) under `dataset/<DATASET_NAME>/`:

```text
dataset/MM5/
├── RGB/                   # 8-bit 3-channel RGB PNG/JPG frames
├── Depth/                 # Raw single-channel 16-bit depth PNGs (D16)
├── Thermal/               # Raw single-channel 16-bit LWIR thermal PNGs (T16)
├── Class_Annotations/     # Single-channel grayscale class masks
├── train_dataset.csv      # Official canonical training split
├── eval_dataset.csv       # Official canonical evaluation split
├── classes.txt            # One class name per line (0-indexed)
└── metadata.json          # Sensor normalization constants (depth_max_mm, thermal_max_raw)
```

> **Data-Contract Constraint:** Do not place pre-encoded 3-channel RGB-mapped depth or thermal images (such as `T24` or colorized depth maps) into `Depth/` or `Thermal/`. `BaseRGBDTDataset` reads physical modalities with `cv2.IMREAD_ANYDEPTH`, which expects raw single-channel 16-bit sensor frames (`D16`/`T16`).

---

## 8. End-to-End Execution Workflow

### 8.1 Freeze Stratified Train / Val / Test Splits

Convert the canonical `train_dataset.csv` and `eval_dataset.csv` into locked, leakage-checked 3-way manifests (`train.csv`, `val.csv`, `test.csv`, `classes.txt`, and `split_audit.json`) stratified by the rarest foreground class in each ground-truth mask (Kohavi, 1995; Sechidis et al., 2011):

```bash
uv run freeze_splits.py --dataset MM5 --stratify_by_mask --seed 42
```

* For sequential captures containing scene or trajectory IDs, pass `--group_col <column_name>` or `--group_regex "<pattern>"` to enforce group-disjoint `StratifiedGroupKFold(n_splits=2)` partitioning between `val.csv` and `test.csv`.
* Verify `"leakage_detected": false` in `data/splits/MM5/split_audit.json` before launching training.

### 8.2 Run Pre-Flight Architecture & Parity Validation

Execute all 9 automated checks before starting GPU runs:

```bash
uv run validate_pipeline.py --device cuda --opset 16
```

The suite validates:
1. Dual-scale `float32` calibration, MM5 narrow-span `T16` survival under `bfloat16` autocast, outlier clamping (`[-4, 4]`), zero-variance gradient stability, and 100% Depth+Thermal dropout.
2. Asymmetric 2D positional encoding, stride-32 mask pooling, predictor non-leakage, and non-multiple-of-32 resolution rejection.
3. Phase 1 MM-JEPA forward/backward flow, encoder-level VICReg gradients, strict resume reload, and EMA target synchronization.
4. Phase 1 $\to$ Phase 2 weight transfer, LoRA key remapping (`.q`/`.kv` $\to$ `.original_layer.*`), `bfloat16` output dtype preservation, and checkpoint topology reconstruction.
5. `TMLPN_Downstream_v3` forward/backward stability, all-ignore mask handling, LLRD parameter grouping, and multiplicative cosine ratio invariance.
6. Cross-ablation Teacher KD checkpoint reconstruction and $O(1)$ cosine-MSE scale across all 4 MiT stages.
7. Gated zero-retention `SegmentationGradCAM` hooks during training and clean heatmap generation during evaluation.
8. ONNX Opset 16 export, `onnx.checker.check_model`, and PyTorch vs. ONNXRuntime numerical parity (`max_abs_diff < 1e-4`) on dynamic batches (`B = 2`) including narrow-span `D16`/`T16` frames.
9. Orchestrator ablation-key validation, strict Phase 1 equivalence checking, naive-fusion manifold guards, and t-SNE/UMAP parameter bounds.

### 8.3 Launch the $N=5$ Multi-Seed Matrix

`ml_pipeline.py` runs three automated stages across seeds `[42, 1024, 2048, 4096, 8192]` (Bouthillier et al., 2021):
* **Part 1 (Primary Baselines):** Trains `mit_b5` (teacher) first per seed, followed by `mit_b1`–`mit_b4` (students with Feature-Level KD).
* **Validation-Only Backbone Selection:** Selects the highest-performing backbone strictly via mean `val_mIoU_checkpoint` on `val.csv`, preserving blind `test.csv` isolation.
* **Parts 2 & 3 (Ablation & Component Isolation Matrices):** Evaluates each architectural component on the optimal backbone, reusing compatible Phase 1 encoders when an ablation modifies only Phase 2 parameters and recording degenerate trials (such as self-distillation when `optimal_backbone == teacher_backbone`) in `skipped_ablations.json`.

**Windows PowerShell (UTF-8 logging enabled automatically by `ml_pipeline.py`):**

```powershell
[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false)

uv run ml_pipeline.py `
  --dataset MM5 `
  --model TMLPN_Downstream_v3 `
  --config config.yaml `
  --backbones mit_b1 mit_b2 mit_b3 mit_b4 mit_b5 `
  *>&1 | Tee-Object -FilePath pipeline_mm5_n5.log -Append
```

**Linux / macOS (`tmux` recommended for multi-day runs):**

```bash
uv run ml_pipeline.py \
  --dataset MM5 \
  --model TMLPN_Downstream_v3 \
  --config config.yaml \
  --backbones mit_b1 mit_b2 mit_b3 mit_b4 mit_b5 \
  2>&1 | tee -a pipeline_mm5_n5.log
```

* **Crash Recovery:** Re-run the exact same command after any interruption. Completed Phase 1 exports, mid-epoch `checkpoint.pt` files, Optuna SQLite trials (`hpo_sweep.db`), and completed Phase 2 `results.json` runs resume idempotently. Fatal tracebacks are persisted to `pipeline_errors.log`.
* **Live Monitoring:**
  ```bash
  # TensorBoard (losses, validation mIoU, learning rate, Grad-CAM overlays)
  uv run tensorboard --logdir results/TMLPN_Downstream_v3/MM5

  # Optuna HPO Dashboard (point to an active HPO phase SQLite DB)
  optuna-dashboard sqlite:///results/TMLPN_Downstream_v3/MM5/<backbone_trial>/<timestamp>_Hpo/hpo_sweep.db
  ```

### 8.4 Statistical Evaluation & Latent Manifold Analysis

Once training finishes, compute multi-seed summaries (`ddof=1`), paired two-sided t-tests with 95% confidence intervals, Benjamini-Hochberg FDR significance (Benjamini & Hochberg, 1995), progression plots, and full-test uniform UMAP/t-SNE latent visualizations:

```bash
# Fast statistical summary and metric plots only
uv run analyse_results.py --model TMLPN_Downstream_v3 --dataset MM5 --skip_latents

# Full evaluation including Stage-2 Microtune UMAP/t-SNE manifold comparisons
uv run analyse_results.py --model TMLPN_Downstream_v3 --dataset MM5
```

Generated artifacts under `results/TMLPN_Downstream_v3/MM5/`:
* `analysis.json`: Complete primary baseline and ablation statistics with FDR-corrected p-values and skipped-trial metadata.
* `analysis_plots/phase_progression_trajectory.png`: Ordered `Baseline -> Hero -> Microtune` validation mIoU trajectory (`Mean ± SD`).
* `analysis_plots/ablation_statistics.png`: Blind test TTA mIoU bar chart with unbiased error bars and BH-FDR significance annotations (`*`, `**`, `***`, and `†` for custom unconfounded controls).
* `analysis_plots/manifold_progression_*.png`: Side-by-side Phase 1 vs. Phase 2 modality alignment (`RGB` vs. `Depth+Thermal`) and Stage-4 semantic class separation manifolds.

---

## 9. Edge Deployment & Mixed-Precision Contract

Each completed run exports a standalone ONNX Opset 16 deployment artifact to:

```text
results/TMLPN_Downstream_v3/<dataset>/<backbone_trial>/*_Export/deployment/TMLPN_Downstream_v3.onnx
```

* **Graph I/O Contract:**
  * Input: `input_5channel` — `float32[batch_size, 5, H, W]` (Z-scored RGB in channels `0:3`, raw linear `[0, 1]` `D16` in channel `3`, raw linear `[0, 1]` `T16` in channel `4`).
  * Output: `output_mask` — `float32[batch_size, NumClasses, H, W]` (unnormalized class logits; apply `argmax(dim=1)` for class IDs).
* **Mandatory INT8 Compiler Boundary (TensorRT / RKNN):**
  When compiling the ONNX graph to INT8 for edge accelerators (such as Jetson Orin Nano via TensorRT or Orange Pi 5 via RKNN), pin `input_5channel` and the lightweight calibration subgraph inside `ModalityIsolatedPatchEmbed._calibrate_physical_streams` (`Greater`, `ReduceSum`, `Div`, `Sub`, `Mul`, `Sqrt`, `Clip`, `Where`, `Sigmoid`, `Concat`) to **FP32**. Quantize all downstream convolutions, `scSE` blocks, MiT transformer stages, and the All-MLP decoder (`> 99.5%` of total compute) to **FP16 or INT8**. Quantizing `input_5channel` prior to DC pedestal subtraction destroys narrow-span `T16` thermal contrast before dual-scale expansion occurs.

---

## 10. Acknowledgments & Dataset Attribution

This work uses the **MM5 Multimodal Image Dataset** (RGB, 16-bit Depth `D16`, 16-bit LWIR Thermal `T16`, and pixel-level class annotations) for pre-training, downstream benchmarking, and ablation evaluation. The example input modalities and segmentation visualization shown in `diagram_v3.png` are derived from the MM5 dataset.

We gratefully acknowledge **Martin Brenner, Napoleon H. Reyes, Teo Susnjak, and Andre L. C. Barczak** for capturing, calibrating, annotating, and releasing the MM5 dataset and accompanying utilities to the research community:

* **Dataset Repository (Figshare):** [https://doi.org/10.6084/m9.figshare.28722164](https://doi.org/10.6084/m9.figshare.28722164)
* **Official Code & Documentation (GitHub):** [https://github.com/martinbrennernz/MM5-Dataset](https://github.com/martinbrennernz/MM5-Dataset)
* **Journal Publication (*Information Fusion*):** [https://doi.org/10.1016/j.inffus.2025.103516](https://doi.org/10.1016/j.inffus.2025.103516)

In accordance with the MM5 authors' usage guidelines, anyone using this repository with the MM5 dataset should cite both the dataset and the journal publication:

```bibtex
@misc{brenner2025mm5dataset,
  author    = {Brenner, Martin and Reyes, Napoleon and Susnjak, Teo and Barczak, Andre},
  title     = {{MM5: Multimodal Image Dataset}},
  year      = {2025},
  publisher = {figshare},
  doi       = {10.6084/m9.figshare.28722164},
  url       = {[https://doi.org/10.6084/m9.figshare.28722164](https://doi.org/10.6084/m9.figshare.28722164)}
}

@article{BRENNER2026103516,
  title   = {{MM5: Multimodal image capture and dataset generation for RGB, depth, thermal, UV, and NIR}},
  author  = {Brenner, Martin and Reyes, Napoleon H. and Susnjak, Teo and Barczak, Andre L. C.},
  journal = {Information Fusion},
  volume  = {126},
  pages   = {103516},
  year    = {2026},
  issn    = {1566-2535},
  doi     = {10.1016/j.inffus.2025.103516}
}
```

---

## 11. References

* Assran, M., Duval, Q., Misra, I., Bojanowski, P., Vincent, P., Rabbat, M., LeCun, Y., & Ballas, N. (2023). Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture. *CVPR*.
* Bardes, A., Ponce, J., & LeCun, Y. (2022). VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning. *ICLR*.
* Benjamini, Y., & Hochberg, Y. (1995). Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing. *Journal of the Royal Statistical Society: Series B (Methodological)*, 57(1), 289–300.
* Bouthillier, X., Delaunay, P., Bronzi, M., Trofimov, A., Nichyporuk, B., Szeto, J., ... & Vincent, P. (2021). Accounting for Variance in Machine Learning Benchmarks. *MLSys*.
* Brenner, M., Reyes, N., Susnjak, T., & Barczak, A. (2025). *MM5: Multimodal Image Dataset*. figshare. Dataset. https://doi.org/10.6084/m9.figshare.28722164
* Brenner, M., Reyes, N. H., Susnjak, T., & Barczak, A. L. C. (2026). MM5: Multimodal image capture and dataset generation for RGB, depth, thermal, UV, and NIR. *Information Fusion*, 126, 103516. https://doi.org/10.1016/j.inffus.2025.103516
* Clark, K., Luong, M.-T., Le, Q. V., & Manning, C. D. (2020). ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators. *ICLR*.
* Dower, S. (2016). PEP 528 – Change Windows console encoding to UTF-8. *Python Enhancement Proposals*.
* Eigen, D., & Fergus, R. (2015). Predicting Depth, Surface Normals and Semantic Labels with a Common Multi-Scale Convolutional Architecture. *ICCV*.
* Gray, R. M., & Neuhoff, D. L. (1998). Quantization. *IEEE Transactions on Information Theory*, 44(6), 2325–2383.
* Grill, J.-B., Strub, F., Altché, F., Tallec, C., Richemond, P. H., Buchatskaya, E., ... & Valko, M. (2020). Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning. *NeurIPS*.
* He, K., Zhang, X., Ren, S., & Sun, J. (2015). Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification. *ICCV*.
* Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). LoRA: Low-Rank Adaptation of Large Language Models. *ICLR*.
* Jacob, B., Kligys, S., Chen, B., Zhu, M., Tang, M., Howard, A., Adam, H., & Kalenichenko, D. (2018). Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference. *CVPR*.
* Kalamkar, D., Mudigere, D., Mellempudi, N., Das, D., Banerjee, K., Avancha, S., ... & Dubey, P. (2019). A Study of BFLOAT16 for Deep Learning Training. *arXiv preprint arXiv:1905.12322*.
* Kohavi, R. (1995). A Study of Cross-Validation and Bootstrap for Accuracy Estimation and Model Selection. *IJCAI*.
* Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). Focal Loss for Dense Object Detection. *ICCV*.
* Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic Gradient Descent with Warm Restarts. *ICLR*.
* Loshchilov, I., & Hutter, F. (2019). Decoupled Weight Decay Regularization. *ICLR*.
* Nagel, M., Fournarakis, M., Amjad, R. A., Bondarenko, Y., van Baalen, M., & Blankevoort, T. (2021). A White Paper on Neural Network Quantization. *arXiv preprint arXiv:2106.08295*.
* Neverova, N., Wolf, C., Taylor, G., & Nebiyou, F. (2015). ModDrop: Adaptive Multi-Modal Dropout for Data Fusion. *CVPR*.
* Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., ... & Chintala, S. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. *NeurIPS*.
* Romero, A., Ballas, N., Kahou, S. E., Chassang, A., Gatta, C., & Bengio, Y. (2015). FitNets: Hints for Thin Deep Nets. *ICLR*.
* Roy, A. G., Navab, N., & Wachinger, C. (2018). Concurrent Spatial and Channel 'Squeeze & Excitation' in Fully Convolutional Networks. *MICCAI*.
* Sechidis, K., Tsoumakas, G., & Vlahavas, I. (2011). On the Stratification of Multi-Label Data. *ECML-PKDD*.
* Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. *ICCV*.
* Stinner, V. (2016). PEP 540 – Add a new UTF-8 Mode. *Python Enhancement Proposals*.
* Sudre, C. H., Li, W., Vercauteren, T., Ourselin, S., & Jorge Cardoso, M. (2017). Generalised Dice Overlap as a Deep Learning Loss Function for Highly Unbalanced Segmentations. *DLMIA / MICCAI*.
* Wu, Y., & He, K. (2018). Group Normalization. *ECCV*.
* Xie, E., Wang, W., Yu, Z., Anandkumar, A., Alvarez, J. M., & Luo, P. (2021). SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers. *NeurIPS*.
* Zagoruyko, S., & Komodakis, N. (2017). DiracNets: Training Very Deep Neural Networks Without Skip-Connections. *arXiv preprint arXiv:1706.00388*.