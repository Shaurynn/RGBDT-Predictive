# In-Graph Physical Calibration and Joint-Embedding Predictive Pre-Training for Multimodal RGB-D-T Semantic Segmentation

**TMLPN v3** (`TMLPN_Downstream_v3` / `MultimodalJEPA`)

---

## Abstract

Dense semantic segmentation with aligned RGB, 16-bit metric depth (`D16`), and 16-bit long-wave infrared thermal (`T16`) imagery faces two coupled bottlenecks that standard RGB-centric pipelines overlook: severe dynamic-range collapse when narrow-span 16-bit physical signals enter low-precision arithmetic, and texture-driven overfitting when ImageNet-pretrained backbones dominate multimodal fine-tuning. We present **TMLPN v3**, a multimodal segmentation framework built around three components: (i) an in-graph `float32` dual-scale physical calibration module that preserves raw 16-bit thermal and metric depth resolution under `bfloat16` training and INT8 edge quantization without offline preprocessing; (ii) a modality-isolated dual-branch tokenization stem (`ModalityIsolatedPatchEmbed`) with Dirac alignment and concurrent spatial-channel attention (`scSE`) that shields photometric features from uncalibrated sensor voids; and (iii) a Phase 1 Multimodal Joint-Embedding Predictive Architecture (MM-JEPA) regularized with encoder-level spatial VICReg. Evaluated across five deterministic seeds on the MM5 RGB-D-T benchmark, TMLPN v3 (`mit_b4`) achieves **`0.8270 ± 0.0119`** blind test TTA mIoU. Under matched unconfounded fine-tuning, Phase 1 MM-JEPA outperforms supervised ImageNet-1K initialization by **`+0.0333`** mIoU (`p = 0.0033`, `5/5` seeds) while cutting the validation–test generalization gap by **`53.3%`** (`-0.0358` vs. `-0.0767`) and inter-seed variance by **`31.6%`**. Systematic 22-variant ablations and interventional diagnostics further show that removing the modality-isolated stem degrades accuracy by **`-0.1127`** mIoU, disabling VICReg covariance induces dimensional collapse (`-0.0295`), and standard downstream heuristics—feature-level knowledge distillation, adaptive layer-wise learning rate decay, low-rank adapters, and unbounded frozen-encoder HPO boundary weights—actively cap performance unless removed or bounded.

---

## 1. Introduction

Visual perception in unconstrained environments routinely encounters conditions where visible-spectrum RGB cues become ambiguous or unreliable: visually identical objects with different surface materials or temperatures, low-illumination scenes, and reflective surfaces. Co-registered active metric depth (`D16`) and passive long-wave infrared thermal (`T16`) sensors supply complementary geometric and radiometric information. In practice, however, incorporating raw 16-bit depth and thermal streams into modern vision transformer segmentation pipelines introduces two structural failure modes.

The first failure mode is numerical. Indoor and ambient LWIR thermal imagery concentrates almost all scene contrast within a narrow band above a large constant ambient pedestal. On the MM5 benchmark (Brenner et al., 2025, 2026), 98% of `T16` thermal pixels span just 170 discrete counts out of 65,535 (`0.26%` of the sensor range). Under standard linear `[0, 1]` normalization, `bfloat16` mixed-precision arithmetic collapses the entire thermal signal into two discrete levels, and symmetric INT8 post-training quantization collapses it to one or two integer bins (`-2.6 dB` SQNR). Prior work mitigates this by pre-computing multi-channel hand-crafted encodings on the CPU (Brenner et al., 2026), which shifts sensor conditioning outside the neural graph and complicates real-time edge deployment.

The second failure mode is representational and architectural. Concatenating raw RGB, depth, and thermal channels into a single early convolution mixes heterogeneous noise distributions and lets active depth dropouts—such as specular voids on mirrors or glass—corrupt photometric filters directly. Even when a separate stem is used, initializing a hierarchical transformer strictly from supervised ImageNet-1K weights biases attention layers toward RGB texture statistics (Geirhos et al., 2019; He et al., 2019). On compact multimodal benchmarks, this induces a sharp validation–test divergence: the model fits in-distribution RGB correlations closely on validation data while failing on blind test scenes where thermal or geometric cues must override RGB appearance.

We address both failure modes in **TMLPN v3** by enforcing a clean separation between raw sensor ingestion and in-graph physical conditioning, paired with latent-space self-supervised multimodal pre-training (Figure 1). Specifically, our work makes four contributions:

* **In-Graph `float32` Dual-Scale Physical Calibration:** We embed valid-pixel-masked standoff normalization, ambient pedestal removal, and unit-variance contrast expansion directly inside the model graph in an explicit `float32` block, recovering `+43.4 dB` of INT8 thermal SQNR and `5.9 mm` depth resolution inside a single ONNX Opset 16 export with zero offline preprocessing.
* **Modality-Isolated Physical Stem:** We decouple pretrained RGB patch projection from calibrated 4-channel Depth+Thermal tokenization via a parallel stem (`ModalityIsolatedPatchEmbed`), Dirac-initialized alignment, and `scSE` gating, preventing specular depth voids from corrupting RGB features (`+0.1127` blind test mIoU over naive 5-channel early fusion).
* **Encoder-Level Spatial VICReg for Multimodal JEPA:** We adapt Joint-Embedding Predictive Pre-Training (Assran et al., 2023) to aligned RGB-D-T scenes using stride-32 masking, channel-summed hyperspherical cosine loss, and spatial VICReg applied directly to online encoder tokens rather than predictor outputs, eliminating dimensional collapse (`+0.0295` mIoU) and halving the ImageNet validation–test generalization gap (`+0.0333` blind test mIoU over matched ImageNet transfer).
* **Controlled Multi-Seed Ablation and Causal Scaling Audit:** Across 5 fixed seeds, 22 paired ablation and external control hypotheses, a $2 \times 2$ optimization factorial, and interventional `mit_b4` vs. `mit_b5` experiments, we isolate which architectural components drive generalization and expose failure modes in feature-level knowledge distillation, adaptive LLRD, LoRA fine-tuning, and frozen-encoder hyperparameter transfer.

![Figure 1: TMLPN v3 end-to-end multimodal segmentation architecture.](assets/diagram_v3.png)

---

## 2. Related Work

**Multimodal RGB-D-T Fusion and Physical Conditioning.** Dense multimodal segmentation architectures generally follow either early channel concatenation, parallel dual-encoder fusion, or late logit ensembling. Early fusion minimizes parameter count but mixes disparate sensor noise profiles and missing-value artifacts before feature extraction. Parallel modality-specific encoders preserve modality statistics at the expense of doubling inference latency and memory footprint. Modality dropout (Neverova et al., 2016) improves resilience to missing streams by randomly zeroing sensor channels during training, while concurrent spatial and channel attention (`scSE`; Roy et al., 2018) enables per-pixel and per-channel reweighting after feature merging. On the MM5 RGB-D-T-UV-NIR benchmark, Brenner et al. (2026) demonstrated that raw single-channel `D16` and `T16` encodings substantially trail multi-resolution offline encodings. Our in-graph dual-scale calibration achieves comparable dynamic-range recovery natively inside the compute graph, avoiding offline host preprocessing and preserving numerical fidelity under `bfloat16` (Kalamkar et al., 2019) and INT8 quantization (Jacob et al., 2018; Nagel et al., 2021).

**Latent-Space Self-Supervised Pre-Training.** Predictive self-supervised frameworks avoid pixel-level reconstruction noise by predicting masked representations in an abstract latent space. BYOL (Grill et al., 2020) and I-JEPA (Assran et al., 2023) pair an online context encoder with a momentum-updated exponential moving average (EMA) target encoder, stabilizing representation learning through cosine momentum schedules and hyperspherical prediction objectives. To prevent informational collapse without contrastive negative pairs, VICReg (Bardes et al., 2022) constrains embedding variance above a fixed margin while decorrelating off-diagonal feature covariances. TMLPN v3 extends this paradigm to aligned RGB-D-T imagery by masking both spatial regions and random physical streams in the online context view while applying spatial VICReg directly to unnormalized Stage-4 encoder tokens.

**Dense Vision Transformer Adaptation.** Hierarchical transformers such as SegFormer (Xie et al., 2021) pair multi-scale Mix Vision Transformer (`MiT`) encoders with lightweight All-MLP decoders that fuse features across strides 4 through 32. When transferring large pretrained transformers to compact downstream datasets, standard practice frequently adds regularization or parameter-efficient mechanisms: Layer-Wise Learning Rate Decay (LLRD; Clark et al., 2020; Bao et al., 2022) to protect shallow pretrained filters, Low-Rank Adaptation (LoRA; Hu et al., 2022) to constrain attention updates, or feature-level Knowledge Distillation (KD; Hinton et al., 2015; Romero et al., 2015) from a larger teacher backbone. Recent empirical studies caution that teacher capacity mismatches can degrade distillation (Cho & Hariharan, 2019) and that LoRA underfits under large domain shifts (Biderman et al., 2024). Our factorial ablations on MM5 directly test these adaptation mechanisms under matched multi-seed controls.

---

## 3. Method

TMLPN v3 enforces an explicit boundary between the **Data Plane** (raw 5-channel sensor ingestion) and the **Model Compute Graph** (in-graph physical calibration, isolated tokenization, cross-modal fusion, hierarchical encoding, and multi-scale decoding).

### 3.1 Data-Plane Input Contract

All training, validation, and test-time augmentation loaders (`dataset_jepa.py`) emit a uniform 5-channel tensor $X \in \mathbb{R}^{5 \times H \times W}$ at default resolution $480 \times 640$ (constrained strictly to multiples of 32 so pixel patches align with Stage-4 stride-32 tokens):

| Channel Index | Modality | Disk Ingestion | Resize / Rotation Interpolation | Scaling & Normalization |
| :---: | :--- | :--- | :--- | :--- |
| **`0:3`** | RGB | 8-bit `IMREAD_COLOR` (BGR $\to$ RGB) | `INTER_LINEAR` / `BILINEAR` | Dataset Z-score standardization from cached `train.csv` statistics |
| **`3`** | Depth (`D16`) | Native 16-bit `IMREAD_ANYDEPTH` | `INTER_NEAREST` / `NEAREST` (zero-fill) | Linear division by `depth_max_mm` (from `metadata.json`, default `10000.0`) |
| **`4`** | LWIR Thermal (`T16`) | Native 16-bit `IMREAD_ANYDEPTH` | `INTER_NEAREST` / `NEAREST` (zero-fill) | Linear division by `thermal_max_raw` (from `metadata.json`, default `65535.0`) |

Z-score standardization applies strictly to RGB channels `0:3`. Depth and thermal channels remain in their linear `[0, 1]` physical domain so `0.0` unambiguously denotes invalid sensor returns, rotation borders, or dropped modalities without introducing mean-shift bias. Geometric training augmentations synchronize horizontal flipping ($p = 0.5$) and planar rotation ($\theta \in [-15^\circ, +15^\circ]$, $p = 0.5$, filling ground-truth mask borders with `ignore_index = 255`); vertical flipping is disabled to preserve gravity priors, and photometric jitter modifies only RGB channels `0:3`. Independent modality dropout ($p = 0.15$; Neverova et al., 2016) zeros either the depth or thermal channel during training. In Phase 1 pre-training, modality dropout applies exclusively to the online context input while leaving the EMA target input clean.

### 3.2 In-Graph `float32` Dual-Scale Physical Calibration

Direct profiling of MM5's raw 16-bit thermal split shows `p1 = 18241`, `p50 = 18358`, `p99 = 18411`, and `max = 21663`: 98% of active thermal pixels occupy a 170-count window (`[0.27834, 0.28093]` after dividing by `65535.0`, with $\sigma_T \approx 5.6 \times 10^{-4}$ and $\sigma_T^2 \approx 3.1 \times 10^{-7}$). On $[0.25, 0.5)$, `bfloat16` carries a 7-bit mantissa with $\text{ULP} = 2^{-9} = 0.001953$ (Kalamkar et al., 2019), collapsing all 170 thermal levels into 2 discrete values. Under symmetric INT8 quantization calibrated to `max = 0.33056` ($\Delta = 0.002603$; Jacob et al., 2018; Nagel et al., 2021), the signal collapses to 1–2 integer bins with a Signal-to-Quantization-Noise Ratio (SQNR; Gray & Neuhoff, 1998) of `-2.6 dB`.

To resolve this inside the neural graph, `ModalityIsolatedPatchEmbed._calibrate_physical_streams` executes raw depth ($x_D$) and thermal ($x_T$) conditioning inside an explicit `torch.amp.autocast(enabled=False)` `float32` subgraph ($\text{ULP} = 2^{-25} \approx 2.98 \times 10^{-8}$, $512\times$ finer than one 16-bit count) before any low-precision convolution. Valid pixels are masked via $M_D = \mathbb{I}(x_D > 10^{-6})$ and $M_T = \mathbb{I}(x_T > 10^{-6})$ so invalid returns, borders, and dropped streams never bias per-frame statistics ($\mu_D, \sigma_D^2, \mu_T, \sigma_T^2$). Each frame is expanded into four physical channels $[d_{\text{coarse}}, d_{\text{fine}}, t_{\text{coarse}}, t_{\text{fine}}] \in \mathbb{R}^{4 \times H \times W}$:

$$d_{\text{coarse}} = \left(\frac{x_D}{\max(\mu_D, 10^{-4})} \cdot \gamma_D + \beta_D\right) \odot M_D, \qquad d_{\text{fine}} = \text{clip}\!\left(\frac{(x_D - \mu_D) \odot M_D}{\max\!\left(\sqrt{\sigma_D^2 + 10^{-12}},\; 10^{-6}\right)},\; -4.0,\; 4.0\right) \odot M_D$$

$$t_{\text{coarse}} = \left(x_T \cdot 2\sigma(\gamma_T) + \beta_T\right) \odot M_T, \qquad t_{\text{fine}} = \text{clip}\!\left(\frac{(x_T - \mu_T) \odot M_T}{\max\!\left(\sqrt{\sigma_T^2 + 10^{-12}},\; 10^{-6}\right)},\; -4.0,\; 4.0\right) \odot M_T$$

Here $\gamma_D, \beta_D, \gamma_T, \beta_T$ are learnable scalars initialized to exact identity ($\gamma_D = 1.0$, $\beta_D = 0.0$, $\gamma_T = 0.0$ so $2\sigma(\gamma_T) = 1.0$, $\beta_T = 0.0$). The $10^{-12}$ variance stabilizer sits two orders of magnitude below MM5's thermal variance ($\sigma_T^2 \approx 3.1 \times 10^{-7}$), keeping local thermal contrast unbiased, while the $10^{-6}$ denominator floor guarantees finite gradients on uniform or fully dropped frames. This dual-scale expansion preserves all 170 `T16` levels under `bfloat16`, expands active thermal scenes to `~148` symmetric INT8 bins (`+40.8 dB` SQNR, a `+43.4 dB` gain), and refines `D16` symmetric INT8 resolution from `~34.4 mm` to `~5.9 mm`, while `d_coarse` and `t_coarse` retain global standoff distance and absolute scene temperature.

### 3.3 Modality-Isolated Tokenization, Dirac Alignment, and `scSE` Gating

`ModalityIsolatedPatchEmbed` replaces `patch_embed1.proj` of the encoder backbone so pretrained RGB filters remain undisturbed while calibrated physical cues enter through a parallel pathway:

1. **Photometric Branch (`rgb_proj`):** Retains the pretrained `Conv2d(3, 64, kernel_size=7, stride=4, padding=3)` weights on RGB channels `0:3`, producing `rgb_aligned` $\in \mathbb{R}^{B \times 64 \times H/4 \times W/4}$.
2. **Physical Branch (`depth_therm_proj` $\to$ `dt_alignment`):** Maps the calibrated 4-channel tensor $[d_{\text{coarse}}, d_{\text{fine}}, t_{\text{coarse}}, t_{\text{fine}}]$ through a Kaiming-initialized `Conv2d(4, 64, kernel_size=7, stride=4, padding=3)` (He et al., 2015), followed by a bias-free $1 \times 1$ `Conv2d(64, 64)` initialized with a Dirac delta identity kernel (`nn.init.dirac_`; Zagoruyko & Komodakis, 2017) to align physical tokens (`dt_aligned`) onto the RGB feature basis.
3. **Additive Fusion and `scSE` Gating:** Combines streams element-wise ($F_{\text{fused}} = F_{\text{rgb}} + F_{\text{dt}}$) and applies Concurrent Spatial and Channel Squeeze & Excitation (`ConcurrentSpatialChannelSE`, reduction ratio 16; Roy et al., 2018):
   $$F_{\text{out}} = \left(F_{\text{fused}} \odot \sigma(\text{MLP}(\text{GAP}(F_{\text{fused}})))\right) + \left(F_{\text{fused}} \odot \sigma(\text{Conv}_{1\times 1}(F_{\text{fused}}))\right)$$
   The channel gate dynamically reweights photometric versus physical feature channels globally, while the spatial gate attenuates localized sensor failures per pixel. A `forward_split` interface exposes $(F_{\text{rgb}}, F_{\text{dt}})$ prior to summation for direct latent-space modality alignment audits.

### 3.4 Hierarchical Mix Vision Transformer and All-MLP Decoder

The fused stride-4 token map enters a 4-stage SegFormer Mix Vision Transformer (`mit_b1`–`mit_b5`; Xie et al., 2021) implemented via `segmentation_models_pytorch`, outputting four feature scales for $480 \times 640$ inputs:

| Stage | Spatial Resolution | Stride | Channel Width (`mit_b1`–`mit_b5`) | `MiT-B4` Depth ($L$) | `MiT-B5` Depth ($L$) | Role |
| :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Stage 1 (`c1`)** | `120 × 160` | 4 | `64` | 3 | 3 | High-resolution edges and calibrated stem boundaries |
| **Stage 2 (`c2`)** | `60 × 80` | 8 | `128` | 8 | 6 | Fine local part geometry and thermal–depth junctions |
| **Stage 3 (`c3`)** | `30 × 40` | 16 | `320` | 27 | 40 | Mid-level object structure and cross-modal context |
| **Stage 4 (`c4`)** | `15 × 20` | 32 | `512` | 3 | 3 | Global semantic bottleneck and Phase 1 JEPA target grid |

Both `mit_b4` (64.1M total SegFormer parameters, 41 blocks) and `mit_b5` (84.7M parameters, 52 blocks) execute identical Mix-FFN expansion ratios (`mlp_ratios = [4, 4, 4, 4]`) in the official `NVlabs/SegFormer` and `segmentation_models_pytorch` implementations, differing structurally in how transformer depth is allocated between Stage 2 ($L_2 = 8$ vs. $6$) and Stage 3 ($L_3 = 27$ vs. $40$).

For dense prediction, `SegFormerAllMLPDecoder` projects all four stages via independent $1 \times 1$ convolutions to width `256`, bilinearly upsamples `c2`–`c4` (`align_corners=False`) to stride-4 resolution, concatenates them into `[B, 1024, H/4, W/4]`, and fuses them via `Conv2d(1024, 256, k=1, bias=False) -> GroupNorm(1, 256) -> ReLU(inplace=False) -> Dropout2d(0.1)` followed by a $1 \times 1$ classification head and bilinear upsampling to $H \times W$. Replacing `BatchNorm2d` with `GroupNorm(1, 256)` (Wu & He, 2018) eliminates small-batch statistics drift under `batch_size = 6` and gradient accumulation, while the out-of-place `ReLU` provides an unmutated activation tensor for decoder-level Grad-CAM (Selvaraju et al., 2017).

### 3.5 Phase 1: Self-Supervised MM-JEPA Pre-Training

Phase 1 (`pretrain_jepa.py`) adapts the RGB backbone and newly initialized physical stem jointly to aligned RGB-D-T scenes without semantic labels. Following I-JEPA (Assran et al., 2023), `MultimodalJEPA` predicts masked scene embeddings strictly in Stage-4 latent space (`15 × 20 × 512`):

* **Stride-32 Spatial Masking:** `JEPAPretrainDataset` masks 60% (`mask_ratio = 0.60`) of non-overlapping $32 \times 32$ pixel blocks so each masked patch corresponds 1-to-1 to a binary token in `latent_mask` $\in \{0, 1\}^{B \times 1 \times 15 \times 20}$. Masked RGB patches receive a learnable `encoder_mask_token` (`[1, 3, 1, 1]`), while masked Depth and Thermal patches are set to `0.0` so $M_D$ and $M_T$ exclude them cleanly from frame statistics.
* **Online and EMA Target Encoders:** The online `context_encoder` processes the masked and modality-dropped view (`x_visible`). A momentum-updated `target_encoder` stays in `.eval()` mode, processes the clean unmasked view (`x_full`), and updates every optimizer step via a cosine EMA schedule from $\tau_{\text{base}} = 0.996$ to $1.0$ (Grill et al., 2020):
  $$\tau(t) = 1 - (1 - \tau_{\text{base}}) \cdot \frac{\cos(\pi t / T) + 1}{2}$$
  Floating-point buffers follow the same EMA update while integer buffers synchronize directly.
* **Non-Leaking `SpatialJEPAPredictor`:** Masked spatial positions in `z_context` are overwritten with a learnable `mask_token` via `z_context * (1 - latent_mask) + mask_token * latent_mask` prior to adding asymmetric 2D sinusoidal positional encodings (`PositionalEncoding2D`, assigning disjoint channel halves to $X$ and $Y$ coordinates). A residual depthwise-separable convolutional bottleneck (`3x3 DW -> BN -> GELU -> 3x3 DW -> BN -> GELU -> 1x1 (512 -> 1024) -> BN -> GELU -> 1x1 (1024 -> 512)`) produces `z_pred`.

All Phase 1 loss terms execute in `float32` outside `bfloat16` autocast:

$$\mathcal{L}_{\text{Phase1}} = \mathcal{L}_{\text{Target}} + 0.5\,\mathcal{L}_{\text{Ctx}} + 0.1\,\left(\mathcal{L}_{\text{Var}} + 0.05\,\mathcal{L}_{\text{Cov}}\right) + \mathcal{L}_{\text{Phys}}$$

Both `z_pred` and detached `z_target` are $L_2$-normalized along the channel dimension and penalized with **channel-summed** squared Euclidean distance ($\|\hat{z}_{\text{pred}} - \hat{z}_{\text{target}}\|_2^2 = 2 - 2\cos\theta \in [0, 4]$; Grill et al., 2020), averaged separately over masked tokens ($\mathcal{L}_{\text{Target}}$) and unmasked tokens ($\mathcal{L}_{\text{Ctx}}$). Summing across channels instead of averaging prevents a $512\times$ gradient shrinkage relative to the regularization terms. To prevent representational collapse without allowing the predictor head to absorb anti-collapse gradients, spatial VICReg (Bardes et al., 2022) is computed directly on unnormalized online encoder tokens `z_context` flattened across batch and spatial positions ($N = B \times H_4 \times W_4 = 2400$ tokens at `batch_size = 8`):

$$\mathcal{L}_{\text{Var}} = \frac{1}{C} \sum_{c=1}^{C} \max\!\left(0,\; 1 - \sqrt{\text{Var}(z_c) + 10^{-4}}\right), \qquad \mathcal{L}_{\text{Cov}} = \frac{1}{C} \sum_{i \neq j} \text{Cov}(z_i, z_j)^2$$

A light physical prior $\mathcal{L}_{\text{Phys}} = 0.01\,[(\gamma_D - 1)^2 + \beta_D^2 + \gamma_T^2 + \beta_T^2]$ anchors the four calibration scalars around identity. Phase 1 trains with `AdamW` (`lr = 1e-4`, `min_lr = 1e-6`, `weight_decay = 0.04`; Loshchilov & Hutter, 2019), `batch_size = 8` (`drop_last = True`), gradient clipping at `max_norm = 1.0`, and 300 epochs (15-epoch linear warmup followed by cosine decay). The foundation encoder (`jepa_context_encoder_{backbone}.pt`) exports atomically strictly upon completion of Epoch 300.

### 3.6 Phase 2: Downstream Lifecycle and Candidate Adaptation Mechanisms

Phase 2 (`train_downstream.py`) executes a crash-resumable, five-stage finite state machine per `(backbone, trial, seed)` via `ExperimentManager`:

| Stage | Trainable Parameters | Optimization & Stopping Schedule | Purpose |
| :--- | :--- | :--- | :--- |
| **1. `baseline`** | Decoder + `patch_embed1.proj` (MiT trunk frozen) | Up to 200 epochs, `lr = 1e-4`, patience 30 | Warm-start the All-MLP decoder atop the Phase 1 encoder |
| **2. `hpo`** | Decoder + `patch_embed1.proj` (MiT trunk frozen) | Optuna TPE + Hyperband (30 trials $\times$ 30 epochs, SQLite-backed) | Optimize `lr`, `weight_decay`, $\gamma$, $\lambda_{\text{dice}}$, and $\lambda_{\text{bnd}}$ on `val.csv` |
| **3. `hero`** | Decoder + `patch_embed1.proj` (MiT trunk frozen) | Up to 300 epochs, HPO-optimal params, patience 40 | Converge frozen-backbone decoder under tuned loss and LR |
| **4. `microtune`** | Full network (or LoRA + Decoder + Stem when enabled) | Up to 300 epochs, `lr = 1e-5`, multiplicative cosine decay, patience 35 | Joint end-to-end refinement + one-shot blind test TTA |
| **5. `export`** | Frozen `best_model.pt` | ONNX Opset 16 trace (`[B, 5, H, W]`, dynamic batch axis) | Generate deployment graph for edge compilers |

Foundation transfer (`load_phase1_encoder_weights`) injects Phase 1 weights directly via `nn.Module.load_state_dict`, remapping `.q.*`/`.kv.*` keys into `.original_layer.*` whenever LoRA wrappers are instantiated. To handle severe pixel-level class imbalance without batch-to-batch instability, `compute_dataset_statistics` scans the unaugmented `train.csv` split once and caches Median Frequency Balancing weights ($\alpha_c = \text{median}(f)/f_c$; Eigen & Fergus, 2015) and median-normalized Global Volume Anchored Generalized Dice weights ($w_c \propto 1/f_c^2$, clamped to $[10^{-6}, 10^{6}]$; Sudre et al., 2017), keyed by resolution, class count, and the SHA-256 hash of `train.csv`. The supervised segmentation loss (`AlphaBalancedFocalGDLLoss`) clamps logits to $[-20, 20]$, masks out `ignore_index = 255`, and sums three terms:

$$\mathcal{L}_{\text{Seg}} = \mathcal{L}_{\text{Focal}}(\alpha, \gamma) + \lambda_{\text{dice}}\,\mathcal{L}_{\text{GDL}}(w) + \lambda_{\text{bnd}}\,\mathcal{L}_{\text{Sobel}}$$

where $\mathcal{L}_{\text{Focal}}$ is alpha-balanced Focal Loss (Lin et al., 2017), $\mathcal{L}_{\text{GDL}}$ is Global Volume Anchored Generalized Dice Loss, and $\mathcal{L}_{\text{Sobel}}$ applies grouped $3 \times 3$ Sobel filters to class probabilities and one-hot targets strictly inside a 1-pixel eroded valid interior mask (`1 - max_pool2d(invalid, 3, 1, 1) > 0.5`) so rotation borders never introduce artificial boundary gradients. Training runs with `batch_size = 6` and 4-step gradient accumulation (effective batch size 24), gradient clipping at `max_norm = 1.0`, and finite-gradient checks prior to every optimizer step. Config-driven HPO bounds (`boundary_weight_min`, `boundary_weight_max`, `dice_weight_min`, `dice_weight_max`) are recorded in `*_Hpo/results.json` for reproducibility.

**Evaluated Phase 2 Adaptation Mechanisms.** Alongside standard full-backbone fine-tuning, the training engine implements three widely used transfer-learning mechanisms whose empirical impact we test systematically in Section 5:

1. **Hierarchical Feature-Level Knowledge Distillation (KD):** Aligns all four matched MiT stages (`[64, 128, 320, 512]`) of smaller student backbones (`mit_b1`–`mit_b4`) to a frozen converged `mit_b5` teacher reconstructed strictly from its checkpoint topology, using scale-invariant channel-summed cosine MSE ($\lambda_{\text{kd}} = 0.25$; Romero et al., 2015).
2. **Layer-Wise Learning Rate Decay (LLRD):** Retains `base_lr` (`1e-5`) on `decode_head`, `patch_embed1.proj`, and `lora_` parameters during `microtune` while decaying encoder stages exponentially (`block4` $\times d^1$, `block3` $\times d^2$, `block2` $\times d^3$, `block1` $\times d^4$; Clark et al., 2020) with $d = 0.85$ (or $d = 0.75$ under `adaptive_llrd_decay` for `mit_b3`–`mit_b5`). A multiplicative cosine `LambdaLR` schedule (`min_lr_ratio = 0.01`; Loshchilov & Hutter, 2017) keeps inter-layer ratios invariant across all epochs.
3. **Precision-Safe Low-Rank Adaptation (LoRA):** Wraps attention `.q` and `.kv` projections with right-multiplied low-rank matrices $W_0 x + (x A B)(\alpha / r)$ (Hu et al., 2022), casting adapter outputs to `base_out.dtype` to preserve `bfloat16` execution and registering `lora_alpha` as a persistent buffer. Under `dynamic_lora_rank`, adapter rank halves (`r: 8 -> 4`, `alpha: 16 -> 8`) on `mit_b3`–`mit_b5`.

As shown in Sections 5 and 6, while these three mechanisms are common defaults in RGB transfer learning, disabling KD and LLRD and unfreezing the full backbone (`NoKD + NoLLRD`) yields the highest blind test generalization on MM5. During training, a gated zero-retention `SegmentationGradCAM` hook on `decode_head.linear_fuse[2]` logs validation overlays every 5 epochs with zero VRAM retention; final test accuracy is measured strictly once on `test.csv` by averaging base and horizontally flipped logits (Test-Time Augmentation).

---

## 4. Experimental Setup

### 4.1 Dataset, Stratified Splits, and Determinism

All experiments use the MM5 multimodal segmentation dataset (Brenner et al., 2025, 2026), which provides co-registered 8-bit RGB, 16-bit metric depth (`D16`), 16-bit LWIR thermal (`T16`), and 28-class pixel-level annotations (`0..27`, `255` ignore) of tabletop fruit, container, and mirror scenes. Canonical manifests (`train_dataset.csv`, `eval_dataset.csv`) are converted into frozen three-way splits (`train.csv`, `val.csv`, `test.csv`) via `freeze_splits.py` using rarest-class mask stratification (Kohavi, 1995; Sechidis et al., 2011) and verified free of cross-split file overlap (`"leakage_detected": false` in `split_audit.json`).

To isolate architectural signal from initialization and data-order variance, every primary backbone, ablation, external pre-training control, and causal diagnostic runs across five fixed random seeds (`42, 1024, 2048, 4096, 8192`; Bouthillier et al., 2021). Subprocess execution locks `PYTHONHASHSEED`, `CUBLAS_WORKSPACE_CONFIG=":4096:8"`, single-threaded BLAS/OpenMP (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`), and deterministic cuDNN kernels. Hyperparameter search, early stopping, and automated backbone selection rely strictly on `val.csv` base-view accuracy (`val_mIoU_checkpoint`). Final generalization is evaluated once per converged `microtune` run on the held-out blind split (`test.csv`) using horizontal-flip Test-Time Augmentation (TTA).

### 4.2 Statistical Audit and Multiple-Testing Protocol

All means and dispersions report unbiased sample standard deviations ($\text{ddof} = 1$) across $N = 5$ paired seeds ($df = 4$). Component comparisons use two-sided paired $t$-tests against an unconfounded reference: internal ablations compare against `Control_Optimal` (`mit_b4`, `+KD`, `+LLRD`), `Ablation_NoDynamicLoRA` ($r = 8$) compares against `Ablation_WithLoRA` ($r = 4$) to isolate dynamic rank scaling, and the two pre-specified external pre-training controls (`Control_NoJEPA_RandomInit`, `Control_NoJEPA_ImageNet`) compare against `Ablation_NoKD_NoLLRD` so all three pre-training tiers share identical `NoKD + NoLLRD` downstream optimization. `LoRA_Rank_4` is skipped and excluded from hypothesis counting because `dynamic_lora_rank` already halves `Ablation_WithLoRA` from $r = 8$ to $r = 4$ on `mit_b4`.

Because Benjamini–Hochberg False Discovery Rate (BH-FDR; Benjamini & Hochberg, 1995) evaluates the $k$-th smallest $p$-value against $(k/m)\alpha$, pooling the two external pre-training controls ($p_{\text{raw}} = 0.000754$ and $0.003308$) with the 20 exploratory internal ablations ($m = 22$) shifts the rank-adjusted thresholds for internal variants at Ranks 3–5. To prevent family-composition inflation from obscuring statistical strength (Wasserstein & Lazar, 2016), Table 1 audits both pooled ($m = 22$) and decoupled family ($m = 2$ external, $m = 20$ internal) BH-FDR corrections alongside paired effect sizes (Cohen's $d_z$; Lakens, 2013) and exact 95% confidence intervals. At $N = 5$ ($df = 4$), clearing a standalone $m = 20$ Rank-1 threshold ($p_{\text{raw}} \le 0.0025$) mathematically requires $|t(4)| \ge 6.758$ ($|d_z| \ge 3.02$), which underpowers even unanimous 5-of-5 seed architectural drops (`NaiveFusion` $|d_z| = 2.73$, `NoKD_NoLLRD` $|d_z| = 2.33$). Reporting both BH families together with $d_z$ and 95% CIs provides complete decision transparency.

![Table 1: Benjamini–Hochberg FDR family composition sensitivity audit.](assets/table1_bh_fdr_audit.png)

---

## 5. Experiments and Results

### 5.1 Multi-Backbone Scaling (`mit_b1`–`mit_b5`)

Figure 2 and Table 2 summarize five-seed progression across all five Mix Vision Transformer scales under the default `Control_Optimal` schedule (`+KD`, `+LLRD`), contrasted against the uncapped `mit_b4` peak (`Ablation_NoKD_NoLLRD`). Under Part 1 defaults, blind test TTA mIoU remains nearly flat across an order-of-magnitude increase in encoder capacity, spanning a `0.0073` band from `0.7769 ± 0.0166` (`mit_b1`) to `0.7842 ± 0.0217` (`mit_b5`). Based strictly on validation mIoU (`0.8214`), `mit_b4` is selected as the optimal backbone for the ablation matrix.

![Figure 2: Multi-phase validation progression and Part 1 blind test scaling across mit_b1 through mit_b5.](assets/fig1_backbone_scaling.png)

![Table 2: Primary backbone scaling analysis across five paired seeds.](assets/table2_primary_backbones.png)

Training-loss telemetry explains this flat scaling directly. Because `mit_b5` serves as the distillation teacher, KD is disabled automatically on `mit_b5` (preventing self-distillation), allowing its Microtune training loss to converge to `0.1057`. All four student backbones (`mit_b1`–`mit_b4`) distill against that `0.7842` teacher and stall at elevated training losses (`0.3218`–`0.3853`). Removing KD on `mit_b4` immediately drops training loss to `0.0648` and lifts blind test mIoU to `0.8155` (`0.8270` with LLRD also removed), confirming that feature-level distillation capped Part 1 students near the teacher's accuracy ceiling (Hinton et al., 2015; Cho & Hariharan, 2019). Section 6.1 examines why `mit_b4` continues to outperform `mit_b5` even after both KD and LLRD are matched.

### 5.2 Three-Tier Pre-Training Ladder: Random Init, ImageNet-1K, and MM-JEPA

To separate the contribution of Phase 1 MM-JEPA pre-training from supervised RGB transfer, we evaluate random initialization (`Control_NoJEPA_RandomInit`), ImageNet-1K initialization (`Control_NoJEPA_ImageNet`), and Phase 1 MM-JEPA (`Ablation_NoKD_NoLLRD`) on `mit_b4` under identical unconfounded downstream settings (`NoKD`, `NoLLRD`, full fine-tuning, modality-isolated physical stem). Results appear in Figure 3, Table 3A, and Table 3C (seed-by-seed scores in Supplementary Table 3B).

![Figure 3: Three-tier pre-training ladder and ImageNet validation–test generalization gap.](assets/fig2_pretraining_ladder.png)

![Table 3A: Multi-phase progression across initialization regimes on mit_b4.](assets/table3a_pretraining_progression.png)

![Table 3C: Paired statistical contrasts across the three-tier pre-training ladder.](assets/table3c_pretraining_contrasts.png)

Relative to random initialization (`0.7056 ± 0.0263`), MM-JEPA delivers a total gain of `+0.1215` blind test TTA mIoU (`p_raw = 0.000754`, `p_BH(m=2) = 0.0015`, `d_z = +4.14`, `5/5` seeds). This total gain decomposes into two additive stages: supervised ImageNet-1K transfer provides `+0.0881` mIoU (`72.6%` of the total gain; `p_raw = 0.007915`, `5/5` seeds), and Phase 1 MM-JEPA adds a further `+0.0333` mIoU (`27.4%` of the gain; `p_raw = 0.003308`, `p_BH(m=2) = 0.0033`, `d_z = +2.80`, `5/5` seeds) while reducing cross-seed standard deviation by `31.6%` (`0.0174` to `0.0119`).

Comparing validation and blind test scores exposes a sharp generalization contrast. On `val.csv`, `Control_NoJEPA_ImageNet` reaches the highest validation mIoU of any configuration (`0.8703`, `+0.0075` above MM-JEPA's `0.8628`), yet drops by `-0.0767` on `test.csv` (`0.7937`) with higher validation loss (`0.1180` vs. `0.0942`). MM-JEPA cuts this validation–test gap by `53.3%` (to `-0.0358`). Three mechanisms account for this divergence: (i) ImageNet-1K filters remain biased toward RGB texture correlations (Geirhos et al., 2019; He et al., 2019) that fit `train.csv` and `val.csv` tightly but fail when blind test objects differ primarily in thermal or depth signatures, whereas Phase 1 masked latent prediction forces cross-modal invariance across RGB, depth, and thermal context (Assran et al., 2023; Bardes et al., 2022); (ii) higher trajectory dispersion in ImageNet runs (`Hero SD = 0.0249`) increases optimistic peak checkpoint selection across 300 epochs; and (iii) MM-JEPA co-adapts the physical stem and transformer blocks jointly during Phase 1 rather than training the stem against a frozen RGB encoder during Phases 1–3. Finally, comparing `Control_NoJEPA_ImageNet` (`0.7937`) against the confounded default `Control_Optimal` (`0.7789`) would falsely suggest a `+0.0147` advantage for ImageNet (`p_raw = 0.3380`), demonstrating that downstream optimization bottlenecks can completely mask self-supervised representation gains unless controls are factorially matched.

### 5.3 Complete 22-Variant Ablation Matrix (`mit_b4`)

Figure 4 and Table 4 present the complete ranking and paired statistical analysis across all 23 active `mit_b4` configurations (plus skipped `LoRA_Rank_4`). Three architectural and self-supervised components emerge as strictly necessary:

![Figure 4: Ranked blind test TTA mIoU and paired 95% confidence interval forest plot across 23 active mit_b4 variants.](assets/fig3_ablation_forest_and_bars.png)

![Table 4: Complete 22-variant ablation and external control matrix on mit_b4.](assets/table4_ablation_matrix.png)

First, replacing `ModalityIsolatedPatchEmbed` with a single 5-channel early convolution (`Ablation_NaiveFusion`) produces the steepest performance drop in the entire study (`0.6662 ± 0.0292`, $\Delta = -0.1127$, `p_raw = 0.003661`, `p_BH(22) = 0.0268`, `d_z = -2.73`, `5/5` seeds). Even randomly initialized `mit_b4` equipped with the isolated physical stem (`0.7056`) outperforms JEPA-pretrained `Ablation_NaiveFusion` by `+0.0393` mIoU, establishing modality-isolated tokenization as the primary structural prerequisite for raw RGB-D-T segmentation.

Second, disabling the VICReg off-diagonal covariance penalty during Phase 1 (`Ablation_NoCovariance`) degrades blind test mIoU by `-0.0295` (`0.7494 ± 0.0187`, `p_raw = 0.011292`, `p_BH(22) = 0.0497`, `d_z = -1.99`, `5/5` seeds) and widens the validation–test gap to `-0.0553`. Reverting spatial VICReg variance to batch-only statistics (`Ablation_BatchVariance`) incurs a smaller but consistent `-0.0159` loss (`p_raw = 0.046034`, `5/5` seeds), validating the decision to compute VICReg over $2400$ spatial tokens per mini-batch rather than across `batch_size = 8` pooled vectors.

Third, several auxiliary regularizers—Dirac initialization (`+0.0003`), Sobel boundary loss (`+0.0085`), modality dropout (`+0.0076`), context consistency (`-0.0072`), and multi-block masking (`-0.0151`)—produce confidence intervals spanning zero when ablated atop `Control_Optimal`. Removing `scSE` gating (`Ablation_NoSCSE`) leaves the mean unchanged (`+0.0078`, `p_raw = 0.5760`) but doubles cross-seed standard deviation from `0.0150` to `0.0305`, confirming its role as a variance stabilizer (Roy et al., 2018). Comparing our uncapped `v3` architecture (`Ablation_NoKD_NoLLRD`, `0.8270`) against the simplified `Ablation_Vanilla_V1` baseline (`0.8023 ± 0.0191`, which also omits KD and LLRD) shows a `+0.0247` mIoU gain (`p_raw = 0.0578`, `5/5` seeds) alongside a `46.3%` reduction in validation loss (`0.1753` to `0.0942`).

### 5.4 $2 \times 2$ Factorial Decomposition ($\text{KD} \times \text{LLRD}$) and LoRA Rank Sweep

Crossing Feature-Level KD ($\{\text{on}, \text{off}\}$) with adaptive LLRD ($\{0.75, 1.0\}$) on `mit_b4` isolates whether their negative effects interact or compound independently (Figure 5A and Table 5). Removing KD with LLRD active raises mIoU by `+0.0366` (`p_raw = 0.014886`, `5/5` seeds); removing KD without LLRD yields a similar `+0.0311` gain (`p_raw = 0.086350`, `4/5` seeds). Once KD is removed, disabling LLRD adds a tightly reproducible `+0.0115 ± 0.0037` across all five seeds (`t(4) = +6.9835`, `p_raw = 0.002212`, `d_z = +3.1231`) and lowers validation loss from `0.1100` to `0.0942`. The $\text{KD} \times \text{LLRD}$ interaction contrast is near zero (`-0.0055 ± 0.0183`, `p_raw = 0.5381`), confirming two independent, additive penalties: KD anchors student features to a suboptimal teacher ceiling, while `llrd_decay = 0.75` scales Stage-1 learning rates by $0.75^4 = 0.3164$ atop an already conservative `1e-5` Microtune base rate, starving early spatial filters of adaptation (Clark et al., 2020; Bao et al., 2022).

![Figure 5: 2x2 factorial decomposition of KD x LLRD and LoRA rank sweep against full-backbone fine-tuning.](assets/fig4_kd_llrd_factorial_and_lora.png)

![Table 5: 2x2 factorial decomposition of Phase 4 optimization constraints on mit_b4.](assets/table5_kd_llrd_factorial.png)

Figure 5B evaluates low-rank adaptation (`LoRALinear`) across ranks $r \in \{4, 8, 16, 32\}$ against full fine-tuning. Every LoRA configuration underperforms full-backbone unfreezing (`0.7374`–`0.7548` vs. `0.7789` under `Control_Optimal` and `0.8270` under `NoKD + NoLLRD`) and stalls at high Microtune training losses (`0.5281`–`0.5820`). Raising rank from $r = 4$ (`0.7374`) to $r = 16$ (`0.7548`) gives a modest gain (`+0.0174`, `p_raw = 0.0874`), while $r = 32$ (`0.7502`) drops slightly below $r = 16$ (`-0.0046`, `p_raw = 0.0099`, `0/5` wins). Dynamic rank halving (`Ablation_WithLoRA` vs. `Ablation_NoDynamicLoRA`) has no measurable effect (`+0.0003`, `p_raw = 0.9636`). Consistent with Biderman et al. (2024), restricting updates to low-rank attention projections lacks the representational capacity required for dense multimodal domain adaptation.

---

## 6. Causal Diagnostics and Qualitative Analysis

### 6.1 Interventional Resolution of `mit_b4` vs. `mit_b5` Scaling

Because `mit_b5` bypassed KD in Part 1 while keeping `llrd_decay = 0.75`, `mit_b4 (Ablation_NoKD)` provides its exact matched control (`0.8155 ± 0.0118` vs. `0.7842 ± 0.0217`, $\Delta = +0.0313$, `4/5` seeds). Contrary to a capacity-overfitting hypothesis, `mit_b5` finished Microtune with higher training loss (`0.1057` vs. `0.0648`), higher validation loss (`0.1604` vs. `0.1100`), and nearly identical Test–Val gap (`-0.0327` vs. `-0.0294`), pointing to an optimization or architectural bottleneck rather than memorization.

Stage-by-stage forensic auditing (`diagnose_mit_b4_vs_b5.py`) revealed that `mit_b4` and `mit_b5` were statistically indistinguishable during frozen-encoder Baseline (`+0.0085`, `p = 0.517`) and Hero (`+0.0138`, `p = 0.524`) phases, diverging strictly inside unfrozen Microtune. Two targeted causal interventions on `mit_b5` isolated the drivers (Figure 6, Table 6, Table 6C; per-seed traces in Supplementary Table 6B):

![Figure 6: Four-step causal intervention ladder on mit_b5 versus mit_b4 peak and HPO boundary_weight transfer regression.](assets/fig5_mit_b4_vs_b5_forensic_causal.png)

![Table 6: Forensic and causal intervention ladder comparing mit_b5 fixes against mit_b4.](assets/table6_mit_b4_vs_b5_causal.png)

![Table 6C: Executed SegFormer Mix-Transformer stage-wise depth specification for MiT-B4 and MiT-B5.](assets/table6c_mit_b4_vs_b5_arch_spec.png)

First, disabling LLRD on `mit_b5` (`llrd_decay = 1.0`, cloning converged Phases 1–3) improved blind test mIoU by `+0.0152` to `0.7994 ± 0.0130`, reduced inter-seed SD by `40.1%`, and resolved an Epoch-7 early-stopping stall on `Seed 8192` (`0.7487` $\to$ `0.7928`, peaking at Epoch `131`). However, `mit_b4 (Ablation_NoKD_NoLLRD)` still led `mit_b5_Ablation_NoLLRD` on all five seeds by `+0.0276 ± 0.0153` (`t(4) = +4.0339`, `p_raw = 0.0157`, `d_z = +1.80`).

Second, inspecting Optuna `best_params.json` logs uncovered a severe frozen-to-unfrozen HPO transfer mismatch (Feurer & Hutter, 2019; Falkner et al., 2018; Akiba et al., 2019; Bergstra et al., 2011): 30-epoch frozen-encoder HPO selected `2.52×` larger Sobel `boundary_weight` values for `mit_b5` (`0.6458 ± 0.2827`) than for `mit_b4` (`0.2561 ± 0.1083`, `p_raw = 0.0444`). Inside `mit_b5_Ablation_NoLLRD`, HPO `boundary_weight` correlated at $r = -0.991$ (`p = 0.0010`) with Microtune validation mIoU and $r = -0.810$ with blind test mIoU—when the 52-block backbone unfroze, heavy edge-gradient weights (`0.64`–`0.97`) disrupted convergence. Implementing config-driven HPO bounds (`boundary_weight` $\in [0.10, 0.35]$) and re-running `mit_b5` from cloned Baseline checkpoints (`mit_b5_Ablation_BoundedHPO_NoLLRD`, selected mean `0.1839 ± 0.0531`) lifted `mit_b5` validation mIoU by `+0.0195 ± 0.0120` (`p_raw = 0.0219`, `5/5` seeds) to `0.8462` and blind test TTA by `+0.0096` (`4/5` seeds) to `0.8090 ± 0.0179` (`0.8162 ± 0.0087` across the four non-stalling seeds, excluding an isolated Epoch-8 stall on `Seed 8192`).

Together, `NoLLRD` and bounded HPO improved `mit_b5` by `+0.0248 ± 0.0109` blind test mIoU (`t(4) = +5.0926`, `p_raw = 0.0070`, `d_z = +2.28`, `5/5` seeds). Even after receiving both fixes, `mit_b5` (`0.8090 ± 0.0179`) remains `+0.0180` behind unfixed `mit_b4` (`0.8270 ± 0.0119`, `4/5` seeds; `+0.0077` against matched $N = 4$ `mit_b4` mean `0.8239`), converges less consistently (`77.0 ± 52.8` vs. `155.2 ± 9.7` peak epochs), and carries `24.3%` more parameters (`84.7M` vs. `64.1M`). Cross-referencing the executed `NVlabs/SegFormer` and `segmentation_models_pytorch` (`mix_transformer.py`) definitions (Table 6C) shows that while both models use identical Mix-FFN ratios (`mlp_ratios = [4, 4, 4, 4]`, correcting the `E_1 = E_2 = 8` erratum in Xie et al., 2021 Supplemental Table 7), `MiT-B4` allocates `33%` more depth to high-resolution stride-8 Stage 2 ($L_2 = 8$ vs. $6$), whereas `MiT-B5` concentrates 13 extra blocks into stride-16 Stage 3 ($L_3 = 40$ vs. $27$). That deeper Stage-3 stack exhibits sharper curvature under small-batch fine-tuning without warmup (Touvron et al., 2021; Steiner et al., 2022), making `mit_b4` the Pareto-optimal backbone for MM5.

### 6.2 Latent Manifold Progression Audit (`seed42`, `test.csv`)

To inspect how pre-training and regularization reshape learned representations, we project Stage-1 stem modality embeddings (`RGB` vs. `Depth+Thermal`, Row 0) and Stage-4 semantic tokens (`c4`, Row 1) over all blind `test.csv` batches (`8,000` uniformly sampled spatial tokens) using t-SNE (van der Maaten & Hinton, 2008) and UMAP (McInnes et al., 2018). Because 2D embeddings preserve local neighborhood structure rather than global Euclidean inter-cluster distances (Wattenberg et al., 2016), Figure 7 is read strictly alongside the paired test metrics (remaining runs appear in Supplementary Figures S1–S4).

![Figure 7A: Peak MM-JEPA manifold progression (mit_b4_Ablation_NoKD_NoLLRD, Seed 42, Test TTA = 0.8253).](assets/manifold_progression_mit_b4_Ablation_NoKD_NoLLRD_seed42_20261223_112118_Microtune.png)

![Figure 7B: ImageNet control Phase 2 manifold (mit_b4_Control_NoJEPA_ImageNet, Seed 42, Test TTA = 0.7888).](assets/manifold_progression_mit_b4_Control_NoJEPA_ImageNet_seed42_20261225_065207_Microtune.png)

![Figure 7C: VICReg covariance collapse (mit_b4_Ablation_NoCovariance, Seed 42, Test TTA = 0.7561).](assets/manifold_progression_mit_b4_Ablation_NoCovariance_seed42_20261216_030030_Microtune.png)

Three geometric signatures corroborate the ablation matrix. First, across all isolated-stem runs (Figures 7A–C and S1–S2), the RGB (blue) and Depth+Thermal (coral) stem projections remain cleanly partitioned in both Phase 1 and Phase 2, confirming that `ModalityIsolatedPatchEmbed` preserves distinct physical subspaces prior to attention fusion rather than overwriting physical statistics with RGB filter norms (whereas `Ablation_NaiveFusion` in Figure S3 lacks a physical stream and shows blurred Stage-4 mixing). Second, disabling VICReg covariance (`Ablation_NoCovariance`, Figure 7C) visibly collapses Phase 1 Stage-4 UMAP and t-SNE distributions into roughly 10–15 disconnected, low-rank blobs separated by empty voids—contrasting sharply with the broad, isotropic token halo in `Ablation_NoKD_NoLLRD` (Figure 7A) and directly visualizing dimensional collapse (Bardes et al., 2022). Third, under identical `NoKD + NoLLRD` fine-tuning, `Control_NoJEPA_ImageNet` (Figure 7B) compresses Phase 2 UMAP embeddings into elongated filaments relative to MM-JEPA's broader high-rank spread. Because uniform spatial sampling lets dominant background pixels occupy over 85% of plotted Stage-4 points (salmon-pink), foreground minority classes appear as compact pockets; future visualization pipelines should pair full-scene projections with class-stratified foreground embeddings.

### 6.3 Post-Hoc Blind Test Qualitative and Grad-CAM Audit (`test.csv`, `seed42`)

Validation-split TensorBoard overlays cannot diagnose blind generalization because `Control_NoJEPA_ImageNet` overfits `val.csv`. We therefore run read-only post-hoc inference (`generate_qualitative_panels.py`) from the converged `seed42` `best_model.pt` checkpoints of five models (`MM-JEPA Peak`, `ImageNet Control`, `Control Optimal`, `Random Init`, `Naive Fusion`) on blind `test.csv`, pairing decoder-level Grad-CAM (`decode_head.linear_fuse[2]`; Selvaraju et al., 2017) with predicted masks and all three physical input modalities to prevent saliency confirmation bias (Adebayo et al., 2018). Figure 8 shows three diagnostic scenarios covering thermal disambiguation, specular depth voids, and a hard failure boundary (a fourth confirming mirror-void frame, `test.csv #2`, appears in Supplementary Figure S5).

**Thermal Disambiguation Under RGB Ambiguity (`test.csv #1`, Figures 8A–B).** Two red apples on the turntable look nearly identical in RGB and Depth, but separate sharply in LWIR Thermal (the right apple is cold/dark while the left apple blends thermally with the turntable). `MM-JEPA Peak` achieves `0.9849` mIoU with Grad-CAM confined strictly to the right target apple. `ImageNet Control` drops to `0.6781` mIoU (`-0.3068`), misclassifying most of the left apple as the right-apple class with visible Grad-CAM spillover across both objects. This directly illustrates why RGB texture bias degrades ImageNet transfer when physical thermal contrast must override visual similarity. `Random Init` (`0.9590`) separates the apples but leaks Grad-CAM energy onto the turntable rim and lower-left background.

![Figure 8A: Multimodal inputs and ground truth for blind test sample #1.](assets/qualitative_inputs_test_sample_1.png)

![Figure 8B: Five-model predicted masks and decoder Grad-CAM on blind test sample #1.](assets/qualitative_gradcam_test_sample_1.png)

**Specular Depth-Void Robustness (`test.csv #13`, Figures 8C–D).** A multi-fruit scene sits in front of a large mirror where active stereo/ToF depth returns fail completely, creating a rectangular invalid-depth void (black/purple in the Depth channel). Both `MM-JEPA Peak` (`0.9393`) and `ImageNet Control` (`0.9365`)—equipped with `ModalityIsolatedPatchEmbed`—segment the mirror cleanly and anchor Grad-CAM across the mirror surface. `Naive Fusion` (`0.5084`, `-0.4309` below `MM-JEPA Peak`) suffers complete 0% recall failure on the mirror (replicated identically on `test.csv #2` in Figure S5: `0.4693` vs. `0.8798`), confirming that injecting uncalibrated depth voids into a unified 5-channel early convolution corrupts photometric features. `Random Init` (`0.7365`) recovers the mirror with ragged edges and diffuse background Grad-CAM bleed. *(Caption note: panel titles for `#2` and `#13` display "Bowl" due to a 1-index offset in `classes.txt` when background occupies index 0; predicted masks and Grad-CAM heatmaps align strictly to the mirror class.)*

![Figure 8C: Multimodal inputs and ground truth for blind test sample #13.](assets/qualitative_inputs_test_sample_13.png)

![Figure 8D: Five-model predicted masks and decoder Grad-CAM on blind test sample #13.](assets/qualitative_gradcam_test_sample_13.png)

**Failure Mode on Touching Thermally-Uniform Objects (`test.csv #29`, Figures 8E–F).** Three touching fruits on the left share an identical cold LWIR signature and overlapping depth contours, leaving subtle RGB surface appearance to distinguish two sub-classes while a fourth warm fruit sits on the right. `MM-JEPA Peak` (`0.6004`) isolates the right fruit cleanly but merges the three cold fruits into one class, whereas `Control Optimal` (`0.8070`) and `ImageNet Control` (`0.7561`) partially preserve the subtle RGB-only intra-cluster distinction. `Random Init` (`0.5621`) again exhibits turntable and wall Grad-CAM leakage, and `Naive Fusion` (`0.3472`) misclassifies even the isolated right fruit. This failure case exposes a concrete trade-off: when thermal and depth cues are locally uniform across contacting objects, cross-modal smoothing in `MM-JEPA Peak` can occasionally under-weight fine RGB-only surface differences.

![Figure 8E: Multimodal inputs and ground truth for blind test sample #29.](assets/qualitative_inputs_test_sample_29.png)

![Figure 8F: Five-model predicted masks and decoder Grad-CAM on blind test sample #29.](assets/qualitative_gradcam_test_sample_29.png)

---

## 7. Component Synthesis, Limitations, and Engineering Recommendations

Table 7 synthesizes all 22 `mit_b4` ablations and `mit_b5` causal interventions into four engineering tiers, defining the validated **`Control_Optimal_v4`** production recipe: `mit_b4` backbone + `ModalityIsolatedPatchEmbed` (in-graph `float32` dual-scale calibration + `scSE`) + Phase 1 MM-JEPA with encoder-level spatial VICReg covariance and variance + full-backbone Microtune with `enable_kd: False`, `llrd_decay: 1.0`, `adaptive_llrd_decay: False`, and config-driven HPO `boundary_weight` $\in [0.10, 0.35]$.

![Table 7: Component tier classification and production engineering decision summary.](assets/table7_component_tiers.png)

Four methodological limitations bound these conclusions and motivate immediate follow-up work. First, nineteen internal ablations were evaluated atop `Control_Optimal` (`+KD`, `+LLRD`), where distillation capped accuracy near `0.78`; Tier 3 components (`scSE`, Sobel boundary loss, modality dropout, context consistency, and multi-block masking) may exhibit larger effects when re-ablated atop the uncapped `0.8270` `NoKD + NoLLRD` baseline. Second, under decoupled internal BH-FDR correction ($m = 20$, $df = 4$), `Ablation_NaiveFusion` (`0.0645`), `Ablation_NoKD_NoLLRD` (`0.0645`), and `Ablation_NoCovariance` (`0.0744`) fall just above $\alpha = 0.05$ despite `5/5`-seed consistency and $|d_z| \in [1.99, 2.73]$; expanding to $N = 10$ seeds ($df = 9$) lowers the Rank-1 $m = 20$ threshold from $|t(4)| = 6.758$ to $|t(9)| = 4.140$ ($|d_z| = 1.31$). Third, lightweight backbones (`mit_b1`–`mit_b3`) have not yet been re-benchmarked under `NoKD + NoLLRD` and bounded HPO, leaving the uncapped edge-latency Pareto curve incomplete. Fourth, `test.csv` evaluates clean three-sensor frames only; evaluating explicit test-time sensor dropout (RGB-only, RGB+D, RGB+T) is required to quantify `enable_modality_dropout`'s operational resilience. Adding a 5–10 epoch linear learning-rate warmup at the start of `microtune` is also recommended to eliminate isolated early-epoch convergence stalls observed on `mit_b5` `Seed 8192`.

---

## 8. Reproducibility and Edge Deployment

This section documents the software environment, canonical data contract, deterministic reproduction workflow, and mixed-precision edge compiler boundary required to replicate all experiments and export deployment artifacts.

### 8.1 Repository Structure

```text
.
├── config.yaml                          # Master Phase 1, Phase 2, HPO, KD, and ONNX configuration
├── config_utils.py                      # YAML loader and CLI runtime override parser
├── dataset_jepa.py                      # 5-channel RGB-D-T loaders, stats cache, and TTA wrapper
├── freeze_splits.py                     # Canonical split adapter with rarest-mask stratification & audit
├── models.py                            # ModalityIsolatedPatchEmbed, MultimodalJEPA, TMLPN_Downstream_v3
├── pretrain_jepa.py                     # Phase 1 self-supervised MM-JEPA + encoder spatial VICReg trainer
├── train_downstream.py                  # Phase 2 5-stage downstream engine with config-driven HPO bounds
├── ml_pipeline.py                       # Multi-seed (N=5) orchestrator, Phase 1 reuse, UTF-8 I/O & alerts
├── analyse_results.py                   # Paired-t, pooled/decoupled BH-FDR, Test-Val gap & UMAP/t-SNE
├── validate_pipeline.py                 # 9-check pre-flight architectural, T16 bf16, and ONNX validator
├── diagnose_mit_b4_vs_b5.py             # Read-only forensic audit for mit_b4 vs. mit_b5 & Seed 8192
├── run_diag_mit_b5_nollrd.ps1           # Causal Phase 4 isolation runner (mit_b5 with llrd_decay=1.0)
├── run_diag_mit_b5_bounded_hpo.ps1      # Causal HPO runner (mit_b5 with boundary_weight in [0.10, 0.35])
├── generate_qualitative_panels.py       # Post-hoc blind test.csv Grad-CAM & multimodal panel extractor
├── assets/                              # Architecture diagram, rendered tables/plots, manifolds & Grad-CAM
├── dataset/
│   └── MM5/                             # Raw canonical benchmark data (RGB, D16 Depth, T16 Thermal, Masks)
├── data/
│   └── splits/MM5/                      # Frozen train/val/test CSVs, classes.txt, stats & weight caches
├── weights/
│   └── TMLPN_Downstream_v3/             # Phase 1 checkpoints and converged context encoder exports
├── results/
│   └── TMLPN_Downstream_v3/             # Phase 2 run artifacts, TensorBoard logs, ONNX graphs & JSONs
└── .pipeline_configs/                   # Immutable per-trial YAML snapshots generated by ml_pipeline.py
```

### 8.2 Environment Setup and Canonical Dataset Layout

The codebase is built on PyTorch (Paszke et al., 2019) and managed with `uv`. Install project dependencies and optional ONNX graph/runtime verification tools:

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

Place raw 8-bit RGB, native single-channel 16-bit Depth (`D16`), native single-channel 16-bit LWIR Thermal (`T16`), and single-channel integer segmentation masks (`0..C-1`, `255` = ignore) under `dataset/<DATASET_NAME>/`:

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

### 8.3 Recommended Production Configuration (`Control_Optimal_v4`)

Based on the multi-seed ablation and causal verification results in Sections 5 and 6, configure `phase2_downstream` in `config.yaml` as follows for new datasets or production training runs:

```yaml
phase2_downstream:
  backbone: mit_b4
  use_lora: false
  llrd_decay: 1.0
  hpo:
    n_trials: 30
    epochs_per_trial: 30
    boundary_weight_min: 0.10
    boundary_weight_max: 0.35
    dice_weight_min: 0.50
    dice_weight_max: 2.00
  ablations:
    enable_modality_isolation: true
    enable_dirac: true
    enable_scse: true
    enable_modality_dropout: true
    enable_boundary_loss: true
    enable_kd: false
    llrd_decay: 1.0
    adaptive_llrd_decay: false
    use_lora: false
    gdl_type: global_anchored
```

### 8.4 End-to-End Execution Workflow

#### Step 1: Freeze Stratified Train / Val / Test Splits

Convert canonical manifests into locked, leakage-checked 3-way manifests (`train.csv`, `val.csv`, `test.csv`, `classes.txt`, and `split_audit.json`) stratified by the rarest foreground class in each ground-truth mask (Kohavi, 1995; Sechidis et al., 2011):

```bash
uv run freeze_splits.py --dataset MM5 --stratify_by_mask --seed 42
```

For sequential captures containing scene or trajectory IDs, pass `--group_col <column_name>` or `--group_regex "<pattern>"` to enforce group-disjoint `StratifiedGroupKFold(n_splits=2)` partitioning between `val.csv` and `test.csv`. Confirm `"leakage_detected": false` in `data/splits/MM5/split_audit.json` before starting training.

#### Step 2: Run Pre-Flight Architecture and Numerical Parity Validation

Execute all nine automated sanity checks before committing GPU compute:

```bash
uv run validate_pipeline.py --device cuda --opset 16
```

The validation suite verifies: (1) dual-scale `float32` calibration, MM5 narrow-span `T16` survival under `bfloat16` autocast, `[-4, 4]` clamping, zero-variance gradient stability, and 100% Depth+Thermal dropout; (2) asymmetric 2D positional encoding, stride-32 mask pooling, predictor non-leakage, and non-multiple-of-32 rejection; (3) Phase 1 MM-JEPA forward/backward flow, encoder-level spatial VICReg gradients, strict resume reload, and EMA synchronization; (4) Phase 1 $\to$ Phase 2 weight transfer, LoRA key remapping (`.q`/`.kv` $\to$ `.original_layer.*`), `bfloat16` dtype preservation, and checkpoint topology reconstruction; (5) `TMLPN_Downstream_v3` forward/backward stability, all-ignore mask handling, LLRD parameter grouping, and multiplicative cosine ratio invariance; (6) cross-ablation Teacher KD checkpoint reconstruction and $O(1)$ cosine-MSE scaling; (7) gated zero-retention `SegmentationGradCAM` hooks; (8) ONNX Opset 16 export, `onnx.checker.check_model`, and PyTorch vs. ONNXRuntime parity (`max_abs_diff < 1e-4`) on dynamic batches (`B = 2`); and (9) orchestrator ablation-key validation, Phase 1 equivalence checks, and naive-fusion manifold guards.

#### Step 3: Launch the $N = 5$ Multi-Seed Benchmark Matrix

`ml_pipeline.py` enforces Control Plane vs. Data Plane isolation: it never mutates `config.yaml` in place, writing isolated per-trial YAML snapshots under `.pipeline_configs/`, injecting deterministic process variables (`PYTHONHASHSEED`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`) and UTF-8 I/O (`PYTHONUTF8=1`, `PYTHONIOENCODING=utf-8:replace`, addressing Windows console/mode encoding under PEP 528 / PEP 540), and persisting all checkpoints and JSON artifacts atomically via `.tmp` + `os.replace()`. Across seeds `[42, 1024, 2048, 4096, 8192]` (Bouthillier et al., 2021), it runs Part 1 primary backbones (`mit_b5` teacher first per seed), selects the optimal backbone strictly via `val_mIoU_checkpoint`, and executes Parts 2–4 (ablation matrix, component isolation, and external pre-training controls) while reusing compatible Phase 1 encoders and recording degenerate runs in `skipped_ablations.json`.

**Windows PowerShell:**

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

Re-running the exact same command resumes idempotently from completed Phase 1 exports, mid-epoch `checkpoint.pt` files, Optuna SQLite studies (`hpo_sweep.db`), and completed `results.json` phases. Fatal tracebacks are written to `pipeline_errors.log`. Monitor active runs via:

```bash
# TensorBoard (losses, validation mIoU, learning rate, gated validation Grad-CAM)
uv run tensorboard --logdir results/TMLPN_Downstream_v3/MM5

# Optuna HPO Dashboard (point to an active HPO SQLite DB)
optuna-dashboard sqlite:///results/TMLPN_Downstream_v3/MM5/<backbone_trial>/<timestamp>_Hpo/hpo_sweep.db
```

#### Step 4: Statistical Audit, Causal Diagnostics, and Post-Hoc Qualitative Panels

Compute multi-seed summaries (`ddof = 1`), paired two-sided $t$-tests with 95% confidence intervals, `mean_val_mIoU`, `test_val_gap`, pooled ($m = 22$) and decoupled family ($m = 20$ / $m = 2$) Benjamini–Hochberg FDR corrections (Benjamini & Hochberg, 1995), and full-test uniform UMAP/t-SNE latent manifold plots:

```bash
# Fast statistical summary and metric plots (regenerates analysis.json without re-rendering manifolds)
uv run analyse_results.py --model TMLPN_Downstream_v3 --dataset MM5 --ablation_backbone mit_b4 --skip_latents

# Full statistical evaluation including Stage-2 Microtune UMAP/t-SNE manifold projections
uv run analyse_results.py --model TMLPN_Downstream_v3 --dataset MM5 --ablation_backbone mit_b4
```

Reproduce the Section 6.1 `mit_b4` vs. `mit_b5` forensic and causal interventions and the Section 6.3 blind test Grad-CAM panels:

```powershell
# 1. Read-only stage-by-stage forensic audit (writes diagnostic_mit_b4_vs_b5.json)
uv run diagnose_mit_b4_vs_b5.py --model TMLPN_Downstream_v3 --dataset MM5

# 2. Causal GPU diagnostics on mit_b5 (writes diagnostic_mit_b5_nollrd.json & diagnostic_mit_b5_bounded_hpo.json)
.\run_diag_mit_b5_nollrd.ps1
.\run_diag_mit_b5_bounded_hpo.ps1

# 3. Post-hoc blind test.csv 5-model Grad-CAM & multimodal input panel extraction
uv run generate_qualitative_panels.py --model TMLPN_Downstream_v3 --dataset MM5 --output_dir assets
```

### 8.5 Edge Deployment and Mixed-Precision Compiler Contract

Each completed run exports a standalone ONNX Opset 16 deployment artifact to:

```text
results/TMLPN_Downstream_v3/<dataset>/<backbone_trial>/*_Export/deployment/TMLPN_Downstream_v3.onnx
```

* **Graph I/O Contract:** `input_5channel` expects `float32[batch_size, 5, H, W]` (Z-scored RGB in channels `0:3`, raw linear `[0, 1]` `D16` in channel `3`, raw linear `[0, 1]` `T16` in channel `4`). `output_mask` returns `float32[batch_size, NumClasses, H, W]` unnormalized class logits (apply `argmax(dim=1)` for class IDs).
* **Mandatory FP32-Pinned INT8 Boundary (TensorRT / RKNN):** When compiling the exported ONNX graph to INT8 for edge accelerators (such as Jetson Orin Nano via TensorRT or Orange Pi 5 via RKNN), pin `input_5channel` and the lightweight physical calibration subgraph inside `ModalityIsolatedPatchEmbed._calibrate_physical_streams` (`Greater`, `ReduceSum`, `Div`, `Sub`, `Mul`, `Sqrt`, `Clip`, `Where`, `Sigmoid`, `Concat`) to **FP32**. Quantize all downstream convolutions, `scSE` blocks, MiT transformer stages, and the All-MLP decoder (`> 99.5%` of total FLOPs) to **FP16 or INT8**. Quantizing `input_5channel` prior to DC pedestal subtraction collapses narrow-span `T16` thermal contrast before dual-scale expansion occurs.

---

## 9. Supplementary Material

<details>
<summary><strong>Supplementary Tables: Seed-by-Seed Breakdowns (Tables 3B and 6B)</strong></summary>

![Supplementary Table 3B: Seed-by-seed paired breakdown across the three-tier pre-training ladder on mit_b4.](assets/table3b_pretraining_seed_breakdown.png)

![Supplementary Table 6B: Seed-by-seed causal verification of mit_b5 NoLLRD and bounded-HPO interventions versus mit_b4 peak.](assets/table6b_mit_b5_seed_breakdown.png)

</details>

<details>
<summary><strong>Supplementary Figures S1–S4: Additional Seed-42 Latent Manifold Progressions</strong></summary>

![Supplementary Figure S1: Default Control_Optimal manifold progression (mit_b4_baseline, Seed 42, Test TTA = 0.7752).](assets/manifold_progression_mit_b4_baseline_seed42_20261204_125518_Microtune.png)

![Supplementary Figure S2: Random initialization lower-bound Phase 2 manifold (mit_b4_Control_NoJEPA_RandomInit, Seed 42, Test TTA = 0.7027).](assets/manifold_progression_mit_b4_Control_NoJEPA_RandomInit_seed42_20261223_233310_Microtune.png)

![Supplementary Figure S3: Naive 5-channel early fusion failure mode (mit_b4_Ablation_NaiveFusion, Seed 42, Test TTA = 0.6850).](assets/manifold_progression_mit_b4_Ablation_NaiveFusion_seed42_20261208_045023_Microtune.png)

![Supplementary Figure S4: mit_b5 baseline manifold progression (Seed 42, Test TTA = 0.7880), illustrating qualitatively similar Stage-4 global topology to mit_b4.](assets/manifold_progression_mit_b5_baseline_seed42_20261202_231041_Microtune.png)

</details>

<details>
<summary><strong>Supplementary Figure S5: Confirming Depth-Void Robustness on Blind Test Sample #2</strong></summary>

On `test.csv #2` (high multi-class scene complexity with a specular mirror depth void), `MM-JEPA Peak` achieves `0.8798` mIoU and `ImageNet Control` achieves `0.8276`, whereas `Naive Fusion` again suffers 0% recall on the mirror (`0.4693`) and `Random Init` (`0.5786`) exhibits ragged borders and diffuse background Grad-CAM bleed. *(Panel title displays "Bowl" due to the 1-index `classes.txt` offset; masks and Grad-CAM heatmaps align strictly to the mirror class.)*

![Supplementary Figure S5A: Multimodal inputs and ground truth for blind test sample #2.](assets/qualitative_inputs_test_sample_2.png)

![Supplementary Figure S5B: Five-model predicted masks and decoder Grad-CAM on blind test sample #2.](assets/qualitative_gradcam_test_sample_2.png)

</details>

---

## 10. Acknowledgments, Dataset Attribution, and References

### 10.1 MM5 Dataset Attribution

This work uses the **MM5 Multimodal Image Dataset** (RGB, 16-bit Depth `D16`, 16-bit LWIR Thermal `T16`, and pixel-level class annotations) for self-supervised pre-training, downstream benchmarking, and ablation evaluation. The example sensor frames and segmentation overlays in `assets/diagram_v3.png` and `assets/qualitative_*.png` are derived from MM5.

We gratefully acknowledge **Martin Brenner, Napoleon H. Reyes, Teo Susnjak, and Andre L. C. Barczak** for capturing, calibrating, annotating, and releasing MM5 and its accompanying utilities:

* **Dataset Repository (Figshare):** [https://doi.org/10.6084/m9.figshare.28722164](https://doi.org/10.6084/m9.figshare.28722164)
* **Official Code & Documentation (GitHub):** [https://github.com/martinbrennernz/MM5-Dataset](https://github.com/martinbrennernz/MM5-Dataset)
* **Journal Publication (*Information Fusion*):** [https://doi.org/10.1016/j.inffus.2025.103516](https://doi.org/10.1016/j.inffus.2025.103516)

In accordance with the MM5 authors' guidelines, anyone using this repository with MM5 should cite both the dataset and the journal article:

```bibtex
@misc{brenner2025mm5dataset,
  author    = {Brenner, Martin and Reyes, Napoleon and Susnjak, Teo and Barczak, Andre},
  title     = {{MM5: Multimodal Image Dataset}},
  year      = {2025},
  publisher = {figshare},
  doi       = {10.6084/m9.figshare.28722164},
  url       = {https://doi.org/10.6084/m9.figshare.28722164}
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

### 10.2 References

* Adebayo, J., Gilmer, J., Muelly, M., Goodfellow, I., Hardt, M., & Kim, B. (2018). Sanity Checks for Saliency Maps. *Advances in Neural Information Processing Systems (NeurIPS)*, 31. [NeurIPS Proceedings](https://proceedings.neurips.cc/paper/8160-sanity-checks-for-saliency-maps)
* Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A Next-generation Hyperparameter Optimization Framework. *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining (KDD)*, 2623–2631. [DOI](https://doi.org/10.1145/3292500.3330701) | [arXiv:1907.10902](https://arxiv.org/abs/1907.10902)
* Assran, M., Duval, Q., Misra, I., Bojanowski, P., Vincent, P., Rabbat, M., LeCun, Y., & Ballas, N. (2023). Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 15619–15629. [CVF Open Access](https://openaccess.thecvf.com/content/CVPR2023/papers/Assran_Self-Supervised_Learning_From_Images_With_a_Joint-Embedding_Predictive_Architecture_CVPR_2023_paper.pdf) | [arXiv:2301.08243](https://arxiv.org/abs/2301.08243)
* Bao, H., Dong, L., Piao, S., & Wei, F. (2022). BEiT: BERT Pre-Training of Image Transformers. *International Conference on Learning Representations (ICLR)*. [OpenReview](https://openreview.net/forum?id=p-BhZSz59o4) | [arXiv:2106.08254](https://arxiv.org/abs/2106.08254)
* Bardes, A., Ponce, J., & LeCun, Y. (2022). VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning. *International Conference on Learning Representations (ICLR)*. [OpenReview](https://openreview.net/forum?id=xm6YD62D1Ub)
* Benjamini, Y., & Hochberg, Y. (1995). Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing. *Journal of the Royal Statistical Society: Series B (Methodological)*, 57(1), 289–300. [DOI](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x)
* Bergstra, J., Bardenet, R., Bengio, Y., & Kégl, B. (2011). Algorithms for Hyper-Parameter Optimization. *Advances in Neural Information Processing Systems (NeurIPS)*, 24. [NeurIPS Proceedings](https://papers.nips.cc/paper/4443-algorithms-for-hyper-parameter-optimization)
* Biderman, D., Portes, J., Ortiz, J. J. G., Paul, M., Greengard, P., Jennings, C., King, D., Havens, S., Chiley, V., Frankle, J., Blakeney, C., & Cunningham, J. P. (2024). LoRA Learns Less and Forgets Less. *Transactions on Machine Learning Research (TMLR)*. [OpenReview](https://openreview.net/forum?id=aloEru2qCG)
* Bouthillier, X., Delaunay, P., Bronzi, M., Trofimov, A., Nichyporuk, B., Szeto, J., Sepahvand, N. M., Raff, E., Madan, K., Voleti, V., Kahou, S. E., Michalski, V., Arbel, T., Pal, C., Varoquaux, G., & Vincent, P. (2021). Accounting for Variance in Machine Learning Benchmarks. *Proceedings of Machine Learning and Systems (MLSys)*, 3, 747–769. [arXiv:2103.03098](https://arxiv.org/abs/2103.03098)
* Brenner, M., Reyes, N., Susnjak, T., & Barczak, A. (2025). *MM5: Multimodal Image Dataset*. figshare. Dataset. [DOI](https://doi.org/10.6084/m9.figshare.28722164)
* Brenner, M., Reyes, N. H., Susnjak, T., & Barczak, A. L. C. (2026). MM5: Multimodal image capture and dataset generation for RGB, depth, thermal, UV, and NIR. *Information Fusion*, 126, 103516. [DOI](https://doi.org/10.1016/j.inffus.2025.103516)
* Cho, J. H., & Hariharan, B. (2019). On the Efficacy of Knowledge Distillation. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 4794–4802. [CVF Open Access](https://openaccess.thecvf.com/content_ICCV_2019/papers/Cho_On_the_Efficacy_of_Knowledge_Distillation_ICCV_2019_paper.pdf)
* Clark, K., Luong, M.-T., Le, Q. V., & Manning, C. D. (2020). ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators. *International Conference on Learning Representations (ICLR)*. [OpenReview](https://openreview.net/forum?id=r1xMH1BtvB)
* Eigen, D., & Fergus, R. (2015). Predicting Depth, Surface Normals and Semantic Labels With a Common Multi-Scale Convolutional Architecture. *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, 2650–2658. [CVF Open Access](https://openaccess.thecvf.com/content_iccv_2015/html/Eigen_Predicting_Depth_Surface_ICCV_2015_paper.html)
* Falkner, S., Klein, A., & Hutter, F. (2018). BOHB: Robust and Efficient Hyperparameter Optimization at Scale. *Proceedings of the 35th International Conference on Machine Learning (ICML)*, 1437–1446. [PMLR](https://proceedings.mlr.press/v80/falkner18a/falkner18a.pdf) | [arXiv:1807.01774](https://arxiv.org/abs/1807.01774)
* Feurer, M., & Hutter, F. (2019). Hyperparameter Optimization. In *Automated Machine Learning: Methods, Systems, Challenges* (pp. 3–33). Springer. [DOI](https://doi.org/10.1007/978-3-030-05318-5_1)
* Geirhos, R., Rubisch, P., Michaelis, C., Bethge, M., Wichmann, F. A., & Brendel, W. (2019). ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness. *International Conference on Learning Representations (ICLR)*. [OpenReview](https://openreview.net/forum?id=Bygh9j09KX) | [arXiv:1811.12231](https://arxiv.org/abs/1811.12231)
* Gray, R. M., & Neuhoff, D. L. (1998). Quantization. *IEEE Transactions on Information Theory*, 44(6), 2325–2383. [DOI](https://doi.org/10.1109/18.720541)
* Grill, J.-B., Strub, F., Altché, F., Tallec, C., Richemond, P. H., Buchatskaya, E., Doersch, C., Avila Pires, B., Guo, Z. D., Gheshlaghi Azar, M., Piot, B., Kavukcuoglu, K., Munos, R., & Valko, M. (2020). Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning. *Advances in Neural Information Processing Systems (NeurIPS)*, 33, 21271–21284. [NeurIPS Proceedings](https://proceedings.neurips.cc/paper/2020/hash/f3ada80d5c4ee70142b17b8192b2958e-Abstract.html) | [arXiv:2006.07733](https://arxiv.org/abs/2006.07733)
* He, K., Zhang, X., Ren, S., & Sun, J. (2015). Delving Deep into Rectifiers: Surpassing Human-Level Performance on ImageNet Classification. *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, 1026–1034. [CVF Open Access](https://openaccess.thecvf.com/content_iccv_2015/html/He_Delving_Deep_into_ICCV_2015_paper.html)
* He, K., Girshick, R., & Dollár, P. (2019). Rethinking ImageNet Pre-training. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 4918–4927. [CVF Open Access](https://openaccess.thecvf.com/content_ICCV_2019/html/He_Rethinking_ImageNet_Pre-Training_ICCV_2019_paper.html)
* Hinton, G., Vinyals, O., & Dean, J. (2015). Distilling the Knowledge in a Neural Network. *arXiv preprint arXiv:1503.02531*. [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)
* Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). LoRA: Low-Rank Adaptation of Large Language Models. *International Conference on Learning Representations (ICLR)*. [OpenReview](https://openreview.net/forum?id=nZeVKeeFYf9) | [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
* Jacob, B., Kligys, S., Chen, B., Zhu, M., Tang, M., Howard, A., Adam, H., & Kalenichenko, D. (2018). Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2704–2713. [CVF Open Access](https://openaccess.thecvf.com/content_cvpr_2018/html/Jacob_Quantization_and_Training_CVPR_2018_paper.html)
* Kalamkar, D., Mudigere, D., Mellempudi, N., Das, D., Banerjee, K., Avancha, S., Vooturi, D. T., Jammalamadaka, N., Huang, J., Yuen, H., Yang, J., Park, J., Heinecke, A., Georganas, E., Srinivasan, S., Kundu, A., Smelyanskiy, M., Kaul, B., & Dubey, P. (2019). A Study of BFLOAT16 for Deep Learning Training. *arXiv preprint arXiv:1905.12322*. [arXiv:1905.12322](https://arxiv.org/abs/1905.12322)
* Kohavi, R. (1995). A Study of Cross-Validation and Bootstrap for Accuracy Estimation and Model Selection. *Proceedings of the 14th International Joint Conference on Artificial Intelligence (IJCAI)*, 1137–1144. [IJCAI Proceedings](https://ijcai.org/proceedings/1995/147)
* Lakens, D. (2013). Calculating and reporting effect sizes to facilitate cumulative science: a practical primer for *t*-tests and ANOVAs. *Frontiers in Psychology*, 4, 863. [DOI](https://doi.org/10.3389/fpsyg.2013.00863)
* Lin, T.-Y., Goyal, P., Girshick, R., He, K., & Dollár, P. (2017). Focal Loss for Dense Object Detection. *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, 2980–2988. [CVF Open Access](https://openaccess.thecvf.com/content_iccv_2017/html/Lin_Focal_Loss_for_ICCV_2017_paper.html)
* Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic Gradient Descent with Warm Restarts. *International Conference on Learning Representations (ICLR)*. [arXiv:1608.03983](https://arxiv.org/abs/1608.03983)
* Loshchilov, I., & Hutter, F. (2019). Decoupled Weight Decay Regularization. *International Conference on Learning Representations (ICLR)*. [OpenReview](https://openreview.net/forum?id=Bkg6RiCqY7)
* McInnes, L., Healy, J., & Melville, J. (2018). UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction. *arXiv preprint arXiv:1802.03426*. [arXiv:1802.03426](https://arxiv.org/abs/1802.03426)
* Nagel, M., Fournarakis, M., Amjad, R. A., Bondarenko, Y., van Baalen, M., & Blankevoort, T. (2021). A White Paper on Neural Network Quantization. *arXiv preprint arXiv:2106.08295*. [arXiv:2106.08295](https://arxiv.org/abs/2106.08295)
* Neverova, N., Wolf, C., Taylor, G. W., & Nebout, F. (2016). ModDrop: Adaptive Multi-Modal Gesture Recognition. *IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)*, 38(8), 1692–1706. [DOI](https://doi.org/10.1109/TPAMI.2015.2461544) | [arXiv:1501.00102](https://arxiv.org/abs/1501.00102)
* Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., Killeen, T., Lin, Z., Gimelshein, N., Antiga, L., Desmaison, A., Köpf, A., Yang, E., DeVito, Z., Raison, M., Tejani, A., Chilamkurthy, S., Steiner, B., Fang, L., Bai, J., & Chintala, S. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. *Advances in Neural Information Processing Systems (NeurIPS)*, 32, 8024–8035. [NeurIPS Proceedings](https://papers.nips.cc/paper/9015-pytorch-an-imperative-style-high-performance-deep-learning-library)
* Romero, A., Ballas, N., Kahou, S. E., Chassang, A., Gatta, C., & Bengio, Y. (2015). FitNets: Hints for Thin Deep Nets. *International Conference on Learning Representations (ICLR)*. [arXiv:1412.6550](https://arxiv.org/abs/1412.6550)
* Roy, A. G., Navab, N., & Wachinger, C. (2018). Concurrent Spatial and Channel 'Squeeze & Excitation' in Fully Convolutional Networks. *Medical Image Computing and Computer Assisted Intervention (MICCAI)*, 421–429. [arXiv:1803.02579](https://arxiv.org/abs/1803.02579)
* Sechidis, K., Tsoumakas, G., & Vlahavas, I. (2011). On the Stratification of Multi-Label Data. *Machine Learning and Knowledge Discovery in Databases (ECML-PKDD)*, Part III, 145–158. [DOI](https://doi.org/10.1007/978-3-642-23808-6_10)
* Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. *Proceedings of the IEEE International Conference on Computer Vision (ICCV)*, 618–626. [CVF Open Access](https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html)
* Steiner, A., Kolesnikov, A., Zhai, X., Wightman, R., Uszkoreit, J., & Beyer, L. (2022). How to train your ViT? Data, Augmentation, and Regularization in Vision Transformers. *Transactions on Machine Learning Research (TMLR)*. [OpenReview](https://openreview.net/forum?id=4nPswr1KcP) | [arXiv:2106.10270](https://arxiv.org/abs/2106.10270)
* Sudre, C. H., Li, W., Vercauteren, T., Ourselin, S., & Jorge Cardoso, M. (2017). Generalised Dice Overlap as a Deep Learning Loss Function for Highly Unbalanced Segmentations. *Deep Learning in Medical Image Analysis and Multimodal Learning for Clinical Decision Support (DLMIA / MICCAI)*, 240–248. [DOI](https://doi.org/10.1007/978-3-319-67558-9_28) | [arXiv:1707.03237](https://arxiv.org/abs/1707.03237)
* Touvron, H., Cord, M., Sablayrolles, A., Synnaeve, G., & Jégou, H. (2021). Going deeper with Image Transformers. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 32–42. [CVF Open Access](https://openaccess.thecvf.com/content/ICCV2021/html/Touvron_Going_Deeper_With_Image_Transformers_ICCV_2021_paper.html) | [arXiv:2103.17239](https://arxiv.org/abs/2103.17239)
* van der Maaten, L., & Hinton, G. (2008). Visualizing Data using t-SNE. *Journal of Machine Learning Research (JMLR)*, 9(86), 2579–2605. [JMLR](https://jmlr.org/papers/v9/vandermaaten08a.html)
* Wasserstein, R. L., & Lazar, N. A. (2016). The ASA Statement on *p*-Values: Context, Process, and Purpose. *The American Statistician*, 70(2), 129–133. [DOI](https://doi.org/10.1080/00031305.2016.1154108)
* Wattenberg, M., Viégas, F., & Johnson, I. (2016). How to Use t-SNE Effectively. *Distill*, 1(10), e2. [Distill](https://distill.pub/2016/misread-tsne/)
* Wu, Y., & He, K. (2018). Group Normalization. *Proceedings of the European Conference on Computer Vision (ECCV)*, 3–19. [CVF Open Access](https://openaccess.thecvf.com/content_ECCV_2018/html/Yuxin_Wu_Group_Normalization_ECCV_2018_paper.html)
* Xie, E., Wang, W., Yu, Z., Anandkumar, A., Alvarez, J. M., & Luo, P. (2021). SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers. *Advances in Neural Information Processing Systems (NeurIPS)*, 34, 12077–12090. [NeurIPS Proceedings](https://proceedings.neurips.cc/paper/2021/file/64f1f27bf1b4ec22924fd0acb550c235-Paper.pdf) | [arXiv:2105.15203](https://arxiv.org/abs/2105.15203)
* Zagoruyko, S., & Komodakis, N. (2017). DiracNets: Training Very Deep Neural Networks Without Skip-Connections. *arXiv preprint arXiv:1706.00388*. [arXiv:1706.00388](https://arxiv.org/abs/1706.00388)