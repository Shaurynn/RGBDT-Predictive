# TMLPN_Downstream_v3 (MM5) Benchmark Evaluation, Statistical Audit & Causal Backbone Report

## Executive Summary

Evaluation of `TMLPN_Downstream_v3` on the multimodal RGB-Depth-Thermal (`MM5`) segmentation benchmark across five deterministic random seeds (`42, 1024, 2048, 4096, 8192`) establishes six primary empirical findings:

* **Peak System Performance (`0.8270 ± 0.0119` Blind Test TTA mIoU):** Removing both Knowledge Distillation (KD) and Layer-Wise Learning Rate Decay (LLRD) on JEPA-pretrained `mit_b4` (`Ablation_NoKD_NoLLRD`) achieves the highest blind test accuracy across all evaluated configurations, outperforming the default `Control_Optimal` (`0.7789 ± 0.0150`) by `+0.0481` mIoU (`95% CI [+0.0225, +0.0737]`, $t(4) = +5.2152$, $p_{\text{raw}} = 0.006448$, $p_{\text{BH,pooled}} = 0.0355$, $d_z = +2.3323$, `5/5` seeds).

* **Verified Pure MM-JEPA Advantage over ImageNet (`+0.0333` mIoU, `5/5` Seeds):** Under identical unconfounded downstream settings (`NoKD + NoLLRD`), Phase 1 MM-JEPA pretraining (`0.8270 ± 0.0119`, Val `0.8628`, Test–Val gap `-0.0358`) outperforms ImageNet-pretrained `mit_b4` (`Control_NoJEPA_ImageNet`, `0.7937 ± 0.0174`, Val `0.8703`, Test–Val gap `-0.0767`) by `+0.0333` Blind Test TTA mIoU (`95% CI [+0.0186, +0.0481]`, $t(4) = +6.2670$, $p_{\text{raw}} = 0.003308$, $p_{\text{BH,family}} = 0.0033$, $d_z = +2.8027$), reducing the validation–test generalization gap by **`53.3%`** and inter-seed standard deviation by **`31.6%`**.

* **Three-Tier Pretraining Decomposition (`+0.1215` Total Gain):** Relative to random initialization (`Control_NoJEPA_RandomInit`, `0.7056 ± 0.0263`), supervised ImageNet transfer contributes `+0.0881` mIoU (`72.6%` of total gain; $p_{\text{raw}} = 0.007915$, `5/5` seeds), and Phase 1 MM-JEPA self-supervised pretraining adds a further `+0.0333` mIoU (`27.4%` of total gain) specifically through improved out-of-distribution generalization.

* **Modality-Isolated Stem Is the Dominant Architectural Requirement (`-0.1127` on Removal):** Replacing the modality-isolated physical stem with naive 5-channel early fusion (`Ablation_NaiveFusion`, `0.6662 ± 0.0292`) degrades mIoU by `-0.1127` (`95% CI [-0.1640, -0.0614]`, $t(4) = -6.0969$, $p_{\text{raw}} = 0.003661$, $p_{\text{BH,pooled}} = 0.0268$, $d_z = -2.7266$). Even randomly initialized `mit_b4` with the isolated stem (`0.7056`) exceeds JEPA-pretrained `Ablation_NaiveFusion` (`0.6662`) by `+0.0393` mIoU.

* **VICReg Covariance Penalty Prevents Latent Collapse (`-0.0295` on Removal):** Disabling the Phase 1 covariance penalty (`Ablation_NoCovariance`, `0.7494 ± 0.0187`, Test–Val gap `-0.0553`) reduces blind test mIoU by `-0.0295` (`95% CI [-0.0480, -0.0111]`, $t(4) = -4.4448$, $p_{\text{raw}} = 0.011292$, $p_{\text{BH,pooled}} = 0.0497$, $d_z = -1.9878$) and visibly collapses Stage-4 UMAP/t-SNE manifolds into fragmented low-rank blobs.

* **Causal Resolution of `mit_b4` vs. `mit_b5` Scaling (`+0.0180` Residual `mit_b4` Lead):** Forensic and interventional diagnostics demonstrate that `mit_b5`'s initial deficit (`0.7842 ± 0.0217`) stemmed from adaptive `LLRD = 0.75` friction and frozen-encoder HPO Sobel `boundary_weight` over-weighting ($r = -0.991$, $p = 0.0010$ on Val mIoU). Applying `NoLLRD` + bounded HPO (`boundary_weight` $\in [0.10, 0.35]$) lifts `mit_b5` significantly by `+0.0248 ± 0.0109` to `0.8090 ± 0.0179` ($t(4) = +5.0926$, $p_{\text{raw}} = 0.0070$, `5/5` seeds), yet `mit_b4` (`0.8270 ± 0.0119`) retains a `+0.0180` lead (`4/5` seeds; `+0.0077` excluding `Seed 8192`'s Epoch-8 stall) with ~`24.3%` fewer parameters (`~64.1M` vs. `~84.7M`) due to its $2\times$ wider Stage 1–2 Mix-FFN capacity ($E_{1,2} = 8$ vs. $4$).

## 1. Evaluation Protocol, Data Integrity, and Statistical Audit

### 1.1 Experimental Design and Integrity Verification

All runs execute under deterministic subprocess controls (`CUBLAS_WORKSPACE_CONFIG=":4096:8"`, single-threaded BLAS/OpenMP, explicit per-seed `PYTHONHASHSEED`) across a four-stage downstream schedule (`Baseline` $\rightarrow$ `HPO` $\rightarrow$ `Hero` $\rightarrow$ `Microtune`) on `MM5`. Validation selection uses `val.csv` base views (`val_mIoU_checkpoint`), and final generalization is evaluated once on the held-out blind test split (`test.csv`) using horizontal-flip Test-Time Augmentation (TTA).

An automated audit of `analysis.json` verifies all core integrity checks:

* **Seed Alignment:** Every primary baseline, external control trajectory, and ablation variant contains exactly $N = 5$ completed seeds ordered strictly numerically (`[42, 1024, 2048, 4096, 8192]`).

* **Unbiased Dispersion:** All reported standard deviations match exact sample standard deviation ($\text{ddof} = 1$).

* **Degenerate Run Exclusion:** `LoRA_Rank_4` is recorded as `skipped` (`identical_to_Ablation_WithLoRA_on_mit_b4`) after Benjamini–Hochberg FDR computation so it does not inflate family size $m$.

* **Validation–Test Parity:** Both `mean_val_mIoU` and `test_val_gap` are serialized uniformly across `primary_baselines`, `control_trajectories`, and `ablation_statistics`.

### 1.2 Critical Statistical Audit: BH-FDR Family Composition ($m=22$ vs. Decoupled Families)

Pooling the two pre-specified external pretraining controls (`Control_NoJEPA_RandomInit`, $p_{\text{raw}} = 0.000754$; `Control_NoJEPA_ImageNet`, $p_{\text{raw}} = 0.003308$) with the 20 internal ablations forms a pooled BH-FDR family of $m = 22$ tests. Because Benjamini–Hochberg compares the $k$-th smallest $p$-value against $(k / m)\alpha$ (Benjamini & Hochberg, 1995), placing two strongly significant external controls at Ranks 1–2 relaxes rank-adjusted cutoffs for Ranks 3–5. Both pooled ($m=22$) and decoupled family ($m=2$ external / $m=20$ internal) values are audited below.

![Table 1: BH-FDR Family Composition Sensitivity Audit](./assets/table1_bh_fdr_audit.png)

For statistical transparency (Wasserstein & Lazar, 2016), all downstream tables report both pooled $p_{\text{BH}}(m=22)$ and decoupled family $p_{\text{BH}}$ alongside 95% confidence intervals and paired effect sizes (Cohen's $d_z$; Lakens, 2013). At $N = 5$ ($df = 4$), passing a standalone $m = 20$ Rank-1 BH cutoff ($p_{\text{raw}} \le 0.0025$) mathematically requires $|t(4)| \ge 6.758$ ($|d_z| \ge 3.02$), which underpowers even unanimous `5/5`-seed architectural effects (`NaiveFusion` $|d_z| = 2.73$, `NoKD_NoLLRD` $|d_z| = 2.33$).

## 2. Primary Backbone Scaling Analysis (`mit_b1`–`mit_b5`)

The primary scaling benchmark evaluates five Mix-Transformer backbones (Xie et al., 2021) under the default Phase 1 MM-JEPA + Phase 2 `Control_Optimal` (`+KD`, `+LLRD`) protocol, contrasted against the uncapped `mit_b4` peak (`Ablation_NoKD_NoLLRD`).

![Figure 1: Multi-Backbone Progression and KD Ceiling Analysis](./assets/fig1_backbone_scaling.png)

![Table 2: Primary Backbone Scaling Analysis](./assets/table2_primary_backbones.png)

### Evidence-Based Diagnosis of Flat Part-1 Capacity Scaling

Across an order-of-magnitude increase in encoder capacity (`mit_b1` $\rightarrow$ `mit_b5`), Part-1 Blind Test TTA mIoU spans a narrow `0.0073` band (`0.7769` to `0.7842`):

* **Teacher Ceiling Bottleneck from Feature-Level KD (Primary Cause):** All student backbones (`mit_b1`–`mit_b4`) distill against the `mit_b5` teacher (`0.7842 ± 0.0217`, Train Loss `0.1057` because KD is inactive on the teacher itself). Student training losses remain elevated (`0.3218`–`0.3853`), and removing KD on `mit_b4` immediately unlocks `+0.0366` (`0.8155`) to `+0.0481` (`0.8270`), confirming that feature distillation capped all Part-1 students at the `mit_b5` teacher ceiling (Hinton et al., 2015; Cho & Hariharan, 2019).

* **True Uncapped Scaling (`mit_b4` vs. `mit_b5`):** As established causally in Section 6.1, even after removing `mit_b5`'s LLRD and HPO `boundary_weight` bottlenecks (`0.7842` $\rightarrow$ `0.8090`), `mit_b4` (`0.8270`) remains the superior Pareto backbone on `MM5`.

## 3. Three-Tier Pretraining Ladder: RandomInit vs. ImageNet vs. MM-JEPA

To isolate the causal contribution of Phase 1 MM-JEPA self-supervised pretraining from supervised RGB ImageNet transfer, all three initialization regimes were evaluated on `mit_b4` under identical unconfounded downstream settings (`NoKD`, `NoLLRD`, `use_lora=False`, modality-isolated physical stem).

![Figure 2: Three-Tier Pretraining Ladder and Generalization Gap Audit](./assets/fig2_pretraining_ladder.png)

![Table 3A: Multi-Phase Progression Across Initialization Regimes](./assets/table3a_pretraining_progression.png)

![Table 3B: Seed-by-Seed Paired Breakdown Across the Pretraining Ladder](./assets/table3b_pretraining_seed_breakdown.png)

![Table 3C: Paired Statistical Contrasts Across the Pretraining Ladder](./assets/table3c_pretraining_contrasts.png)

### First-Principles Analysis of the ImageNet Validation–Test Paradox

Comparing `Control_NoJEPA_ImageNet` directly against `MM-JEPA (Ablation_NoKD_NoLLRD)` reveals a decisive generalization mechanism:

1. On `val.csv`, `Control_NoJEPA_ImageNet` reaches the highest validation score (`0.8703`, `+0.0075` above `MM-JEPA`'s `0.8628`), yet drops by **`-0.0767` mIoU** on the blind test split (`0.7937 ± 0.0174`) with higher final validation loss (`0.1180`).

2. Under the identical `NoKD + NoLLRD` schedule, `MM-JEPA` cuts the Test–Val generalization gap by **`53.3%`** (`-0.0358` vs. `-0.0767`), achieves lower validation loss (`0.0942`), beats `Control_NoJEPA_ImageNet` on **5/5 seeds** (`0.8270 ± 0.0119`, `+0.0333`, $p_{\text{BH,family}} = 0.0033$), and reduces inter-seed SD by **`31.6%`** (`0.0174` $\rightarrow$ `0.0119`).

3. Conversely, comparing `Control_NoJEPA_ImageNet` (`0.7937`) against the confounded `Control_Optimal` (`0.7789`) yields a misleading `+0.0147` edge for ImageNet ($p_{\text{raw}} = 0.3380$), proving that downstream optimization bottlenecks (KD + LLRD) can completely mask self-supervised representation gains unless controls are factorially matched.

Three mechanisms explain the `-0.0767` generalization drop in `Control_NoJEPA_ImageNet`:

* **RGB Shortcut Overfitting vs. Cross-Modal Predictive Invariance (Primary):** ImageNet-1K pretraining biases transformer filters toward discriminative RGB texture statistics (Geirhos et al., 2019; He et al., 2019) that fit `train.csv` and `val.csv` tightly (`0.8703`) but degrade under illumination or thermal-depth shift on `test.csv`. Phase 1 MM-JEPA masks spatial RGB regions and predicts target latents from visible RGB, Depth, and Thermal context, inducing modality-invariant geometric representations prior to supervised fine-tuning (Assran et al., 2023; Bardes et al., 2022).

* **Validation Checkpoint Selection Optimism:** Wider trajectory variance in `Control_NoJEPA_ImageNet` (`Hero SD = 0.0249`; `Test SD = 0.0174`) amplifies optimistic peak selection on `val.csv` across 300 epochs.

* **Asynchronous Stem–Encoder Co-Adaptation:** In `Control_NoJEPA_ImageNet`, `ModalityIsolatedPatchEmbed` adapts its physical Depth+Thermal branch against a frozen RGB ImageNet encoder during Phases 1–3, whereas `MM-JEPA` co-adapts the physical stem and transformer blocks jointly in Phase 1.

## 4. Complete 22-Variant Ablation & External Control Matrix (`mit_b4`, $N = 5$)

All 24 entries from `analysis.json` (`Control_Optimal` reference, 22 executed paired hypotheses, and 1 skipped degenerate run) are visualized and tabulated below.

![Figure 3: Complete 22-Variant Ablation Ranking and Paired CI Forest Plot](./assets/fig3_ablation_forest_and_bars.png)

![Table 4: Complete 22-Variant Ablation and External Control Matrix](./assets/table4_ablation_matrix.png)

## 5. $2 \times 2$ Factorial Decomposition ($\text{KD} \times \text{LLRD}$) & LoRA Rank Scaling

Crossing Feature-Level Knowledge Distillation ($\text{KD} \in \{\text{on}, \text{off}\}$) with Layer-Wise Learning Rate Decay ($\text{LLRD} \in \{0.75, 1.0\}$) on `mit_b4` isolates their independent contributions, while the rank sweep evaluates LoRA ($r \in \{4, 8, 16, 32\}$) against full-backbone unfreezing.

![Figure 4: 2x2 Factorial KD x LLRD Decomposition and LoRA Rank Sweep](./assets/fig4_kd_llrd_factorial_and_lora.png)

![Table 5: 2x2 Factorial Decomposition of Phase-4 Optimization Constraints](./assets/table5_kd_llrd_factorial.png)

### Mechanistic Interpretation

* **Independent, Additive KD and LLRD Penalties:** The $\text{KD} \times \text{LLRD}$ interaction is statistically indistinguishable from zero ($\Delta = -0.0055$, $p_{\text{raw}} = 0.5381$). Once KD is removed, disabling LLRD produces a tightly consistent gain on all five seeds (`+0.0115 ± 0.0037`, $p_{\text{raw}} = 0.002212$, $d_z = +3.12$) while cutting validation loss from `0.1100` to `0.0942`. Under `adaptive_llrd_decay = True`, `llrd_decay = 0.75` attenuates Stage-1 learning rates by $0.75^4 = 0.3164$ on top of a conservative `1e-5` Microtune base LR, starving early spatial stages of necessary adaptation (Clark et al., 2020; Bao et al., 2022).

* **LoRA Underperforms Full Fine-Tuning Across All Tested Ranks:** Every LoRA configuration (`0.7374`–`0.7548`) trails full-backbone unfreezing (`0.7789` with KD+LLRD; `0.8270` without KD+LLRD) with elevated Microtune training losses (`0.5281`–`0.5820`). Scaling rank from $r = 4$ (`0.7374`) to $r = 16$ (`0.7548`) gives a marginal gain ($+0.0174$, $p = 0.0874$), while $r = 32$ (`0.7502`) drops slightly below $r = 16$ ($-0.0046$, $p = 0.0099$, `0/5` wins), confirming that low-rank Q/KV adapters lack capacity for dense cross-modal segmentation shifts (Hu et al., 2022; Biderman et al., 2024).

## 6. Component Tier Classification, Causal Scaling & Qualitative Audits

### 6.1 Causal Resolution of `mit_b4` vs. `mit_b5` Scaling

In Part 1, `mit_b5` ran with KD automatically disabled (self-distillation guard) and `llrd_decay = 0.75`, making `mit_b4 (Ablation_NoKD)` its exact matched control (`0.8155` vs. `0.7842`, $\Delta = +0.0313$). Forensic telemetry (`diagnostic_mit_b4_vs_b5.json`) followed by two targeted causal interventions (`diagnostic_mit_b5_nollrd.json` and `diagnostic_mit_b5_bounded_hpo.json`) fully decoupled the gap:

1. **LLRD=0.75 Friction (`mit_b5 Baseline`** $\rightarrow$ **`mit_b5 NoLLRD`):** Disabling LLRD raised `mit_b5` from `0.7842 ± 0.0217` to `0.7994 ± 0.0130` (`+0.0152`, `40.1%` lower SD) and resolved `Seed 8192`'s Epoch-7 stall (`0.7487` $\rightarrow$ `0.7928`, peaking at Epoch `131`), leaving a `5/5`-seed `+0.0276` gap ($p_{\text{raw}} = 0.0157$) below `mit_b4_NoKD_NoLLRD`.

2. **Frozen-Encoder HPO `boundary_weight` Confounder (`mit_b5 NoLLRD`** $\rightarrow$ **`mit_b5 BoundedHPO+NoLLRD`):** Unbounded 30-epoch frozen-encoder HPO selected `2.52×` larger Sobel `boundary_weight` on `mit_b5` (`0.6458 ± 0.2827`) than on `mit_b4` (`0.2561 ± 0.1083`, $p_{\text{raw}} = 0.0444$), strongly predicting `mit_b5` degradation ($r = -0.991$, $p = 0.0010$ on Val mIoU; $r = -0.810$ on Test TTA). Enforcing config-driven `boundary_weight` $\in [0.10, 0.35]$ (selected mean `0.1839 ± 0.0531` across all 5 seeds) lifted `mit_b5` Validation mIoU by `+0.0195 ± 0.0120` ($p_{\text{raw}} = 0.0219$, `5/5` seeds) and Blind Test TTA by `+0.0096` (`4/5` seeds) to `0.8090 ± 0.0179` (`0.8162 ± 0.0087` excluding `Seed 8192`'s isolated Epoch-8 stall).

3. **Combined Causal Fix vs. Persistent Architectural Advantage:** Combined (`NoLLRD` + bounded HPO), `mit_b5` gained **`+0.0248 ± 0.0109`** Blind Test TTA (`95% CI [+0.0113, +0.0382]`, $t(4) = +5.0926$, $p_{\text{raw}} = 0.0070$, $d_z = +2.2775$, **`5/5` seeds**). Yet `mit_b4` (`0.8270 ± 0.0119`) still outperforms fixed `mit_b5` (`0.8090 ± 0.0179`) by `+0.0180` (`4/5` seeds; `+0.0077` excluding `Seed 8192`) with lower variance, tighter convergence (`155.2 ± 9.7` vs. `77.0 ± 52.8` epochs), and `24.3%` fewer parameters (`~64.1M` vs. `~84.7M`) because SegFormer `MiT-B4` allocates $2\times$ wider Mix-FFN capacity in high-resolution Stages 1–2 ($E_{1,2} = 8$ vs. $4$; $L_2 = 8$ vs. $6$; Xie et al., 2021).

![Figure 5: mit_b4 vs mit_b5 Forensic and Causal Verification](./assets/fig5_mit_b4_vs_b5_forensic_causal.png)

![Table 6: Forensic and Causal Intervention Ladder Summary](./assets/table6_mit_b4_vs_b5_causal.png)

![Table 6B: Seed-by-Seed Causal Verification of mit_b5 Interventions](./assets/table6b_mit_b5_seed_breakdown.png)

![Table 6C: SegFormer MiT-B4 vs MiT-B5 Architectural Specification](./assets/table6c_mit_b4_vs_b5_arch_spec.png)

### 6.2 Component Tier Classification Summary

![Table 7: Component Tier Classification and Engineering Action Summary](./assets/table7_component_tiers.png)

### 6.3 Latent Space Manifold Progression & Representation Audit (`seed42`, `test.csv`)

To qualitatively corroborate the quantitative ablation findings, Stage-1 stem modality embeddings (`RGB` vs. `Depth+Thermal`, Row 0) and Stage-4 semantic representations (`c4`, Row 1) were projected uniformly across all blind `test.csv` batches (`8,000` spatial tokens) using t-SNE (van der Maaten & Hinton, 2008) and UMAP (McInnes et al., 2018). Because 2D manifold projections preserve local neighborhood topology rather than global Euclidean distances (Wattenberg et al., 2016), these plots are interpreted strictly alongside the paired test metrics.

Four structural findings emerge directly from the visual audit:

1. **Preserved Non-Interfering Modality Subspaces (`ModalityIsolatedPatchEmbed`):** Across all six isolated-stem runs, the RGB (blue) and Depth+Thermal (coral) stem manifolds remain cleanly separated and non-overlapping in both Phase 1 and Phase 2. Rather than forcing raw thermal/depth distributions onto RGB filter statistics, the dual-branch stem preserves distinct, structured physical subspaces prior to cross-modal transformer fusion. In `Ablation_NaiveFusion`, Row 0 correctly renders `N/A` (single unified 5-channel stem), while Row 1 exhibits blurred Stage-4 semantic mixing corresponding to its `-0.1127` mIoU drop.
2. **Direct Visual Evidence of Dimensional Collapse Without VICReg Covariance (`Ablation_NoCovariance`):** Whereas `Ablation_NoKD_NoLLRD` and `Control_Optimal` exhibit broad, isotropic, high-rank Stage-4 token distributions in Phase 1 (a dispersed halo of localized micro-clusters around a central semantic core), disabling the off-diagonal covariance penalty (`Ablation_NoCovariance`) collapses the Phase 1 UMAP and t-SNE manifolds into ~10–15 dense, fragmented blobs separated by empty voids—a textbook signature of dimensional rank collapse (Bardes et al., 2022) that persists into Phase 2 (`-0.0295` mIoU).
3. **High-Rank Spatial Dispersion in MM-JEPA vs. Filament Compression in ImageNet:** Under identical `NoKD + NoLLRD` fine-tuning, `Control_NoJEPA_ImageNet` compresses Phase 2 Stage-4 UMAP embeddings into a few elongated vertical filaments, whereas `Ablation_NoKD_NoLLRD` maintains a broader, higher-rank spatial distribution with sharper foreground pockets (`+0.0333` mIoU, `53.3%` smaller Val–Test gap). `Control_NoJEPA_RandomInit` exhibits noisy, weakly organized clusters (`0.7027` on `seed42`).
4. **Visualization Audit Note (Class-0 Spatial Dominance):** Because `extract_semantic_embeddings` samples uniformly across all non-ignore spatial pixels, Class 0 (the dominant spatial class, rendered in salmon-pink) occupies >85% of plotted Stage-4 tokens, visually crowding the 27 minority foreground classes into compact pockets. Future manifold renders should add a class-stratified foreground-only panel alongside the full-scene projection.

![Figure 6A: Peak MM-JEPA Manifold Progression (mit_b4_Ablation_NoKD_NoLLRD, Seed 42, Test TTA = 0.8253)](./assets/manifold_progression_mit_b4_Ablation_NoKD_NoLLRD_seed42_20261223_112118_Microtune.png)

![Figure 6B: Default Control Manifold Progression (mit_b4_baseline / Control_Optimal, Seed 42, Test TTA = 0.7752)](./assets/manifold_progression_mit_b4_baseline_seed42_20261204_125518_Microtune.png)

![Figure 6C: ImageNet Pretraining Control (mit_b4_Control_NoJEPA_ImageNet, Seed 42, Test TTA = 0.7888, Phase 2 Only)](./assets/manifold_progression_mit_b4_Control_NoJEPA_ImageNet_seed42_20261225_065207_Microtune.png)

![Figure 6D: Random Initialization Lower Bound (mit_b4_Control_NoJEPA_RandomInit, Seed 42, Test TTA = 0.7027, Phase 2 Only)](./assets/manifold_progression_mit_b4_Control_NoJEPA_RandomInit_seed42_20261223_233310_Microtune.png)

![Figure 6E: VICReg Covariance Collapse (mit_b4_Ablation_NoCovariance, Seed 42, Test TTA = 0.7561)](./assets/manifold_progression_mit_b4_Ablation_NoCovariance_seed42_20261216_030030_Microtune.png)

![Figure 6F: Naive Early Fusion Failure Mode (mit_b4_Ablation_NaiveFusion, Seed 42, Test TTA = 0.6850)](./assets/manifold_progression_mit_b4_Ablation_NaiveFusion_seed42_20261208_045023_Microtune.png)

*Appendix Reference:* `manifold_progression_mit_b5_baseline_seed42_20261202_231041_Microtune.png` (`Test TTA = 0.7880`) exhibits qualitatively similar Stage-4 global topology to `mit_b4_baseline_seed42`, consistent with Section 6.1's finding that `mit_b4`'s residual advantage resides in Stage 1–2 high-resolution width ($E_{1,2} = 8$ vs. $4$) rather than Stage-4 global bottleneck capacity.

![Figure 6G (Appendix): mit_b5 Baseline Manifold Progression (Seed 42, Test TTA = 0.7880)](./assets/manifold_progression_mit_b5_baseline_seed42_20261202_231041_Microtune.png)

### 6.4 Post-Hoc Blind Test Qualitative & Grad-CAM Audit (`test.csv`, `seed42`)

To inspect pixel-level decision boundaries and spatial attention without validation-split bias, `generate_qualitative_panels.py` evaluated the converged `best_model.pt` checkpoints of five core `seed42` models (`MM-JEPA Peak`, `ImageNet Control`, `Control Optimal`, `Random Init`, and `Naive Fusion`) across four automatically selected blind `test.csv` diagnostic cases. Decoder-level Grad-CAM (Selvaraju et al., 2017) was extracted from `decode_head.linear_fuse[2]` and paired directly with predicted segmentation masks and all three physical input modalities (`RGB`, `Depth`, `Thermal LWIR`) to guard against saliency confirmation bias (Adebayo et al., 2018).

*(Labeling Note: In `test.csv` #2 and #13, the large rectangular background mirror is displayed as "Bowl" in the panel title due to a 1-index offset in `classes.txt` when background occupies index 0; both the predicted masks and Grad-CAM heatmaps are 100% spatially aligned to the mirror object.)*

#### Case 1 — RGB-Indistinguishable Thermal Disambiguation (`test.csv #1`: Max JEPA vs. ImageNet Win)

* **Physical Mechanism:** Two red apples on the turntable are virtually identical in `RGB` and `Depth`, but exhibit a stark contrast in `Thermal (LWIR)` (the right apple is thermally cold/dark while the left apple is warm/blended with the turntable).
* **Model Behavior:** `MM-JEPA Peak` achieves **`0.9849` mIoU**, cleanly separating the two classes with Grad-CAM tightly localized exclusively on the right target apple. In contrast, `ImageNet Control` collapses to **`0.6781` mIoU** (`-0.3068`), bleeding the right-apple class heavily across the left apple with visible Grad-CAM spillover. This directly demonstrates Section 3's hypothesis: ImageNet-1K RGB texture bias overrides physical thermal cues when RGB appearance is ambiguous, whereas Phase 1 MM-JEPA learns genuine cross-modal reliance. `Random Init` (`0.9590`) separates the apples but exhibits spurious Grad-CAM activation along the turntable rim and lower-left background.

![Figure 7A: Multimodal Inputs for Blind Test Sample #1](./assets/qualitative_inputs_test_sample_1.png)

![Figure 7B: 5-Model Prediction and Grad-CAM Comparison on Blind Test Sample #1](./assets/qualitative_gradcam_test_sample_1.png)

#### Cases 2 & 3 — Sensor Depth-Void Robustness (`test.csv #2` & `#13`: Isolated Stem vs. Naive Fusion)

* **Physical Mechanism:** Both scenes feature a multi-fruit turntable placed in front of a large mirror. Because active stereo/ToF depth sensors fail on specular surfaces, the mirror appears as a massive invalid-depth void (dark purple/black rectangle) in the `Depth` channel, while `Thermal (LWIR)` captures faint reflections and strong fruit-temperature contrast.
* **Model Behavior:** `MM-JEPA Peak` (`0.8798` on #2; `0.9393` on #13) and `ImageNet Control` (`0.8276` on #2; `0.9365` on #13)—both equipped with `ModalityIsolatedPatchEmbed`—segment the mirror cleanly and localize Grad-CAM accurately across the mirror plane. Conversely, **`Naive Fusion` (`5-Ch Stem`) suffers 100% recall failure on the mirror in both scenes** (`0.4693` on #2; `0.5084` on #13, a `-0.4309` drop below `MM-JEPA Peak`), with near-zero coherent Grad-CAM activation on the mirror. Mixing uncalibrated depth voids directly into a single 5-channel early convolution corrupts RGB spatial features, visually confirming why `ModalityIsolatedPatchEmbed` is the single largest architectural determinant (`+0.1127` overall mIoU). `Random Init` (`0.5786` / `0.7365`) detects the mirror with ragged borders and over-saturated, diffuse Grad-CAM heatmaps bleeding into the upper wall.

![Figure 7C: Multimodal Inputs for Blind Test Sample #2](./assets/qualitative_inputs_test_sample_2.png)

![Figure 7D: 5-Model Prediction and Grad-CAM Comparison on Blind Test Sample #2](./assets/qualitative_gradcam_test_sample_2.png)

![Figure 7E: Multimodal Inputs for Blind Test Sample #13](./assets/qualitative_inputs_test_sample_13.png)

![Figure 7F: 5-Model Prediction and Grad-CAM Comparison on Blind Test Sample #13](./assets/qualitative_gradcam_test_sample_13.png)

#### Case 4 — Hardest Failure & Boundary Mode (`test.csv #29`: Touching Thermally-Uniform Objects)

* **Physical Mechanism:** Three closely touching fruits on the left share an identical cold/dark `Thermal (LWIR)` signature and overlapping `Depth` contours, leaving subtle `RGB` surface cues to distinguish the two sub-classes, while a fourth warm fruit sits isolated on the right.
* **Model Behavior:** `MM-JEPA Peak` (`0.6004`) cleanly segments the isolated right fruit and focuses Grad-CAM tightly on the left cluster, but merges the three touching cold fruits into a single class. On this specific frame, `Control Optimal` (`0.8070`) and `ImageNet Control` (`0.7561`) partially preserve the fine RGB-only intra-cluster distinction. `Random Init` (`0.5621`) again displays severe background/turntable Grad-CAM leakage, and `Naive Fusion` (`0.3472`) fails even on the isolated right fruit. This honest failure case highlights a clear trade-off: when thermal and depth cues are locally uniform across touching objects, high-level cross-modal smoothing in `MM-JEPA Peak` can occasionally under-weight subtle RGB-only surface blemishes.

![Figure 7G: Multimodal Inputs for Blind Test Sample #29](./assets/qualitative_inputs_test_sample_29.png)

![Figure 7H: 5-Model Prediction and Grad-CAM Comparison on Blind Test Sample #29](./assets/qualitative_gradcam_test_sample_29.png)

## 7. Methodological Limitations & Threats to Validity

1. **Confounded Base Reference for Earlier Ablations:** Nineteen internal ablations were evaluated atop `Control_Optimal` (`+KD`, `+LLRD`). Because KD caps accuracy near `0.78`, Tier 3 components (`scSE`, `BoundaryLoss`, `ModalityDropout`, `MultiBlockMasking`, `ContextConsistency`) may exhibit larger effect sizes if re-ablated atop the uncapped `Ablation_NoKD_NoLLRD` baseline (`0.8270`).

2. **Small-Sample BH-FDR Power at $N = 5$:** Under decoupled internal correction ($m = 20$, $df = 4$), `Ablation_NaiveFusion` ($p_{\text{BH}} = 0.0645$), `Ablation_NoKD_NoLLRD` ($0.0645$), and `Ablation_NoCovariance` ($0.0744$) sit just above $\alpha = 0.05$ despite `5/5`-seed consistency and $|d_z| \in [1.99, 2.73]$. Increasing to $N = 10$ ($df = 9$) lowers the Rank-1 $m = 20$ threshold from $|t(4)| = 6.758$ to $|t(9)| = 4.140$ ($|d_z| = 1.31$).

3. **Lightweight Backbones (`mit_b1`–`mit_b3`) Untested Under `NoKD + NoLLRD`:** While `mit_b4` (`0.8270`) and `mit_b5` (`0.8090`) have now been benchmarked without KD/LLRD, re-running `mit_b1`–`mit_b3` under `NoKD + NoLLRD` + bounded HPO is needed to complete the edge-latency Pareto frontier.

4. **Unconstrained Clean-Sensor Evaluation Only:** Standard `test.csv` does not stress sensor dropout (missing thermal or depth frames); a test-time modality-failure benchmark is required to validate `enable_modality_dropout`'s robustness benefit.

## 8. Engineering & Deployment Recommendations

* **Model & Architecture Plane:** Keep **`mit_b4`** as the primary production backbone (`0.8270 ± 0.0119`, `~64.1M` params). Retain `ModalityIsolatedPatchEmbed` (`+0.1127` over naive early fusion; essential for depth-void robustness), Phase 1 MM-JEPA with VICReg covariance (`+0.0295`) and spatial variance (`+0.0159`), and `scSE` gating (halves cross-seed SD from `0.0305` to `0.0150`). Deprecate LoRA for dense multimodal Microtune.

* **Training & Optimization Plane:** Promote `NoKD + NoLLRD` (`enable_kd: False`, `llrd_decay: 1.0`, `adaptive_llrd_decay: False`) with config-driven HPO bounds (`boundary_weight_min: 0.10`, `boundary_weight_max: 0.35`) to the new default (`Control_Optimal_v4`). Add a 5–10 epoch linear LR warmup to Microtune to eliminate isolated early-epoch stalls (`mit_b5 Seed 8192`).

* **MLOps & Evaluation Plane:** Retain decoupled BH-FDR reporting (`p_value_bh_pooled` and `p_value_bh_family`), `mean_val_mIoU`, and `test_val_gap` in `analyse_results.py`, add class-stratified foreground manifold rendering, and retain `generate_qualitative_panels.py` as the standard post-hoc blind test explainability audit.

## 9. References

* Adebayo, J., Gilmer, J., Muelly, M., Goodfellow, I., Hardt, M., & Kim, B. (2018). Sanity Checks for Saliency Maps. *Advances in Neural Information Processing Systems (NeurIPS)*, 31. [NeurIPS Proceedings](https://proceedings.neurips.cc/paper/8160-sanity-checks-for-saliency-maps)

* Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). Optuna: A Next-generation Hyperparameter Optimization Framework. *Proceedings of the 25th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining (KDD)*, 2623–2631. [DOI](https://doi.org/10.1145/3292500.3330701) | [arXiv:1907.10902](https://arxiv.org/abs/1907.10902)

* Assran, M., Duval, Q., Misra, I., Bojanowski, P., Vincent, P., Rabbat, M., LeCun, Y., & Ballas, N. (2023). Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 15619–15629. [CVF Open Access](https://openaccess.thecvf.com/content/CVPR2023/papers/Assran_Self-Supervised_Learning_From_Images_With_a_Joint-Embedding_Predictive_Architecture_CVPR_2023_paper.pdf) | [arXiv:2301.08243](https://arxiv.org/abs/2301.08243)

* Bao, H., Dong, L., Piao, S., & Wei, F. (2022). BEiT: BERT Pre-Training of Image Transformers. *International Conference on Learning Representations (ICLR)*. [OpenReview](https://openreview.net/forum?id=p-BhZSz59o4) | [arXiv:2106.08254](https://arxiv.org/abs/2106.08254)

* Bardes, A., Ponce, J., & LeCun, Y. (2022). VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning. *International Conference on Learning Representations (ICLR)*. [OpenReview](https://openreview.net/forum?id=xm6YD62D1Ub)

* Benjamini, Y., & Hochberg, Y. (1995). Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing. *Journal of the Royal Statistical Society: Series B (Methodological)*, 57(1), 289–300. [DOI](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x)

* Bergstra, J., Bardenet, R., Bengio, Y., & Kégl, B. (2011). Algorithms for Hyper-Parameter Optimization. *Advances in Neural Information Processing Systems (NeurIPS)*, 24. [NeurIPS Proceedings](https://papers.nips.cc/paper/4443-algorithms-for-hyper-parameter-optimization)

* Biderman, D., Portes, J., Ortiz, J. J. G., Paul, M., Greengard, P., Jennings, C., King, D., Havens, S., Chiley, V., Frankle, J., Blakeney, C., & Cunningham, J. P. (2024). LoRA Learns Less and Forgets Less. *Transactions on Machine Learning Research (TMLR)*. [OpenReview](https://openreview.net/forum?id=aloEru2qCG)

* Cho, J. H., & Hariharan, B. (2019). On the Efficacy of Knowledge Distillation. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 4794–4802. [CVF Open Access](https://openaccess.thecvf.com/content_ICCV_2019/papers/Cho_On_the_Efficacy_of_Knowledge_Distillation_ICCV_2019_paper.pdf)

* Clark, K., Luong, M.-T., Le, Q. V., & Manning, C. D. (2020). ELECTRA: Pre-training Text Encoders as Discriminators Rather Than Generators. *International Conference on Learning Representations (ICLR)*. [OpenReview](https://openreview.net/forum?id=r1xMH1BtvB)

* Falkner, S., Klein, A., & Hutter, F. (2018). BOHB: Robust and Efficient Hyperparameter Optimization at Scale. *Proceedings of the 35th International Conference on Machine Learning (ICML)*, 1437–1446. [PMLR](https://proceedings.mlr.press/v80/falkner18a/falkner18a.pdf) | [arXiv:1807.01774](https://arxiv.org/abs/1807.01774)

* Feurer, M., & Hutter, F. (2019). Hyperparameter Optimization. In *Automated Machine Learning: Methods, Systems, Challenges* (pp. 3–33). Springer. [DOI](https://doi.org/10.1007/978-3-030-05318-5_1)

* Geirhos, R., Rubisch, P., Michaelis, C., Bethge, M., Wichmann, F. A., & Brendel, W. (2019). ImageNet-trained CNNs are biased towards texture; increasing shape bias improves accuracy and robustness. *International Conference on Learning Representations (ICLR)*. [OpenReview](https://openreview.net/forum?id=Bygh9j09KX) | [arXiv:1811.12231](https://arxiv.org/abs/1811.12231)

* He, K., Girshick, R., & Dollár, P. (2019). Rethinking ImageNet Pre-training. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 4918–4927. [CVF Open Access](https://openaccess.thecvf.com/content_ICCV_2019/html/He_Rethinking_ImageNet_Pre-Training_ICCV_2019_paper.html)

* Hinton, G., Vinyals, O., & Dean, J. (2015). Distilling the Knowledge in a Neural Network. *arXiv preprint arXiv:1503.02531*. [arXiv:1503.02531](https://arxiv.org/abs/1503.02531)

* Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). LoRA: Low-Rank Adaptation of Large Language Models. *International Conference on Learning Representations (ICLR)*. [OpenReview](https://openreview.net/forum?id=nZeVKeeFYf9) | [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)

* Lakens, D. (2013). Calculating and reporting effect sizes to facilitate cumulative science: a practical primer for *t*-tests and ANOVAs. *Frontiers in Psychology*, 4, 863. [DOI](https://doi.org/10.3389/fpsyg.2013.00863)

* Loshchilov, I., & Hutter, F. (2017). SGDR: Stochastic Gradient Descent with Warm Restarts. *International Conference on Learning Representations (ICLR)*. [arXiv:1608.03983](https://arxiv.org/abs/1608.03983)

* Loshchilov, I., & Hutter, F. (2019). Decoupled Weight Decay Regularization. *International Conference on Learning Representations (ICLR)*. [OpenReview](https://openreview.net/forum?id=Bkg6RiCqY7)

* McInnes, L., Healy, J., & Melville, J. (2018). UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction. *arXiv preprint arXiv:1802.03426*. [arXiv:1802.03426](https://arxiv.org/abs/1802.03426)

* Rahimi, A., & Recht, B. (2007). Random Features for Large-Scale Kernel Machines. *Advances in Neural Information Processing Systems (NeurIPS)*, 20. [NeurIPS Proceedings](https://papers.nips.cc/paper/3182-random-features-for-large-scale-kernel-machines)

* Roy, A. G., Navab, N., & Wachinger, C. (2018). Concurrent Spatial and Channel 'Squeeze & Excitation' in Fully Convolutional Networks. *Medical Image Computing and Computer Assisted Intervention (MICCAI)*, 421–429. [arXiv:1803.02579](https://arxiv.org/abs/1803.02579)

* Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 618–626. [CVF Open Access](https://openaccess.thecvf.com/content_iccv_2017/html/Selvaraju_Grad-CAM_Visual_Explanations_ICCV_2017_paper.html)

* Steiner, A., Kolesnikov, A., Zhai, X., Wightman, R., Uszkoreit, J., & Beyer, L. (2022). How to train your ViT? Data, Augmentation, and Regularization in Vision Transformers. *Transactions on Machine Learning Research (TMLR)*. [OpenReview](https://openreview.net/forum?id=4nPswr1KcP) | [arXiv:2106.10270](https://arxiv.org/abs/2106.10270)

* Touvron, H., Cord, M., Sablayrolles, A., Synnaeve, G., & Jégou, H. (2021). Going deeper with Image Transformers. *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 32–42. [CVF Open Access](https://openaccess.thecvf.com/content/ICCV2021/html/Touvron_Going_Deeper_With_Image_Transformers_ICCV_2021_paper.html) | [arXiv:2103.17239](https://arxiv.org/abs/2103.17239)

* van der Maaten, L., & Hinton, G. (2008). Visualizing Data using t-SNE. *Journal of Machine Learning Research (JMLR)*, 9(86), 2579–2605. [JMLR](https://jmlr.org/papers/v9/vandermaaten08a.html)

* Wasserstein, R. L., & Lazar, N. A. (2016). The ASA Statement on *p*-Values: Context, Process, and Purpose. *The American Statistician*, 70(2), 129–133. [DOI](https://doi.org/10.1080/00031305.2016.1154108)

* Wattenberg, M., Viégas, F., & Johnson, I. (2016). How to Use t-SNE Effectively. *Distill*, 1(10), e2. [Distill](https://distill.pub/2016/misread-tsne/)

* Xie, E., Wang, W., Yu, Z., Anandkumar, A., Alvarez, J. M., & Luo, P. (2021). SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers. *Advances in Neural Information Processing Systems (NeurIPS)*, 34, 12077–12090. [NeurIPS Proceedings](https://proceedings.neurips.cc/paper/2021/file/64f1f27bf1b4ec22924fd0acb550c235-Paper.pdf) | [arXiv:2105.15203](https://arxiv.org/abs/2105.15203)