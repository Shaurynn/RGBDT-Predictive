import os
import re
import glob
import json
import math
import argparse
import warnings
import torch
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.multitest import multipletests
from sklearn.manifold import TSNE
import umap.umap_ as umap
from torch.utils.data import DataLoader

from dataset_jepa import DownstreamSegmentationDataset
import models

warnings.filterwarnings("ignore", message=".*n_jobs value 1 overridden.*")

# Ablation and control variants that require a specific non-default reference to avoid confounding factors
CUSTOM_CONTROL_PAIRS = {
    "Ablation_NoDynamicLoRA": "Ablation_WithLoRA",
    "Control_NoJEPA_ImageNet": "Ablation_NoKD_NoLLRD",
    "Control_NoJEPA_RandomInit": "Ablation_NoKD_NoLLRD",
}

REF_FOOTNOTE_MARKERS = ("†", "‡", "§", "¶")


def parse_args():
    parser = argparse.ArgumentParser(description="TMLPN Unified CVPR Evaluation & Latent Visualization Engine")
    parser.add_argument("--model", type=str, default="TMLPN_Downstream_v3", help="Target architecture namespace")
    parser.add_argument("--dataset", type=str, default="MM5", help="Target dataset name")
    parser.add_argument("--img_height", type=int, default=480, help="Evaluation image height")
    parser.add_argument("--img_width", type=int, default=640, help="Evaluation image width")
    parser.add_argument("--samples", type=int, default=8000, help="Max spatial tokens to sample per latent projection")
    parser.add_argument("--skip_latents", action="store_true", help="Flag to bypass heavy UMAP/t-SNE rendering")
    parser.add_argument(
        "--all_phases",
        action="store_true",
        help="Render Stage-2 UMAP/t-SNE manifolds for all phases (Baseline/Hpo/Hero/Microtune) instead of Microtune only"
    )
    parser.add_argument(
        "--ablation_backbone",
        type=str,
        default=None,
        help="Explicitly filter ablation statistics to a single backbone when multiple ablation backbones exist on disk"
    )
    return parser.parse_args()


def atomic_json_save(obj, path: str) -> None:
    """Prevents truncated JSON evaluation summaries if the process is terminated mid-write."""
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4)
    os.replace(tmp_path, path)


def sort_seed_keys(seed_keys) -> list:
    """Sorts seed identifiers numerically when integer-parseable, preserving deterministic ordering."""
    return sorted(
        seed_keys,
        key=lambda s: (0, int(s)) if str(s).isdigit() else (1, str(s))
    )


def sample_std(values: list) -> float:
    """Unbiased sample standard deviation (ddof=1), returning 0.0 for single-seed entries."""
    if len(values) <= 1:
        return 0.0
    return float(np.std(values, ddof=1))


def significance_stars(p_val, is_sig) -> str:
    if not is_sig or not isinstance(p_val, (int, float)):
        return ""
    if p_val < 0.001:
        return "***"
    if p_val < 0.01:
        return "**"
    if p_val < 0.05:
        return "*"
    return ""


def configure_dark_mode() -> None:
    plt.style.use('dark_background')
    sns.set_theme(
        style="dark",
        context="paper",
        rc={
            "axes.facecolor": "#0d1117",
            "figure.facecolor": "#0d1117",
            "grid.color": "#30363d",
            "axes.edgecolor": "#30363d",
            "text.color": "#c9d1d9",
            "xtick.color": "#c9d1d9",
            "ytick.color": "#c9d1d9"
        }
    )


def render_na_panel(ax, title: str, message: str) -> None:
    ax.set_facecolor("#0d1117")
    ax.text(
        0.5, 0.5, message,
        ha='center', va='center', color='#8b949e', fontsize=11,
        transform=ax.transAxes, wrap=True
    )
    ax.set_title(title, fontweight='bold', color='white')
    ax.set_xticks([])
    ax.set_yticks([])


def summarize_phase_seed_map(seed_data: dict) -> dict:
    """Aggregates per-seed metrics in numeric seed order with unbiased sample SD (ddof=1)."""
    ordered_seeds = sort_seed_keys(seed_data.keys())
    scores = [seed_data[s]["mIoU"] for s in ordered_seeds]
    val_scores = [
        seed_data[s]["val_mIoU"] for s in ordered_seeds
        if isinstance(seed_data[s]["val_mIoU"], (int, float)) and seed_data[s]["val_mIoU"] >= 0.0
    ]
    raw_t_loss = [
        seed_data[s]["train_loss"] for s in ordered_seeds
        if isinstance(seed_data[s]["train_loss"], (int, float))
    ]
    raw_v_loss = [
        seed_data[s]["val_loss"] for s in ordered_seeds
        if isinstance(seed_data[s]["val_loss"], (int, float))
    ]
    return {
        "seeds_evaluated": len(scores),
        "seeds": [int(s) if str(s).isdigit() else s for s in ordered_seeds],
        "mean_mIoU": round(float(np.mean(scores)), 4),
        "std_dev": round(sample_std(scores), 4),
        "mean_val_mIoU": round(float(np.mean(val_scores)), 4) if val_scores else None,
        "mean_train_loss": round(float(np.mean(raw_t_loss)), 4) if raw_t_loss else None,
        "mean_val_loss": round(float(np.mean(raw_v_loss)), 4) if raw_v_loss else None,
        "raw_scores": scores
    }


def resolve_phase1_weights_for_run(model_name: str, dataset: str, parent_folder: str,
                                   backbone: str, trial_base: str, trial_name: str,
                                   p2_weights_path: str):
    """
    Resolves Phase 1 foundation encoder weights for manifold projection using:
    1. Direct trial-scoped weight path under weights/<model>/<dataset>/<trial_name>/.
    2. Provenance metadata (`phase1_weights_loaded`, `phase1_weights_path`) in results.json
       or sibling *_Baseline/results.json so cloned ablations locate their true Phase 1 weights
       while No-JEPA controls strictly render Phase 2 only.
    3. Controlled baseline_seed42 fallback strictly for baseline / Control_Optimal.
    """
    p1_weights = os.path.join("weights", model_name, dataset, trial_name, f"jepa_context_encoder_{backbone}.pt")
    if os.path.exists(p1_weights):
        return p1_weights

    run_dir = os.path.dirname(p2_weights_path)
    parent_dir = os.path.dirname(run_dir)
    candidate_jsons = [os.path.join(run_dir, "results.json")]
    baseline_dirs = sorted(glob.glob(os.path.join(parent_dir, "*_Baseline")))
    if baseline_dirs:
        candidate_jsons.append(os.path.join(baseline_dirs[-1], "results.json"))

    for meta_path in candidate_jsons:
        if not os.path.exists(meta_path):
            continue
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue

        loaded_flag = meta.get("phase1_weights_loaded")
        recorded_path = meta.get("phase1_weights_path")
        if loaded_flag is False:
            init_src = meta.get("encoder_init_source") or "no_phase1_jepa"
            print(f"[!] NOTICE: {parent_folder} trained without Phase 1 JEPA ({init_src}); rendering Phase 2 only.")
            return None
        if loaded_flag is True and recorded_path and os.path.exists(recorded_path):
            return recorded_path

    if trial_base in {"baseline", "Control_Optimal"}:
        fallback_p1 = os.path.join("weights", model_name, dataset, "baseline_seed42", f"jepa_context_encoder_{backbone}.pt")
        if os.path.exists(fallback_p1):
            return fallback_p1
        print(f"[!] NOTICE: No Phase 1 weights found for {parent_folder}; rendering Phase 2 only.")
        return None

    print(f"[!] NOTICE: No Phase 1 weights found for {parent_folder}; rendering Phase 2 only (skipping baseline fallback).")
    return None


# ====================================================================================
# --- PART 1: METRIC AGGREGATION & STATISTICAL PLOTTING ---
# ====================================================================================

def generate_metric_visualizations(primary_baselines: dict, ablation_stats: dict, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.2)

    if primary_baselines:
        plt.figure(figsize=(9, 6))
        trajectory_records = []
        for backbone in sorted(primary_baselines.keys()):
            phases = primary_baselines[backbone]
            for phase in ["baseline", "hero", "microtune"]:
                if phase in phases:
                    for seed in sort_seed_keys(phases[phase].keys()):
                        metrics = phases[phase][seed]
                        val_metric = metrics.get("val_mIoU")
                        plot_val = (
                            float(val_metric)
                            if isinstance(val_metric, (int, float)) and val_metric >= 0.0
                            else float(metrics["mIoU"])
                        )
                        trajectory_records.append({
                            "Backbone": backbone,
                            "Phase": phase.capitalize(),
                            "mIoU": plot_val
                        })

        df_traj = pd.DataFrame(trajectory_records)
        if not df_traj.empty:
            df_traj["Phase"] = pd.Categorical(
                df_traj["Phase"],
                categories=["Baseline", "Hero", "Microtune"],
                ordered=True
            )
            df_traj = df_traj.sort_values("Phase")
            ax = sns.lineplot(
                data=df_traj, x='Phase', y='mIoU', hue='Backbone',
                marker='o', linewidth=2.5, markersize=8, palette='viridis',
                errorbar='sd'
            )
            ax.set_title("Architecture Progression Trajectory (Multi-Seed, Mean ± SD)", fontweight='bold')
            ax.set_ylabel("Validation mIoU (val.csv, Base View)")
            ax.set_xlabel("Training Phase")
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, "phase_progression_trajectory.png"), dpi=200)
            plt.close()

    if ablation_stats:
        ablation_records = []
        custom_ref_symbols = {}
        for trial, stats_data in ablation_stats.items():
            if stats_data.get("skipped_reason") or stats_data.get("mean_mIoU") is None:
                continue
            ref_var = stats_data.get("reference_variant", "Control_Optimal")
            stars = significance_stars(
                stats_data.get("p_value_vs_control"),
                stats_data.get("is_statistically_significant")
            )
            if ref_var and ref_var != "Control_Optimal":
                if ref_var not in custom_ref_symbols:
                    idx = len(custom_ref_symbols)
                    marker = (
                        REF_FOOTNOTE_MARKERS[idx]
                        if idx < len(REF_FOOTNOTE_MARKERS)
                        else f"[{idx + 1}]"
                    )
                    custom_ref_symbols[ref_var] = marker
                stars = f"{stars}{custom_ref_symbols[ref_var]}"

            ablation_records.append({
                "Variant": trial.replace("Ablation_", "").replace("_", " "),
                "Mean mIoU": stats_data["mean_mIoU"],
                "Std Dev": stats_data["std_dev"],
                "Stars": stars
            })

        df_abl = pd.DataFrame(ablation_records)
        if not df_abl.empty:
            fig = plt.figure(figsize=(max(10, 0.9 * len(df_abl)), 7.0))
            ax = sns.barplot(x='Variant', y='Mean mIoU', hue='Variant', data=df_abl, palette='mako', legend=False)
            ax.errorbar(
                x=range(len(df_abl)), y=df_abl['Mean mIoU'], yerr=df_abl['Std Dev'],
                fmt='none', c='black', capsize=5, elinewidth=1.5
            )
            ax.set_title("Ablation Study Results (Multi-Seed, Unbiased Std, BH-FDR Sig.)", fontweight='bold')
            ymax = max(0.1, float((df_abl['Mean mIoU'] + df_abl['Std Dev']).max()) * 1.24)
            ax.set_ylim(0, ymax)
            ax.set_ylabel("Mean mIoU (Blind Test TTA)")
            plt.xticks(rotation=25, ha='right')
            for i, row in df_abl.iterrows():
                star_line = f"{row['Stars']}\n" if row['Stars'] else ""
                ax.annotate(
                    f"{star_line}{row['Mean mIoU']:.4f}\n±{row['Std Dev']:.4f}",
                    (i, row['Mean mIoU'] + row['Std Dev']),
                    ha='center', va='bottom', fontsize=8.5, xytext=(0, 6), textcoords='offset points'
                )

            if custom_ref_symbols:
                footnote_parts = [
                    f"{sym} vs. {ref.replace('Ablation_', '').replace('_', ' ')}"
                    for ref, sym in custom_ref_symbols.items()
                ]
                fig.text(
                    0.5, 0.01,
                    "Unconfounded reference controls (instead of Control Optimal): " + "  |  ".join(footnote_parts),
                    ha='center', fontsize=9, style='italic'
                )
                plt.tight_layout(rect=[0, 0.04, 1, 1])
            else:
                plt.tight_layout()

            plt.savefig(os.path.join(output_dir, "ablation_statistics.png"), dpi=200)
            plt.close(fig)


# ====================================================================================
# --- PART 2: UNIFORM FULL-TEST LATENT SPACE EXTRACTION & PROJECTION ---
# ====================================================================================

def extract_modality_embeddings(model, dataloader, device, max_samples: int, seed: int = 42):
    """
    Samples RGB and Depth+Thermal stem tokens uniformly across ALL batches of the test split.
    Returns (None, None) when the model uses NaiveEarlyFusionPatchEmbed (single unified 5-ch stem)
    so the renderer does not falsely plot identical overlapping manifolds.
    """
    model.eval()
    stem = model.context_encoder.patch_embed1.proj
    if isinstance(stem, models.NaiveEarlyFusionPatchEmbed) or (
        not hasattr(stem, 'forward_split') and not hasattr(stem, 'rgb_proj')
    ):
        return None, None

    rng = np.random.default_rng(seed)
    target_per_modality = max_samples // 2
    num_batches = max(1, len(dataloader))
    per_batch_quota = max(1, math.ceil(target_per_modality / num_batches))

    rgb_chunks, dt_chunks = [], []
    with torch.no_grad():
        for batch in dataloader:
            x_full = batch['x_full'].to(device)
            if hasattr(stem, 'forward_split'):
                rgb_aligned, dt_aligned = stem.forward_split(x_full)
            else:
                rgb_aligned = stem.rgb_proj(x_full[:, :3, :, :])
                dt_raw = stem.depth_therm_proj(x_full[:, 3:, :, :])
                dt_aligned = stem.dt_alignment(dt_raw)

            rgb_flat = rgb_aligned.permute(0, 2, 3, 1).reshape(-1, rgb_aligned.shape[1]).cpu().numpy()
            dt_flat = dt_aligned.permute(0, 2, 3, 1).reshape(-1, dt_aligned.shape[1]).cpu().numpy()

            k = min(per_batch_quota, len(rgb_flat))
            rgb_chunks.append(rgb_flat[rng.choice(len(rgb_flat), k, replace=False)])
            dt_chunks.append(dt_flat[rng.choice(len(dt_flat), k, replace=False)])

    rgb_np = np.concatenate(rgb_chunks, axis=0)
    dt_np = np.concatenate(dt_chunks, axis=0)

    sample_size = min(len(rgb_np), len(dt_np), target_per_modality)
    rgb_idx = rng.choice(len(rgb_np), sample_size, replace=False)
    dt_idx = rng.choice(len(dt_np), sample_size, replace=False)

    features = np.vstack((rgb_np[rgb_idx], dt_np[dt_idx]))
    labels = np.array(['RGB Manifold'] * sample_size + ['Depth+Thermal Manifold'] * sample_size)
    return features, labels


def extract_semantic_embeddings(model, dataloader, device, max_samples: int, seed: int = 42):
    """Samples Stage-4 (c4) semantic embeddings uniformly across ALL batches of the test split."""
    model.eval()
    rng = np.random.default_rng(seed)
    num_batches = max(1, len(dataloader))
    per_batch_quota = max(1, math.ceil(max_samples / num_batches))

    feat_chunks, label_chunks = [], []
    with torch.no_grad():
        for batch in dataloader:
            x_full = batch['x_full'].to(device)
            seg_mask = batch['seg_mask'].to(device)

            _, features = model(x_full, return_features=True)
            c4_latent = features[-1]

            mask_down = torch.nn.functional.interpolate(
                seg_mask.unsqueeze(1).float(),
                size=c4_latent.shape[2:],
                mode='nearest'
            ).squeeze(1).long()

            c4_flat = c4_latent.permute(0, 2, 3, 1).reshape(-1, c4_latent.shape[1])
            mask_flat = mask_down.reshape(-1)

            valid_idx = (mask_flat != 255)
            f_valid = c4_flat[valid_idx].cpu().numpy()
            l_valid = mask_flat[valid_idx].cpu().numpy()
            if len(f_valid) == 0:
                continue

            k = min(per_batch_quota, len(f_valid))
            chosen = rng.choice(len(f_valid), k, replace=False)
            feat_chunks.append(f_valid[chosen])
            label_chunks.append(l_valid[chosen])

    if not feat_chunks:
        return np.empty((0, 0)), np.empty((0,), dtype=np.int64)

    f_np = np.concatenate(feat_chunks, axis=0)
    l_np = np.concatenate(label_chunks, axis=0)
    if len(f_np) > max_samples:
        indices = rng.choice(len(f_np), max_samples, replace=False)
        return f_np[indices], l_np[indices]
    return f_np, l_np


def compute_safe_projection_params(n_samples: int):
    """Computes valid t-SNE perplexity (0 < p < n_samples) and UMAP n_neighbors (2 <= k < n_samples)."""
    if n_samples < 3:
        raise ValueError(f"Need at least 3 samples for 2D t-SNE/UMAP projection, got {n_samples}.")
    perplexity = min(45, max(5, (n_samples - 1) // 3), n_samples - 1)
    n_neighbors = min(15, n_samples - 1)
    return perplexity, n_neighbors


def compute_and_plot_latents(features, labels, title, ax_tsne, ax_umap, palette_type, class_names=None):
    if features is None or labels is None:
        msg = "N/A\n(Naive Early Fusion — Single Unified 5-Ch Stem;\nNo Separate RGB vs. D+T Streams)"
        render_na_panel(ax_tsne, f"t-SNE: {title}", msg)
        render_na_panel(ax_umap, f"UMAP: {title}", msg)
        return

    n_samples = len(features)
    if n_samples < 3:
        msg = f"N/A\n(Insufficient valid tokens: n={n_samples} < 3)"
        render_na_panel(ax_tsne, f"t-SNE: {title}", msg)
        render_na_panel(ax_umap, f"UMAP: {title}", msg)
        return

    perplexity, n_neighbors = compute_safe_projection_params(n_samples)
    tsne_results = TSNE(n_components=2, perplexity=perplexity, random_state=42, max_iter=1000).fit_transform(features)
    umap_results = umap.UMAP(n_neighbors=n_neighbors, min_dist=0.1, metric='cosine', random_state=42).fit_transform(features)

    if palette_type == "semantic" and class_names is not None:
        unique_int_labels = sorted(np.unique(labels).astype(int))
        display_labels = [class_names[int(lbl)] if int(lbl) < len(class_names) else f"Class {lbl}" for lbl in labels]
        hue_order = [class_names[i] if i < len(class_names) else f"Class {i}" for i in unique_int_labels]
        palette_name = "tab20" if len(unique_int_labels) <= 20 else "husl"
        palette = sns.color_palette(palette_name, len(unique_int_labels))
    else:
        display_labels = labels
        hue_order = ["RGB Manifold", "Depth+Thermal Manifold"]
        palette = {"RGB Manifold": "#58a6ff", "Depth+Thermal Manifold": "#ff7b72"}

    df = pd.DataFrame({
        'TSNE_1': tsne_results[:, 0],
        'TSNE_2': tsne_results[:, 1],
        'UMAP_1': umap_results[:, 0],
        'UMAP_2': umap_results[:, 1],
        'Label': display_labels
    })

    sns.scatterplot(
        data=df, x='TSNE_1', y='TSNE_2', hue='Label', hue_order=hue_order,
        palette=palette, s=14, alpha=0.85, ax=ax_tsne, edgecolor='none'
    )
    ax_tsne.set_title(f"t-SNE: {title}", fontweight='bold', color='white')
    ax_tsne.set_xticks([])
    ax_tsne.set_yticks([])

    sns.scatterplot(
        data=df, x='UMAP_1', y='UMAP_2', hue='Label', hue_order=hue_order,
        palette=palette, s=14, alpha=0.85, ax=ax_umap, edgecolor='none'
    )
    ax_umap.set_title(f"UMAP: {title}", fontweight='bold', color='white')
    ax_umap.set_xticks([])
    ax_umap.set_yticks([])

    if palette_type == "semantic":
        for ax in [ax_tsne, ax_umap]:
            legend = ax.legend(title="Structural Class", bbox_to_anchor=(1.04, 1), loc='upper left', borderaxespad=0., fontsize='small')
            plt.setp(legend.get_title(), color='white')
            plt.setp(legend.get_texts(), color='white')
            legend.get_frame().set_facecolor('#161b22')
            legend.get_frame().set_edgecolor('#30363d')


# ====================================================================================
# --- MAIN EVALUATION ENGINE ---
# ====================================================================================

def main():
    args = parse_args()
    base_dir = os.path.join("results", args.model, args.dataset)
    if not os.path.exists(base_dir):
        print(f"[-] CRITICAL: Target directory not found at {base_dir}")
        return

    print(f"\n[*] Booting Unified MLOps Evaluation Engine for {args.model} | {args.dataset}...")

    # ---------------------------------------------------------
    # STAGE 1: METRICS & STATISTICAL ANALYSIS
    # ---------------------------------------------------------
    primary_baselines, ablation_trials, control_trajectories = {}, {}, {}
    ablation_backbones_seen = set()

    run_folder_pattern = re.compile(r"^(.+?)_(baseline|Control_.+|Ablation_.+|LoRA_.+)_seed(\d+)$")
    json_files = sorted(glob.glob(os.path.join(base_dir, "*", "*", "results.json")))

    for json_path in json_files:
        parts = json_path.split(os.sep)
        isolated_backbone = parts[-3]
        with open(json_path, 'r', encoding='utf-8') as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError:
                continue

        phase = data.get("phase", "unknown").lower()
        if phase in ["hpo", "export"]:
            continue

        score = float(data.get("best_mIoU", 0.0))
        val_score = data.get("val_mIoU_checkpoint", None)
        t_loss = data.get("final_train_loss", "N/A")
        v_loss = data.get("final_val_loss", "N/A")
        record = {
            "mIoU": score,
            "val_mIoU": val_score,
            "train_loss": t_loss,
            "val_loss": v_loss,
            "encoder_init_source": data.get("encoder_init_source", None),
            "phase1_weights_loaded": data.get("phase1_weights_loaded", None),
        }

        match = run_folder_pattern.match(isolated_backbone)
        if match:
            backbone, trial_base_name, seed = match.groups()
            if trial_base_name == "baseline":
                primary_baselines.setdefault(backbone, {}).setdefault(phase, {})[seed] = record
            else:
                if args.ablation_backbone and backbone != args.ablation_backbone:
                    continue
                if trial_base_name.startswith("Control_") and trial_base_name != "Control_Optimal":
                    control_trajectories.setdefault(f"{backbone}_{trial_base_name}", {}).setdefault(phase, {})[seed] = record
                if phase == "microtune":
                    ablation_backbones_seen.add(backbone)
                    ablation_trials.setdefault(trial_base_name, {})[seed] = record
        else:
            primary_baselines.setdefault(isolated_backbone, {}).setdefault(phase, {})["42"] = record

    if len(ablation_backbones_seen) > 1:
        raise RuntimeError(
            f"[-] CRITICAL: Multiple ablation backbones detected under {base_dir}: "
            f"{sorted(ablation_backbones_seen)}. Pass `--ablation_backbone <name>` or archive stale "
            f"ablation folders to prevent silent cross-backbone trial collisions."
        )

    ablation_backbone_detected = (
        args.ablation_backbone
        if args.ablation_backbone
        else (next(iter(ablation_backbones_seen)) if ablation_backbones_seen else None)
    )

    # Load any explicitly skipped degenerate ablations (e.g., self-distillation Ablation_NoKD)
    skipped_ablations = {}
    skip_path = os.path.join(base_dir, "skipped_ablations.json")
    if os.path.exists(skip_path):
        try:
            with open(skip_path, "r", encoding="utf-8") as f:
                skipped_ablations = json.load(f)
        except json.JSONDecodeError:
            skipped_ablations = {}

    # Alias Part 1 baseline microtune seeds on the ablation backbone as Control_Optimal (zero disk duplication)
    control_key = "Control_Optimal"
    if (
        control_key not in ablation_trials
        and ablation_backbone_detected in primary_baselines
        and "microtune" in primary_baselines[ablation_backbone_detected]
    ):
        ablation_trials[control_key] = primary_baselines[ablation_backbone_detected]["microtune"]

    # Unconditionally anchor Control_Optimal first so it renders as Bar 0 and Row 0
    if control_key in ablation_trials:
        ablation_trials = {
            control_key: ablation_trials[control_key],
            **{k: v for k, v in sorted(ablation_trials.items()) if k != control_key}
        }

    analysis_payload = {
        "metadata": {
            "model": args.model,
            "dataset": args.dataset,
            "ablation_backbone": ablation_backbone_detected,
            "std_ddof": 1,
            "bh_fdr_families": {}
        },
        "primary_baselines": {},
        "control_trajectories": {},
        "ablation_statistics": {}
    }

    for bb in sorted(primary_baselines.keys()):
        phases = primary_baselines[bb]
        analysis_payload["primary_baselines"][bb] = {}
        for phase in ["baseline", "hero", "microtune"]:
            if phase in phases:
                analysis_payload["primary_baselines"][bb][phase] = summarize_phase_seed_map(phases[phase])

    for ctrl_name in sorted(control_trajectories.keys()):
        phases = control_trajectories[ctrl_name]
        analysis_payload["control_trajectories"][ctrl_name] = {}
        for phase in ["baseline", "hero", "microtune"]:
            if phase in phases:
                analysis_payload["control_trajectories"][ctrl_name][phase] = summarize_phase_seed_map(phases[phase])

    control_seed_map = ablation_trials.get(control_key, {})
    control_scores = [control_seed_map[s]["mIoU"] for s in sort_seed_keys(control_seed_map.keys())]

    raw_p_values = []
    trial_order = []
    family_p_values = {}
    family_trial_order = {}

    for trial_name, seed_data in ablation_trials.items():
        ordered_seeds = sort_seed_keys(seed_data.keys())
        scores = [seed_data[s]["mIoU"] for s in ordered_seeds]
        val_scores = [
            seed_data[s]["val_mIoU"] for s in ordered_seeds
            if isinstance(seed_data[s]["val_mIoU"], (int, float)) and seed_data[s]["val_mIoU"] >= 0.0
        ]
        raw_t_loss = [seed_data[s]["train_loss"] for s in ordered_seeds if isinstance(seed_data[s]["train_loss"], (int, float))]
        raw_v_loss = [seed_data[s]["val_loss"] for s in ordered_seeds if isinstance(seed_data[s]["val_loss"], (int, float))]

        mean_test = float(np.mean(scores))
        mean_val = float(np.mean(val_scores)) if val_scores else None
        test_val_gap = round(mean_test - mean_val, 4) if mean_val is not None else None

        stat_entry = {
            "seeds_evaluated": len(scores),
            "seeds": [int(s) if str(s).isdigit() else s for s in ordered_seeds],
            "raw_scores": scores,
            "mean_mIoU": round(mean_test, 4),
            "std_dev": round(sample_std(scores), 4),
            "mean_val_mIoU": round(mean_val, 4) if mean_val is not None else None,
            "test_val_gap": test_val_gap,
            "mean_train_loss": round(float(np.mean(raw_t_loss)), 4) if raw_t_loss else None,
            "mean_val_loss": round(float(np.mean(raw_v_loss)), 4) if raw_v_loss else None
        }

        if trial_name == control_key:
            stat_entry["bh_family"] = "Reference"
            stat_entry["reference_variant"] = control_key
            stat_entry["test_type"] = "Reference"
            stat_entry["p_value_raw"] = "Reference"
            stat_entry["p_value_bh_pooled"] = "Reference"
            stat_entry["p_value_vs_control"] = "Reference"
            stat_entry["is_statistically_significant"] = "Reference"
            stat_entry["p_value_bh_family"] = "Reference"
            stat_entry["is_statistically_significant_family"] = "Reference"
        else:
            bh_family = (
                "external_pretraining_controls"
                if trial_name.startswith("Control_")
                else "internal_ablations"
            )
            stat_entry["bh_family"] = bh_family

            # Use dedicated unconfounded reference control when defined and available
            custom_ref = CUSTOM_CONTROL_PAIRS.get(trial_name)
            ref_key = custom_ref if (custom_ref and custom_ref in ablation_trials) else control_key
            ref_seed_map = ablation_trials.get(ref_key, {})
            ref_scores = [ref_seed_map[s]["mIoU"] for s in sort_seed_keys(ref_seed_map.keys())]
            stat_entry["reference_variant"] = ref_key

            common_seeds = sort_seed_keys(set(ref_seed_map.keys()) & set(seed_data.keys()))
            if len(common_seeds) > 1:
                c_vals = np.array([ref_seed_map[s]["mIoU"] for s in common_seeds], dtype=np.float64)
                t_vals = np.array([seed_data[s]["mIoU"] for s in common_seeds], dtype=np.float64)
                diffs = t_vals - c_vals
                mean_diff = float(np.mean(diffs))
                std_diff = float(np.std(diffs, ddof=1))
                se_diff = std_diff / math.sqrt(len(diffs))
                t_crit = float(stats.t.ppf(0.975, df=len(diffs) - 1))
                cohens_dz = (mean_diff / std_diff) if std_diff > 0.0 else 0.0

                # Order (t_vals, c_vals) so t_stat sign matches paired_mean_diff = t_vals - c_vals
                t_stat, p_value = stats.ttest_rel(t_vals, c_vals)
                if math.isnan(p_value):
                    p_value = 1.0
                if math.isnan(t_stat):
                    t_stat = 0.0

                stat_entry["test_type"] = "paired_t"
                stat_entry["paired_seeds_tested"] = len(common_seeds)
                stat_entry["paired_mean_diff"] = round(mean_diff, 4)
                stat_entry["paired_ci_95"] = [
                    round(mean_diff - t_crit * se_diff, 4),
                    round(mean_diff + t_crit * se_diff, 4)
                ]
                stat_entry["t_statistic"] = round(float(t_stat), 4)
                stat_entry["cohens_dz"] = round(float(cohens_dz), 4)
                stat_entry["p_value_raw"] = round(float(p_value), 6)
                if len(common_seeds) != len(scores) or len(common_seeds) != len(ref_scores):
                    print(f"[!] WARNING: Seed count mismatch for {trial_name} vs {ref_key} "
                          f"(paired={len(common_seeds)}, trial={len(scores)}, ref={len(ref_scores)}).")
            elif len(ref_scores) > 1 and len(scores) > 1:
                t_stat, p_value = stats.ttest_ind(scores, ref_scores, equal_var=False)
                if math.isnan(p_value):
                    p_value = 1.0
                if math.isnan(t_stat):
                    t_stat = 0.0
                stat_entry["test_type"] = "welch_t"
                stat_entry["t_statistic"] = round(float(t_stat), 4)
                stat_entry["p_value_raw"] = round(float(p_value), 6)
            else:
                p_value = None
                stat_entry["test_type"] = "none"
                stat_entry["p_value_raw"] = "Insufficient Data"

            if p_value is not None:
                raw_p_values.append(float(p_value))
                trial_order.append(trial_name)
                family_p_values.setdefault(bh_family, []).append(float(p_value))
                family_trial_order.setdefault(bh_family, []).append(trial_name)
            else:
                stat_entry["p_value_bh_pooled"] = "Insufficient Data"
                stat_entry["p_value_vs_control"] = "Insufficient Data"
                stat_entry["is_statistically_significant"] = False
                stat_entry["p_value_bh_family"] = "Insufficient Data"
                stat_entry["is_statistically_significant_family"] = False

        analysis_payload["ablation_statistics"][trial_name] = stat_entry

    # 1. Pooled Benjamini-Hochberg FDR across all executed non-degenerate trials
    if raw_p_values:
        reject, pvals_corrected, _, _ = multipletests(raw_p_values, alpha=0.05, method='fdr_bh')
        analysis_payload["metadata"]["bh_fdr_families"]["pooled"] = len(raw_p_values)
        for i, trial_name in enumerate(trial_order):
            p_bh = round(float(pvals_corrected[i]), 4)
            analysis_payload["ablation_statistics"][trial_name]["p_value_bh_pooled"] = p_bh
            analysis_payload["ablation_statistics"][trial_name]["p_value_vs_control"] = p_bh
            analysis_payload["ablation_statistics"][trial_name]["is_statistically_significant"] = bool(reject[i])

    # 2. Decoupled family-specific Benjamini-Hochberg FDR (external_pretraining_controls vs internal_ablations)
    for fam_name, fam_pvals in family_p_values.items():
        if not fam_pvals:
            continue
        fam_reject, fam_corrected, _, _ = multipletests(fam_pvals, alpha=0.05, method='fdr_bh')
        analysis_payload["metadata"]["bh_fdr_families"][fam_name] = len(fam_pvals)
        for i, trial_name in enumerate(family_trial_order[fam_name]):
            analysis_payload["ablation_statistics"][trial_name]["p_value_bh_family"] = round(float(fam_corrected[i]), 4)
            analysis_payload["ablation_statistics"][trial_name]["is_statistically_significant_family"] = bool(fam_reject[i])

    # Document skipped trials AFTER BH-FDR so they never dilute corrected p-values
    for skipped_trial, meta in skipped_ablations.items():
        if (
            ablation_backbone_detected
            and isinstance(meta, dict)
            and meta.get("backbone")
            and meta["backbone"] != ablation_backbone_detected
        ):
            continue
        if skipped_trial not in analysis_payload["ablation_statistics"]:
            analysis_payload["ablation_statistics"][skipped_trial] = {
                "seeds_evaluated": 0,
                "seeds": [],
                "raw_scores": [],
                "mean_mIoU": None,
                "std_dev": None,
                "mean_val_mIoU": None,
                "test_val_gap": None,
                "bh_family": None,
                "skipped_reason": meta.get("skipped_reason", "skipped") if isinstance(meta, dict) else "skipped",
                "reference_variant": None,
                "test_type": "skipped",
                "p_value_raw": None,
                "p_value_bh_pooled": None,
                "p_value_vs_control": None,
                "is_statistically_significant": None,
                "p_value_bh_family": None,
                "is_statistically_significant_family": None
            }

    atomic_json_save(analysis_payload, os.path.join(base_dir, "analysis.json"))

    vis_dir = os.path.join(base_dir, "analysis_plots")
    generate_metric_visualizations(primary_baselines, analysis_payload["ablation_statistics"], vis_dir)

    print("\n" + "=" * 98)
    print(f"📊 CVPR STATISTICAL SUMMARY: {args.model} | {args.dataset} (Unbiased Sample Std, ddof=1)")
    print("=" * 98)
    print(f"{'Backbone':<15} | {'Phase':<12} | {'Reported mIoU ± Std':<19} | {'Val mIoU':<10} | {'Train Loss':<10} | {'Val Loss':<10}")
    print("-" * 98)
    for bb in sorted(primary_baselines.keys()):
        for phase in ["baseline", "hero", "microtune"]:
            if phase in primary_baselines[bb]:
                d = analysis_payload["primary_baselines"][bb][phase]
                phase_label = "Microtune*" if phase == "microtune" else phase.capitalize()
                mu_sigma = f"{d['mean_mIoU']:.4f} ± {d['std_dev']:.4f}"
                v_miou = f"{d['mean_val_mIoU']:.4f}" if d['mean_val_mIoU'] is not None else "N/A"
                t_loss = f"{d['mean_train_loss']:.4f}" if d['mean_train_loss'] is not None else "N/A"
                v_loss = f"{d['mean_val_loss']:.4f}" if d['mean_val_loss'] is not None else "N/A"
                print(f"{bb:<15} | {phase_label:<12} | {mu_sigma:<19} | {v_miou:<10} | {t_loss:<10} | {v_loss:<10}")
        print("-" * 98)
    print("* Microtune Reported mIoU reflects Blind Test TTA (test.csv); Baseline/Hero reflect Val Base (val.csv).")

    if analysis_payload["control_trajectories"]:
        print("\n[ NON-JEPA / EXTERNAL CONTROL TRAJECTORIES (Multi-Seed, Unbiased Sample Std, ddof=1) ]")
        print(f"{'Control Run':<35} | {'Phase':<11} | {'Reported mIoU ± Std':<19} | {'Val mIoU':<10} | {'Train Loss':<10} | {'Val Loss':<10}")
        print("-" * 112)
        for ctrl_name in sorted(analysis_payload["control_trajectories"].keys()):
            for phase in ["baseline", "hero", "microtune"]:
                if phase in analysis_payload["control_trajectories"][ctrl_name]:
                    d = analysis_payload["control_trajectories"][ctrl_name][phase]
                    phase_label = "Microtune*" if phase == "microtune" else phase.capitalize()
                    mu_sigma = f"{d['mean_mIoU']:.4f} ± {d['std_dev']:.4f}"
                    v_miou = f"{d['mean_val_mIoU']:.4f}" if d['mean_val_mIoU'] is not None else "N/A"
                    t_loss = f"{d['mean_train_loss']:.4f}" if d['mean_train_loss'] is not None else "N/A"
                    v_loss = f"{d['mean_val_loss']:.4f}" if d['mean_val_loss'] is not None else "N/A"
                    print(f"{ctrl_name:<35} | {phase_label:<11} | {mu_sigma:<19} | {v_miou:<10} | {t_loss:<10} | {v_loss:<10}")
            print("-" * 112)

    fam_meta = analysis_payload["metadata"]["bh_fdr_families"]
    print(f"\n[ ABLATION MATRIX STATISTICS (Target: {ablation_backbone_detected} | N={len(control_scores)} Seeds | BH-FDR Families: {fam_meta}) ]")
    print(f"{'Ablation Variant':<28} | {'Mean ± Std':<17} | {'Val':<6} | {'Δ (95% CI)':<21} | {'p-raw':<8} | {'p-Pool':<6} | {'p-Fam':<6} | {'dz':<6} | {'Sig (Pool/Fam)'}")
    print("-" * 144)
    for trial, s_data in analysis_payload["ablation_statistics"].items():
        if s_data.get("skipped_reason"):
            print(f"{trial:<28} | {'SKIPPED':<17} | {'---':<6} | {'---':<21} | {'---':<8} | {'---':<6} | {'---':<6} | {'---':<6} | {s_data['skipped_reason']}")
        elif trial == control_key:
            mu_sigma = f"{s_data['mean_mIoU']:.4f} ± {s_data['std_dev']:.4f}"
            v_str = f"{s_data['mean_val_mIoU']:.4f}" if isinstance(s_data.get("mean_val_mIoU"), (int, float)) else "N/A"
            print(f"{trial:<28} | {mu_sigma:<17} | {v_str:<6} | {'Reference':<21} | {'---':<8} | {'---':<6} | {'---':<6} | {'---':<6} | Ref")
        else:
            mu_sigma = f"{s_data['mean_mIoU']:.4f} ± {s_data['std_dev']:.4f}"
            v_str = f"{s_data['mean_val_mIoU']:.4f}" if isinstance(s_data.get("mean_val_mIoU"), (int, float)) else "N/A"
            ci = s_data.get("paired_ci_95")
            diff_str = f"{s_data['paired_mean_diff']:+.4f} [{ci[0]:+.3f},{ci[1]:+.3f}]" if ci else "N/A"
            p_raw_val = s_data.get("p_value_raw")
            p_raw_str = f"{p_raw_val:.5f}" if isinstance(p_raw_val, (int, float)) else str(p_raw_val)
            p_pool_val = s_data.get("p_value_bh_pooled")
            p_pool_str = f"{p_pool_val:.4f}" if isinstance(p_pool_val, (int, float)) else str(p_pool_val)
            p_fam_val = s_data.get("p_value_bh_family")
            p_fam_str = f"{p_fam_val:.4f}" if isinstance(p_fam_val, (int, float)) else str(p_fam_val)
            dz_val = s_data.get("cohens_dz")
            dz_str = f"{dz_val:+.2f}" if isinstance(dz_val, (int, float)) else "---"
            ref_var = s_data.get("reference_variant", control_key)
            ref_note = f" (vs {ref_var.replace('Ablation_', '')})" if ref_var != control_key else ""
            sig_str = f"{s_data.get('is_statistically_significant')}/{s_data.get('is_statistically_significant_family')}{ref_note}"
            print(f"{trial:<28} | {mu_sigma:<17} | {v_str:<6} | {diff_str:<21} | {p_raw_str:<8} | {p_pool_str:<6} | {p_fam_str:<6} | {dz_str:<6} | {sig_str}")

    # ---------------------------------------------------------
    # STAGE 2: LATENT SPACE EMBEDDING RENDERER
    # ---------------------------------------------------------
    if args.skip_latents:
        print("\n[*] Skipping heavy Latent Embedding renderings as requested.")
        return

    print("\n" + "=" * 98)
    phase_scope = "ALL PHASES" if args.all_phases else "MICROTUNE ONLY (pass --all_phases for all)"
    print(f"🌌 INITIALIZING MANIFOLD PROJECTION ENGINE (FULL-TEST UNIFORM UMAP / t-SNE | {phase_scope})")
    print("=" * 98)

    configure_dark_mode()

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits_root = os.path.join("data", "splits")
    try:
        with open(os.path.join(splits_root, args.dataset, "classes.txt"), "r", encoding="utf-8") as f:
            class_names = [line.strip() for line in f if line.strip()]
            NUM_CLASSES = len(class_names)
    except FileNotFoundError:
        print(f"[-] WARNING: classes.txt not found. Cannot perform latent rendering for {args.dataset}")
        return

    if NUM_CLASSES == 0:
        print("[-] WARNING: classes.txt is empty. Skipping latent rendering.")
        return
    if class_names[0].lower() not in {"background", "bg", "unlabeled", "void", "other", "none"}:
        print(f"[!] NOTICE: Class 0 in classes.txt is '{class_names[0]}'. Verify 0-indexed alignment with mask labels.")

    eval_dataset = DownstreamSegmentationDataset(
        dataset_name=args.dataset,
        split="test",
        splits_root=splits_root,
        image_size=(args.img_height, args.img_width),
        enable_augmentation=False
    )
    eval_loader = DataLoader(eval_dataset, batch_size=4, shuffle=False, num_workers=4)

    ModelClass = getattr(models, args.model, None)
    if ModelClass is None:
        print(f"[-] CRITICAL: Architecture class '{args.model}' not found in models.py.")
        return

    weight_files = sorted(glob.glob(os.path.join(base_dir, "*", "*", "best_model.pt")))
    if not weight_files:
        print("[-] No converged 'best_model.pt' artifacts found. Pipeline may still be training.")
        return

    runs_to_process = []
    for wf in weight_files:
        run_name = os.path.basename(os.path.dirname(wf))
        parent_backbone_folder = os.path.basename(os.path.dirname(os.path.dirname(wf)))

        if not args.all_phases and not run_name.lower().endswith("_microtune"):
            continue

        if "_seed" in parent_backbone_folder and not parent_backbone_folder.endswith("_seed42"):
            continue

        match = run_folder_pattern.match(parent_backbone_folder)
        if match:
            backbone, trial_base, seed = match.groups()
            if args.ablation_backbone and trial_base != "baseline" and backbone != args.ablation_backbone:
                continue
            trial_name = f"{trial_base}_seed{seed}"
        else:
            backbone = parent_backbone_folder
            trial_base = "baseline"
            trial_name = "baseline"

        p1_weights = resolve_phase1_weights_for_run(
            model_name=args.model,
            dataset=args.dataset,
            parent_folder=parent_backbone_folder,
            backbone=backbone,
            trial_base=trial_base,
            trial_name=trial_name,
            p2_weights_path=wf
        )
        runs_to_process.append((p1_weights, wf, backbone, parent_backbone_folder, run_name))

    for p1_weights, p2_weights, backbone, folder_tag, run_name in runs_to_process:
        print(f"[*] Extracting latents for: {folder_tag}/{run_name} (Backbone: {backbone})...")

        has_p1 = bool(p1_weights and os.path.exists(p1_weights))
        has_p2 = bool(p2_weights and os.path.exists(p2_weights))

        cols = 4 if (has_p1 and has_p2) else 2
        fig, axes = plt.subplots(2, cols, figsize=(6.5 * cols, 12), facecolor="#0d1117")
        if cols == 2:
            axes = axes.reshape(2, 2)

        try:
            if has_p1:
                print("    -> Extracting Phase 1 (Foundation) manifolds (strict encoder load)...")
                raw_ckpt = torch.load(p1_weights, map_location=DEVICE, weights_only=True)
                ce_weights = raw_ckpt.get('context_encoder_state_dict', raw_ckpt) if isinstance(raw_ckpt, dict) else raw_ckpt
                model_p1 = models.instantiate_model_from_checkpoint(
                    ModelClass, NUM_CLASSES, backbone, ce_weights, DEVICE,
                    strict=True, encoder_only=True
                )

                m_f1, m_l1 = extract_modality_embeddings(model_p1, eval_loader, DEVICE, args.samples)
                s_f1, s_l1 = extract_semantic_embeddings(model_p1, eval_loader, DEVICE, args.samples)

                compute_and_plot_latents(m_f1, m_l1, "Phase 1: Modality Alignment", axes[0, 0], axes[0, 1], "modality", class_names)
                compute_and_plot_latents(s_f1, s_l1, "Phase 1: Semantic Foundation", axes[1, 0], axes[1, 1], "semantic", class_names)

            if has_p2:
                print("    -> Extracting Phase 2 (Fine-Tuned) manifolds (strict full load)...")
                p2_state_dict = torch.load(p2_weights, map_location=DEVICE, weights_only=True)
                model_p2 = models.instantiate_model_from_checkpoint(
                    ModelClass, NUM_CLASSES, backbone, p2_state_dict, DEVICE,
                    strict=True, encoder_only=False
                )

                m_f2, m_l2 = extract_modality_embeddings(model_p2, eval_loader, DEVICE, args.samples)
                s_f2, s_l2 = extract_semantic_embeddings(model_p2, eval_loader, DEVICE, args.samples)

                col_offset = 2 if (has_p1 and has_p2) else 0
                compute_and_plot_latents(m_f2, m_l2, "Phase 2: Modality Alignment", axes[0, col_offset], axes[0, col_offset + 1], "modality", class_names)
                compute_and_plot_latents(s_f2, s_l2, "Phase 2: Semantic Separation", axes[1, col_offset], axes[1, col_offset + 1], "semantic", class_names)

            plt.tight_layout(pad=2.5)
            save_path = os.path.join(vis_dir, f"manifold_progression_{folder_tag}_{run_name}.png")
            plt.savefig(save_path, dpi=200, bbox_inches='tight', facecolor="#0d1117")
            plt.close(fig)
            print(f"    -> Render saved to: {save_path}")

        except Exception as e:
            print(f"    -> [!] Extraction failed for {folder_tag}/{run_name}: {e}")
            plt.close(fig)

    print("\n[+] CVPR Evaluation Suite Completed Successfully.")


if __name__ == "__main__":
    main()