import os
import sys
import glob
import json
import argparse
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from dataset_jepa import DownstreamSegmentationDataset
from train_downstream import SegmentationGradCAM
import models


# Five core models on seed42 matching the benchmark report contrasts
DEFAULT_MODEL_SPECS = [
    ("MM-JEPA Peak\n(NoKD+NoLLRD)", "mit_b4_Ablation_NoKD_NoLLRD_seed42", "mit_b4"),
    ("ImageNet Control\n(NoJEPA)",   "mit_b4_Control_NoJEPA_ImageNet_seed42", "mit_b4"),
    ("Control Optimal\n(+KD+LLRD)",  "mit_b4_baseline_seed42", "mit_b4"),
    ("Random Init\n(Scratch)",       "mit_b4_Control_NoJEPA_RandomInit_seed42", "mit_b4"),
    ("Naive Fusion\n(5-Ch Stem)",    "mit_b4_Ablation_NaiveFusion_seed42", "mit_b4"),
]


def configure_utf8_io() -> None:
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
            except (AttributeError, ValueError, OSError):
                pass


def parse_args():
    parser = argparse.ArgumentParser(
        description="Read-Only Post-Hoc Blind Test (test.csv) Grad-CAM & Multimodal Prediction Panel Generator"
    )
    parser.add_argument("--model", type=str, default="TMLPN_Downstream_v3")
    parser.add_argument("--dataset", type=str, default="MM5")
    parser.add_argument("--img_height", type=int, default=480)
    parser.add_argument("--img_width", type=int, default=640)
    parser.add_argument("--output_dir", type=str, default="assets", help="Directory to save publication PNG panels")
    parser.add_argument(
        "--indices", nargs="+", type=int, default=None,
        help="Optional explicit test.csv sample indices (default: auto-select 4 diagnostic cases)"
    )
    return parser.parse_args()


def find_microtune_checkpoint(base_dir: str, folder_name: str) -> str:
    pattern = os.path.join(base_dir, folder_name, "*_Microtune", "best_model.pt")
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"[-] Missing converged Microtune checkpoint: {pattern}")
    return matches[-1]


def compute_image_miou(pred_mask: np.ndarray, gt_mask: np.ndarray, num_classes: int, ignore_index: int = 255) -> float:
    valid = (gt_mask != ignore_index) & (gt_mask >= 0) & (gt_mask < num_classes)
    if not np.any(valid):
        return 0.0
    p = pred_mask[valid]
    g = gt_mask[valid]
    ious = []
    for cls in np.unique(g):
        inter = np.logical_and(p == cls, g == cls).sum()
        union = np.logical_or(p == cls, g == cls).sum()
        if union > 0:
            ious.append(inter / union)
    return float(np.mean(ious)) if ious else 0.0


def build_class_colormap(num_classes: int) -> np.ndarray:
    """Deterministic RGB lookup table (0..255) with dark slate for Class 0 and bright hues for foreground."""
    rng = np.random.default_rng(42)
    lut = np.zeros((max(256, num_classes), 3), dtype=np.uint8)
    lut[0] = [22, 27, 34]  # dark background/class-0
    tab20 = (plt.get_cmap("tab20")(np.linspace(0, 1, 20))[:, :3] * 255).astype(np.uint8)
    for c in range(1, num_classes):
        if c - 1 < len(tab20):
            lut[c] = tab20[c - 1]
        else:
            lut[c] = rng.integers(80, 255, size=3, dtype=np.uint8)
    lut[255] = [0, 0, 0]
    return lut


def colorize_mask(mask: np.ndarray, lut: np.ndarray) -> np.ndarray:
    safe = np.clip(mask, 0, len(lut) - 1)
    return lut[safe]


def normalize_to_uint8(arr: np.ndarray) -> np.ndarray:
    arr = np.nan_to_num(arr.astype(np.float32), nan=0.0)
    lo, hi = np.percentile(arr, 1), np.percentile(arr, 99)
    if hi - lo < 1e-6:
        return np.zeros_like(arr, dtype=np.uint8)
    norm = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)
    return (norm * 255.0).astype(np.uint8)


def pick_dominant_foreground_class(gt_mask: np.ndarray, num_classes: int) -> int:
    fg = gt_mask[(gt_mask > 0) & (gt_mask < num_classes)]
    if fg.size == 0:
        return min(1, num_classes - 1)
    vals, counts = np.unique(fg, return_counts=True)
    return int(vals[np.argmax(counts)])


def select_diagnostic_indices(eval_dataset, loaded_models: dict, num_classes: int, device: torch.device) -> list:
    """
    Scans test.csv in read-only inference mode to auto-select 4 non-overlapping diagnostic samples:
    1. Largest (MM-JEPA Peak - ImageNet) gain
    2. Largest (MM-JEPA Peak - NaiveFusion) gain
    3. Highest foreground class diversity
    4. Hardest failure case (lowest MM-JEPA Peak mIoU with valid foreground)
    """
    print(f"[*] Scanning {len(eval_dataset)} blind test.csv samples to select 4 diagnostic cases...")
    peak_key = DEFAULT_MODEL_SPECS[0][0]
    imgnet_key = DEFAULT_MODEL_SPECS[1][0]
    naive_key = DEFAULT_MODEL_SPECS[4][0]

    records = []
    with torch.no_grad():
        for idx in range(len(eval_dataset)):
            sample = eval_dataset[idx]
            x = sample["x_full"].unsqueeze(0).to(device)
            gt = sample["seg_mask"].numpy()
            fg_classes = np.unique(gt[(gt > 0) & (gt < num_classes)])
            if len(fg_classes) == 0:
                continue

            scores = {}
            for key in (peak_key, imgnet_key, naive_key):
                logits = loaded_models[key](x)
                pred = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()
                scores[key] = compute_image_miou(pred, gt, num_classes)

            records.append({
                "idx": idx,
                "peak": scores[peak_key],
                "jepa_vs_imgnet": scores[peak_key] - scores[imgnet_key],
                "jepa_vs_naive": scores[peak_key] - scores[naive_key],
                "n_fg": len(fg_classes),
            })

    chosen = []

    def add_best(candidates, key_fn, tag):
        for r in sorted(candidates, key=key_fn, reverse=True):
            if r["idx"] not in [c[0] for c in chosen]:
                chosen.append((r["idx"], tag))
                return

    add_best(records, lambda r: r["jepa_vs_imgnet"], "Max JEPA vs. ImageNet Win")
    add_best(records, lambda r: r["jepa_vs_naive"],  "Max Isolated Stem vs. NaiveFusion Win")
    add_best(records, lambda r: (r["n_fg"], r["peak"]), "High Multi-Class Scene Complexity")
    add_best(records, lambda r: -r["peak"],          "Hardest Failure / Boundary Case")
    return chosen


def main() -> None:
    configure_utf8_io()
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base_dir = os.path.join("results", args.model, args.dataset)
    splits_root = os.path.join("data", "splits")
    os.makedirs(args.output_dir, exist_ok=True)

    with open(os.path.join(splits_root, args.dataset, "classes.txt"), "r", encoding="utf-8") as f:
        class_names = [line.strip() for line in f if line.strip()]
    num_classes = len(class_names)
    lut = build_class_colormap(num_classes)

    eval_dataset = DownstreamSegmentationDataset(
        dataset_name=args.dataset,
        split="test",
        splits_root=splits_root,
        image_size=(args.img_height, args.img_width),
        enable_augmentation=False,
    )

    ModelClass = getattr(models, args.model)
    loaded_models = {}
    for label, folder_name, backbone in DEFAULT_MODEL_SPECS:
        ckpt_path = find_microtune_checkpoint(base_dir, folder_name)
        print(f"[*] Loading {folder_name} from: {ckpt_path}")
        sd = torch.load(ckpt_path, map_location=device, weights_only=True)
        model = models.instantiate_model_from_checkpoint(
            ModelClass, num_classes, backbone, sd, device, strict=True, encoder_only=False
        )
        model.eval()
        loaded_models[label] = model

    if args.indices is not None:
        selected = [(idx, f"Selected Test Sample #{idx}") for idx in args.indices]
    else:
        selected = select_diagnostic_indices(eval_dataset, loaded_models, num_classes, device)

    print("[+] Selected blind test.csv samples:", selected)

    # Render one high-res 2-row panel per sample + a combined summary figure
    for sample_idx, case_tag in selected:
        sample = eval_dataset[sample_idx]
        x_full = sample["x_full"].unsqueeze(0).to(device)
        gt_mask = sample["seg_mask"].numpy()
        target_cls = pick_dominant_foreground_class(gt_mask, num_classes)
        target_cls_name = class_names[target_cls] if target_cls < len(class_names) else f"Class {target_cls}"

        rgb_vis = sample["x_full"][:3].numpy().transpose(1, 2, 0)
        rgb_vis = (rgb_vis - rgb_vis.min()) / (rgb_vis.max() - rgb_vis.min() + 1e-8)
        depth_vis = normalize_to_uint8(sample["x_full"][3].numpy())
        therm_vis = normalize_to_uint8(sample["x_full"][4].numpy())
        gt_rgb = colorize_mask(gt_mask, lut)

        fig, axes = plt.subplots(2, 6, figsize=(22, 7.6), facecolor="#0d1117")
        fig.suptitle(
            f"Blind Test Qualitative Audit (test.csv #{sample_idx} — {case_tag} | Grad-CAM Target: {target_cls_name})",
            color="white", fontsize=14, fontweight="bold", y=0.98
        )

        # Column 0: Multimodal Inputs & Ground Truth
        axes[0, 0].imshow(rgb_vis)
        axes[0, 0].set_title("RGB Input", color="white", fontsize=10, fontweight="bold")
        axes[1, 0].imshow(gt_rgb)
        axes[1, 0].set_title("Ground Truth Mask", color="white", fontsize=10, fontweight="bold")

        # Inset Depth & Thermal mini-bars on RGB/GT or separate? Keep clean: add Depth/Thermal as dedicated figure below
        for col_idx, (label, _, _) in enumerate(DEFAULT_MODEL_SPECS, start=1):
            model = loaded_models[label]
            cam_extractor = SegmentationGradCAM(model, model.decode_head.linear_fuse[2])
            try:
                with torch.enable_grad():
                    heatmap, logits = cam_extractor.generate_cam(x_full, target_class=target_cls)
            finally:
                cam_extractor.remove_hooks()

            pred_mask = torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()
            img_miou = compute_image_miou(pred_mask, gt_mask, num_classes)
            pred_rgb = colorize_mask(pred_mask, lut)

            hm_resized = cv2.resize(np.nan_to_num(heatmap, nan=0.0), (rgb_vis.shape[1], rgb_vis.shape[0]))
            hm_color = cv2.applyColorMap(np.uint8(255 * hm_resized), cv2.COLORMAP_JET)[:, :, ::-1] / 255.0
            overlay = np.clip(0.50 * rgb_vis + 0.50 * hm_color, 0.0, 1.0)

            axes[0, col_idx].imshow(overlay)
            axes[0, col_idx].set_title(f"Grad-CAM ({target_cls_name})", color="#c9d1d9", fontsize=9)
            
            axes[1, col_idx].imshow(pred_rgb)
            axes[1, col_idx].set_title(f"{label}\nmIoU: {img_miou:.4f}", color="white", fontsize=9.5, fontweight="bold")

        for ax in axes.ravel():
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#30363d")

        plt.tight_layout(rect=[0, 0, 1, 0.94])
        out_path = os.path.join(args.output_dir, f"qualitative_gradcam_test_sample_{sample_idx}.png")
        plt.savefig(out_path, dpi=250, facecolor="#0d1117")
        plt.close(fig)
        print(f"    -> Saved: {out_path}")

        # Also save a 1x4 Multimodal Input Strip (RGB | Depth | Thermal | GT) for clean side-by-side reference
        fig_in, ax_in = plt.subplots(1, 4, figsize=(16, 3.8), facecolor="#0d1117")
        ax_in[0].imshow(rgb_vis)
        ax_in[0].set_title("RGB", color="white", fontweight="bold")
        ax_in[1].imshow(depth_vis, cmap="viridis")
        ax_in[1].set_title("Depth (Calibrated)", color="white", fontweight="bold")
        ax_in[2].imshow(therm_vis, cmap="inferno")
        ax_in[2].set_title("Thermal (LWIR)", color="white", fontweight="bold")
        ax_in[3].imshow(gt_rgb)
        ax_in[3].set_title("Ground Truth", color="white", fontweight="bold")
        for ax in ax_in:
            ax.set_xticks([])
            ax.set_yticks([])
        plt.tight_layout()
        in_path = os.path.join(args.output_dir, f"qualitative_inputs_test_sample_{sample_idx}.png")
        plt.savefig(in_path, dpi=250, facecolor="#0d1117")
        plt.close(fig_in)

    print(f"\n[+] Post-hoc blind test Grad-CAM panels saved to: {args.output_dir}")


if __name__ == "__main__":
    main()