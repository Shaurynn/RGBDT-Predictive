import os
import glob
import json
import math
import random
import hashlib
import datetime
from typing import Optional
import cv2
import optuna
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.amp import autocast
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset_jepa import DownstreamSegmentationDataset, TTA_DownstreamSegmentationDataset, seed_worker
import models
from config_utils import parse_with_config

PHASE_SEQUENCE = ("baseline", "hpo", "hero", "microtune", "export")


def enforce_reproducibility(seed: int = 42) -> None:
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def atomic_torch_save(obj, path: str) -> None:
    """Prevents corrupted checkpoints if the process is terminated mid-write."""
    tmp_path = f"{path}.tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def atomic_json_save(obj, path: str) -> None:
    """Prevents truncated JSON metadata or caches if the process is terminated mid-write."""
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=4)
    os.replace(tmp_path, path)


def compute_file_sha256(path: str, prefix_len: int = 12) -> str:
    """Computes a deterministic SHA-256 hex prefix for manifest cache keying."""
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            hasher.update(chunk)
    return hasher.hexdigest()[:prefix_len]


def normalize_encoder_weights(value) -> Optional[str]:
    """Normalizes YAML/CLI encoder_weights values into a valid SMP weight tag or None."""
    if value is None:
        return None
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned or cleaned.lower() in {"none", "null", "random", "scratch"}:
            return None
        return cleaned
    return str(value)


def resolve_hpo_search_bounds(cfg_hpo: dict, enable_boundary_loss: bool) -> dict:
    """
    Validates and resolves HPO search bounds from config.
    Defaults match legacy v3 bounds so existing configs remain bit-for-bit reproducible.
    """
    lr_min = float(cfg_hpo['lr_min'])
    lr_max = float(cfg_hpo['lr_max'])
    wd_min = float(cfg_hpo['wd_min'])
    wd_max = float(cfg_hpo['wd_max'])
    gamma_min = float(cfg_hpo.get('gamma_min', 1.0))
    gamma_max = float(cfg_hpo.get('gamma_max', 2.5))
    dice_min = float(cfg_hpo.get('dice_weight_min', 0.5))
    dice_max = float(cfg_hpo.get('dice_weight_max', 2.0))
    bnd_min = float(cfg_hpo.get('boundary_weight_min', 0.1)) if enable_boundary_loss else 0.0
    bnd_max = float(cfg_hpo.get('boundary_weight_max', 1.0)) if enable_boundary_loss else 0.0

    for name, lo, hi in (
        ("lr", lr_min, lr_max),
        ("weight_decay", wd_min, wd_max),
        ("gamma", gamma_min, gamma_max),
        ("dice_weight", dice_min, dice_max),
        ("boundary_weight", bnd_min, bnd_max),
    ):
        if lo > hi:
            raise ValueError(f"[-] CRITICAL: Invalid HPO bounds for '{name}': min ({lo}) > max ({hi}).")

    return {
        "lr": [lr_min, lr_max],
        "weight_decay": [wd_min, wd_max],
        "gamma": [gamma_min, gamma_max],
        "dice_weight": [dice_min, dice_max],
        "boundary_weight": [bnd_min, bnd_max],
    }


def load_phase1_encoder_weights(context_encoder: nn.Module, pt_weights_path: str, device: torch.device) -> None:
    """
    Loads Phase 1 MM-JEPA context_encoder weights into Phase 2 safely:
    1. Calls nn.Module.load_state_dict directly (SMP MixVisionTransformerEncoder rejects `strict=`).
    2. Remaps unwrapped `.q.*`/`.kv.*` keys to `.q.original_layer.*`/`.kv.original_layer.*`
       when LoRA wrappers are active so attention weights are never silently left random.
    """
    raw_sd = torch.load(pt_weights_path, map_location=device, weights_only=True)
    if isinstance(raw_sd, dict) and 'context_encoder_state_dict' in raw_sd:
        raw_sd = raw_sd['context_encoder_state_dict']

    target_keys = set(context_encoder.state_dict().keys())
    remapped_sd = {}
    for k, v in raw_sd.items():
        if k in target_keys:
            remapped_sd[k] = v
            continue

        remapped_k = k
        for suffix in ('.q.weight', '.q.bias', '.kv.weight', '.kv.bias'):
            if k.endswith(suffix):
                proj, param = suffix.rsplit('.', 1)
                candidate = k[:-len(suffix)] + f"{proj}.original_layer.{param}"
                if candidate in target_keys:
                    remapped_k = candidate
                break
        remapped_sd[remapped_k] = v

    incompatible = nn.Module.load_state_dict(context_encoder, remapped_sd, strict=False)
    non_lora_missing = [k for k in incompatible.missing_keys if 'lora_' not in k]
    if non_lora_missing or incompatible.unexpected_keys:
        raise RuntimeError(
            f"[-] CRITICAL: Phase 1 -> Phase 2 encoder key mismatch! "
            f"Missing non-LoRA: {non_lora_missing[:5]} | Unexpected: {incompatible.unexpected_keys[:5]}"
        )


def build_model_kwargs(ModelClass, num_classes: int, backbone_name: str, isolated_stem: bool,
                       enable_dirac: bool, enable_scse: bool,
                       use_lora: bool, lora_r: int, lora_alpha: int,
                       encoder_weights: Optional[str] = None) -> dict:
    """Constructs architecture-valid kwargs across V1, V2, and V3 downstream classes."""
    kwargs = {
        "num_classes": num_classes,
        "backbone_name": backbone_name,
        "isolated_stem": isolated_stem,
        "encoder_weights": encoder_weights,
    }
    if ModelClass.__name__ == "TMLPN_Downstream_v3":
        kwargs.update({
            "enable_dirac": enable_dirac,
            "enable_scse": enable_scse,
            "use_lora": use_lora,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
        })
    elif ModelClass.__name__ == "TMLPN_Downstream_v2":
        kwargs.update({
            "use_lora": use_lora,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
        })
    return kwargs


# ====================================================================================
# --- LOSSES & METRICS ---
# ====================================================================================

class AlphaBalancedFocalGDLLoss(nn.Module):
    def __init__(self, num_classes: int, alpha=None, global_gdl_weights=None, gamma: float = 2.0,
                 dice_weight: float = 1.0, boundary_weight: float = 0.5, ignore_index: int = 255,
                 eps: float = 1e-6, use_batch_dynamic: bool = False):
        super().__init__()
        self.num_classes = num_classes
        self.gamma = gamma
        self.base_dice_weight = dice_weight
        self.boundary_weight = boundary_weight
        self.ignore_index = ignore_index
        self.eps = eps
        self.use_batch_dynamic = use_batch_dynamic

        if alpha is None:
            self.register_buffer('alpha', torch.ones(num_classes, dtype=torch.float32))
        else:
            alpha_t = torch.tensor(alpha, dtype=torch.float32)
            if alpha_t.size(0) != num_classes:
                alpha_t = (
                    alpha_t[:num_classes]
                    if alpha_t.size(0) > num_classes
                    else torch.cat([alpha_t, torch.ones(num_classes - alpha_t.size(0))])
                )
            self.register_buffer('alpha', alpha_t)

        if global_gdl_weights is None:
            self.register_buffer('gdl_weights', torch.ones(num_classes, dtype=torch.float32))
        else:
            gdl_t = torch.tensor(global_gdl_weights, dtype=torch.float32)
            if gdl_t.size(0) != num_classes:
                gdl_t = (
                    gdl_t[:num_classes]
                    if gdl_t.size(0) > num_classes
                    else torch.cat([gdl_t, torch.ones(num_classes - gdl_t.size(0))])
                )
            self.register_buffer('gdl_weights', gdl_t)

        sobel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]], dtype=torch.float32)
        sobel_y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]], dtype=torch.float32)
        self.register_buffer('sobel_weight_x', sobel_x.view(1, 1, 3, 3).repeat(num_classes, 1, 1, 1))
        self.register_buffer('sobel_weight_y', sobel_y.view(1, 1, 3, 3).repeat(num_classes, 1, 1, 1))

    def _compute_edge_map(self, x: torch.Tensor) -> torch.Tensor:
        grad_x = F.conv2d(x, self.sobel_weight_x, padding=1, groups=self.num_classes)
        grad_y = F.conv2d(x, self.sobel_weight_y, padding=1, groups=self.num_classes)
        return torch.sqrt(grad_x ** 2 + grad_y ** 2 + self.eps)

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        inputs = torch.clamp(inputs.float(), min=-20.0, max=20.0)

        illegal_mask = (targets < 0) | (targets >= self.num_classes)
        valid_mask = (targets != self.ignore_index) & (~illegal_mask)

        # 1. Alpha-Balanced Focal Loss averaged strictly over valid pixels
        ce_targets = targets.clone()
        ce_targets[~valid_mask] = self.ignore_index
        ce_loss = F.cross_entropy(inputs, ce_targets, reduction='none', ignore_index=self.ignore_index)

        ce_loss_safe = torch.clamp(ce_loss, min=0.0, max=50.0)
        pt = torch.exp(-ce_loss_safe)

        safe_targets = torch.clamp(targets, min=0, max=self.num_classes - 1)
        alpha_t = self.alpha[safe_targets]
        focal_map = alpha_t * ((1.0 - pt) ** self.gamma) * ce_loss

        valid_pixel_count = valid_mask.sum()
        if valid_pixel_count > 0:
            focal_loss = focal_map[valid_mask].sum() / valid_pixel_count.float()
        else:
            focal_loss = inputs.sum() * 0.0

        # 2. Generalized Dice Loss (Global Volume Anchored or Batch Dynamic)
        inputs_soft = F.softmax(inputs, dim=1)
        if valid_pixel_count == 0:
            dice_loss = inputs.sum() * 0.0
        else:
            valid_inputs_soft = inputs_soft.permute(0, 2, 3, 1)[valid_mask]
            valid_targets = safe_targets[valid_mask]
            targets_one_hot = F.one_hot(valid_targets, num_classes=self.num_classes).float()

            intersection = (valid_inputs_soft * targets_one_hot).sum(dim=0)
            ground_truth_volume = targets_one_hot.sum(dim=0)
            pred_volume = valid_inputs_soft.sum(dim=0)

            if self.use_batch_dynamic:
                present_in_batch = ground_truth_volume > 0
                w = torch.zeros_like(ground_truth_volume)
                w[present_in_batch] = 1.0 / (ground_truth_volume[present_in_batch] ** 2 + self.eps)
            else:
                w = self.gdl_weights[:self.num_classes].to(inputs.device)

            present_classes = w > 0
            if present_classes.any():
                numerator = 2.0 * (w[present_classes] * intersection[present_classes]).sum()
                denominator = (
                    w[present_classes] * (ground_truth_volume[present_classes] + pred_volume[present_classes])
                ).sum()
                dice_loss = 1.0 - (numerator / (denominator + self.eps))
            else:
                dice_loss = inputs.sum() * 0.0

        # 3. Explicit Sobel Boundary Loss strictly on eroded interior valid pixels
        if self.boundary_weight > 0 and valid_pixel_count > 0:
            targets_one_hot_spatial = (
                F.one_hot(safe_targets, num_classes=self.num_classes).permute(0, 3, 1, 2).float()
            )
            invalid_spatial = (~valid_mask).unsqueeze(1).float()
            # Dilate invalid region by 1 pixel so 3x3 Sobel never sees artificial ignore-border steps
            eroded_valid_mask = (1.0 - F.max_pool2d(invalid_spatial, kernel_size=3, stride=1, padding=1)) > 0.5

            pred_edges = self._compute_edge_map(inputs_soft)
            target_edges = self._compute_edge_map(targets_one_hot_spatial)

            # Sum edge discrepancies across classes per pixel, then average over valid interior pixels
            edge_l1_per_pixel = torch.abs(pred_edges - target_edges).sum(dim=1, keepdim=True)
            interior_count = eroded_valid_mask.sum()
            if interior_count > 0:
                boundary_loss = edge_l1_per_pixel[eroded_valid_mask].mean()
            else:
                boundary_loss = inputs.sum() * 0.0
        else:
            boundary_loss = inputs.sum() * 0.0

        return focal_loss + (self.base_dice_weight * dice_loss) + (self.boundary_weight * boundary_loss)


def feature_distillation_loss(student_features, teacher_features):
    """
    Computes scale-invariant channel-summed cosine MSE (2 - 2*cos_sim in [0, 4])
    so every hierarchical MiT stage (C=64..512) contributes equally regardless of width.
    Returns (loss_tensor, valid_stages) so callers skip KD cleanly on mismatched architectures.
    """
    if not student_features or not teacher_features:
        return torch.tensor(0.0, dtype=torch.float32), 0

    device = student_features[0].device
    loss = torch.tensor(0.0, device=device, dtype=torch.float32)
    valid_stages = 0
    for s_feat, t_feat in zip(student_features, teacher_features):
        if s_feat.shape == t_feat.shape:
            s_norm = F.normalize(s_feat.float(), dim=1, eps=1e-8)
            t_norm = F.normalize(t_feat.float(), dim=1, eps=1e-8)
            loss = loss + ((s_norm - t_norm) ** 2).sum(dim=1).mean()
            valid_stages += 1
    if valid_stages == 0:
        return loss, 0
    return loss / valid_stages, valid_stages


class IoUMetric:
    def __init__(self, num_classes: int, device: torch.device):
        self.num_classes = num_classes
        self.device = device
        self.intersections = torch.zeros(num_classes, device=device, dtype=torch.float64)
        self.unions = torch.zeros(num_classes, device=device, dtype=torch.float64)

    def update(self, logits: torch.Tensor, targets: torch.Tensor, ignore_index: int = 255) -> None:
        preds = torch.argmax(logits, dim=1)
        valid_mask = (
            (targets != ignore_index)
            & (targets >= 0) & (targets < self.num_classes)
            & (preds >= 0) & (preds < self.num_classes)
        )
        preds = preds[valid_mask]
        targets = targets[valid_mask]
        if targets.numel() == 0:
            return

        bins = targets * self.num_classes + preds
        bincount = torch.bincount(bins, minlength=self.num_classes ** 2)
        if bincount.numel() > self.num_classes ** 2:
            bincount = bincount[:self.num_classes ** 2]

        conf_matrix = bincount.reshape(self.num_classes, self.num_classes).double()
        intersection = torch.diag(conf_matrix)
        union = conf_matrix.sum(dim=1) + conf_matrix.sum(dim=0) - intersection
        self.intersections += intersection
        self.unions += union

    def get_per_class_iou(self) -> torch.Tensor:
        ious = self.intersections / torch.clamp(self.unions, min=1.0)
        ious[self.unions == 0] = 1.0
        return ious

    def get_miou(self) -> float:
        valid_classes = self.unions > 0
        if valid_classes.sum() == 0:
            return 0.0
        return self.get_per_class_iou()[valid_classes].mean().item()


def export_to_onnx(model, weights_path: str, run_dir: str, device: torch.device,
                   img_size=(480, 640), opset_version: int = 16) -> str:
    print(f"\n--- Serializing Architecture to ONNX (opset={opset_version}, size={img_size}) ---")
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    dummy_rgb = torch.randn(1, 3, img_size[0], img_size[1], device=device)
    dummy_dt = torch.rand(1, 2, img_size[0], img_size[1], device=device) * 0.9 + 0.1
    dummy_input = torch.cat([dummy_rgb, dummy_dt], dim=1)

    export_dir = os.path.join(run_dir, "deployment")
    os.makedirs(export_dir, exist_ok=True)
    onnx_path = os.path.join(export_dir, f"{model.__class__.__name__}.onnx")

    # Use legacy TorchScript ONNX exporter for opset < 18 so TensorRT/RKNN get true opset 16/17 graphs
    use_dynamo = opset_version >= 18
    export_kwargs = dict(
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=['input_5channel'],
        output_names=['output_mask'],
        dynamo=use_dynamo,
    )
    if use_dynamo:
        export_kwargs['dynamic_shapes'] = {'x_full': {0: torch.export.Dim('batch_size')}}
    else:
        export_kwargs['dynamic_axes'] = {
            'input_5channel': {0: 'batch_size'},
            'output_mask': {0: 'batch_size'},
        }

    with torch.no_grad():
        torch.onnx.export(model, (dummy_input,), onnx_path, **export_kwargs)

    print(f"[+] ONNX model exported to: {onnx_path}")
    return onnx_path


# ====================================================================================
# --- PIPELINE MANAGEMENT, OPTIMIZER, SCHEDULER & GRAD-CAM ---
# ====================================================================================

def build_llrd_optimizer(model, base_lr: float, weight_decay: float, decay_rate: float, phase: str):
    if phase != "microtune":
        trainable = [p for p in model.parameters() if p.requires_grad]
        return optim.AdamW(trainable, lr=base_lr, weight_decay=weight_decay)

    param_groups = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if 'decode_head' in name or 'lora_' in name or 'patch_embed1.proj' in name:
            lr = base_lr
        elif 'block4' in name or 'patch_embed4' in name:
            lr = base_lr * (decay_rate ** 1)
        elif 'block3' in name or 'patch_embed3' in name:
            lr = base_lr * (decay_rate ** 2)
        elif 'block2' in name or 'patch_embed2' in name:
            lr = base_lr * (decay_rate ** 3)
        elif 'block1' in name or 'patch_embed1' in name:
            lr = base_lr * (decay_rate ** 4)
        else:
            lr = base_lr * (decay_rate ** 5)

        param_groups.append({'params': [param], 'lr': lr, 'weight_decay': weight_decay})

    return optim.AdamW(param_groups)


def build_cosine_scheduler(optimizer, max_epochs: int, min_lr_ratio: float = 0.01):
    """
    Multiplicative cosine annealing scheduler that preserves exact inter-layer LLRD
    learning-rate ratios across all epochs (unlike a flat absolute eta_min floor).
    Reference: Loshchilov & Hutter, ICLR 2017; Clark et al., ICLR 2020.
    """
    total_epochs = max(1, int(max_epochs))

    def lr_lambda(epoch: int) -> float:
        progress = min(max(float(epoch) / float(total_epochs), 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def resolve_teacher_checkpoint(args, cfg, model_name: str, dataset_name: str, active_seed: int):
    """
    Resolves the converged teacher checkpoint path for Feature-Level KD.
    Fails loudly if an explicit path is supplied but missing on disk.
    """
    explicit_path = getattr(args, 'teacher_weights', None) or cfg.get('teacher_weights', None)
    if explicit_path:
        if not os.path.exists(explicit_path):
            raise FileNotFoundError(
                f"[-] CRITICAL: Explicit teacher checkpoint not found at '{explicit_path}'. "
                f"Verify `--teacher_weights` or `phase2_downstream.teacher_weights`."
            )
        return explicit_path

    teacher_bb = cfg.get('teacher_backbone', 'mit_b5')
    if cfg.get('backbone') == teacher_bb:
        return None

    search_patterns = [
        os.path.join("results", model_name, dataset_name, f"{teacher_bb}_baseline_seed{active_seed}", "*_Microtune", "best_model.pt"),
        os.path.join("results", model_name, dataset_name, f"{teacher_bb}_baseline_seed{active_seed}", "*_Hero", "best_model.pt"),
        os.path.join("results", model_name, dataset_name, f"{teacher_bb}_baseline_seed*", "*_Microtune", "best_model.pt"),
        os.path.join("results", model_name, dataset_name, teacher_bb, "*_Microtune", "best_model.pt"),
    ]
    for pattern in search_patterns:
        matches = sorted(glob.glob(pattern))
        if matches:
            return matches[-1]
    return None


def find_hpo_best_params(model_dir: str):
    """Locates the latest HPO phase's best_params.json for both Hero and Microtune phases."""
    matches = sorted(glob.glob(os.path.join(model_dir, "*_Hpo", "best_params.json")))
    return matches[-1] if matches else None


class ExperimentManager:
    def __init__(self, model_name: str, dataset: str = "MM5", backbone: str = "mit_b1", base_dir: str = "results"):
        self.model_name = model_name if isinstance(model_name, str) else model_name.__class__.__name__
        self.dataset = dataset
        self.backbone = backbone
        self.model_dir = os.path.join(base_dir, self.model_name, self.dataset, self.backbone)
        os.makedirs(self.model_dir, exist_ok=True)
        self.phase_sequence = list(PHASE_SEQUENCE)

    def _read_provenance(self, run_dir: str) -> dict:
        """Reads Phase 1 / encoder initialization provenance from a completed phase directory."""
        provenance = {
            "phase1_weights_loaded": None,
            "phase1_weights_path": None,
            "encoder_init_source": None,
        }
        for candidate_name in ("results.json", "state.json"):
            candidate_path = os.path.join(run_dir, candidate_name)
            if not os.path.exists(candidate_path):
                continue
            try:
                with open(candidate_path, "r", encoding="utf-8") as f:
                    payload = json.load(f)
            except (json.JSONDecodeError, OSError):
                continue
            for key in provenance:
                if provenance[key] is None and key in payload and payload[key] is not None:
                    provenance[key] = payload[key]
        return provenance

    def detect_state(self):
        existing_runs = sorted(glob.glob(os.path.join(self.model_dir, "*_*")))
        if not existing_runs:
            return self._create_new_run("baseline", resume_from=None)
        latest_run = existing_runs[-1]
        run_name = os.path.basename(latest_run)
        if os.path.exists(os.path.join(latest_run, "results.json")):
            current_phase = run_name.split("_")[-1].lower()
            if current_phase == self.phase_sequence[-1]:
                return None
            next_phase = self.phase_sequence[self.phase_sequence.index(current_phase) + 1]
            inherit_weights = os.path.join(latest_run, "best_model.pt")
            provenance = self._read_provenance(latest_run)
            if provenance["phase1_weights_loaded"] is None:
                # Fallback to Baseline artifact when advancing from legacy phases that lacked provenance fields
                baseline_runs = sorted(glob.glob(os.path.join(self.model_dir, "*_Baseline")))
                if baseline_runs:
                    provenance = self._read_provenance(baseline_runs[-1])
            return self._create_new_run(next_phase, resume_from=inherit_weights, provenance=provenance)
        return self._resume_run(latest_run)

    def _create_new_run(self, phase: str, resume_from, provenance: Optional[dict] = None):
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = os.path.join(self.model_dir, f"{timestamp}_{phase.capitalize()}")
        os.makedirs(run_dir)
        os.makedirs(os.path.join(run_dir, "weights"))
        os.makedirs(os.path.join(run_dir, "logs"))
        prov = provenance or {}
        state = {
            "run_dir": run_dir,
            "phase": phase,
            "is_resume": False,
            "inherit_weights": resume_from,
            "phase1_weights_loaded": prov.get("phase1_weights_loaded", None),
            "phase1_weights_path": prov.get("phase1_weights_path", None),
            "encoder_init_source": prov.get("encoder_init_source", None),
            "start_epoch": 0,
            "best_miou": -1.0,
            "best_train_loss": None,
            "best_val_loss": None,
            "patience_counter": 0
        }
        atomic_json_save(state, os.path.join(run_dir, "state.json"))
        return state

    def _resume_run(self, run_dir: str):
        with open(os.path.join(run_dir, "state.json"), 'r', encoding='utf-8') as f:
            state = json.load(f)
        state["is_resume"] = True
        return state


class SegmentationGradCAM:
    """
    True Grad-CAM hooked onto an intermediate decoder feature map (e.g., decode_head.linear_fuse[2])
    using a gated tensor-level backward hook so training batches incur zero VRAM retention or hook overhead.
    """
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._enabled = False
        self._fwd_handle = self.target_layer.register_forward_hook(self._save_activation)

    def _save_activation(self, module, inp, output):
        if not self._enabled:
            return
        if output.requires_grad:
            output.register_hook(self._save_gradient)
        self.activations = output.detach()

    def _save_gradient(self, grad):
        if self._enabled:
            self.gradients = grad.detach()

    def remove_hooks(self):
        self._fwd_handle.remove()

    def generate_cam(self, input_tensor: torch.Tensor, target_class: int):
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        self.activations = None
        self.gradients = None
        self._enabled = True

        try:
            logits = self.model(input_tensor)
            loss = logits[:, target_class, :, :].sum()
            loss.backward()

            if self.activations is None or self.gradients is None:
                raise RuntimeError("[-] Grad-CAM failed to capture activations or gradients.")

            pooled_gradients = torch.mean(self.gradients, dim=(0, 2, 3))
            weights = pooled_gradients.view(1, -1, 1, 1)
            heatmap = F.relu((self.activations * weights).sum(dim=1).squeeze(0))

            max_val = heatmap.max()
            if max_val > 0:
                heatmap = heatmap / max_val

            return heatmap.cpu().numpy(), logits.detach()
        finally:
            self._enabled = False
            self.model.zero_grad(set_to_none=True)
            self.activations = None
            self.gradients = None


def get_dynamic_class_count(data_dir: str) -> int:
    class_file = os.path.join(data_dir, "classes.txt")
    with open(class_file, "r", encoding="utf-8") as f:
        return len([line for line in f if line.strip()])


def compute_dataset_statistics(dataset_name: str, splits_root: str, img_size, num_classes: int,
                               ignore_index: int = 255):
    """
    Computes exact Median Frequency Balancing alpha and full-precision Global Volume Anchored
    GDL weights over the full deterministic (unaugmented, unshuffled) training split.
    Caches weights atomically keyed by resolution, class count, and train.csv SHA-256 hash.
    """
    train_csv_path = os.path.join(splits_root, dataset_name, "train.csv")
    manifest_hash = compute_file_sha256(train_csv_path) if os.path.exists(train_csv_path) else "nohash"
    cache_path = os.path.join(
        splits_root, dataset_name,
        f"class_loss_weights_{img_size[0]}x{img_size[1]}_c{num_classes}_{manifest_hash}.json"
    )
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            cached = json.load(f)
        if len(cached.get("alpha", [])) == num_classes and len(cached.get("gdl", [])) == num_classes:
            return cached["alpha"], cached["gdl"]

    print(f"[*] Computing full-split deterministic class statistics for {dataset_name} ({img_size}, hash={manifest_hash})...")
    stats_dataset = DownstreamSegmentationDataset(
        dataset_name=dataset_name,
        split="train",
        splits_root=splits_root,
        image_size=img_size,
        enable_augmentation=False,
        modality_dropout_prob=0.0
    )
    stats_workers = 0 if os.name == 'nt' else 4
    stats_loader_kwargs = dict(batch_size=8, shuffle=False, num_workers=stats_workers)
    if stats_workers > 0:
        stats_loader_kwargs['worker_init_fn'] = seed_worker
    stats_loader = DataLoader(stats_dataset, **stats_loader_kwargs)

    pixel_counts = torch.zeros((num_classes,), dtype=torch.float64)
    for batch in stats_loader:
        targets = batch['seg_mask']
        valid_targets = targets[(targets != ignore_index) & (targets >= 0) & (targets < num_classes)]
        if valid_targets.numel() > 0:
            counts = torch.bincount(valid_targets.flatten(), minlength=num_classes).double()
            pixel_counts += counts

    present = pixel_counts > 0
    total_valid = pixel_counts.sum().clamp(min=1.0)
    frequencies = pixel_counts / total_valid

    alpha = torch.ones((num_classes,), dtype=torch.float64)
    gdl = torch.zeros((num_classes,), dtype=torch.float64)

    if present.any():
        present_freqs = frequencies[present]
        median_freq = torch.median(present_freqs)
        alpha[present] = median_freq / present_freqs

        # Normalize GDL weights by their median across present classes (preserves exact 1/f_c^2
        # ratios in float32 without rounding non-rare classes to 0.0000)
        gdl_raw = 1.0 / (present_freqs ** 2)
        gdl_norm = gdl_raw / torch.median(gdl_raw)
        gdl[present] = torch.clamp(gdl_norm, min=1e-6, max=1e6)

    alpha_list = alpha.tolist()
    gdl_list = gdl.tolist()

    atomic_json_save({
        "manifest_hash": manifest_hash,
        "image_size": [int(img_size[0]), int(img_size[1])],
        "num_classes": int(num_classes),
        "alpha": alpha_list,
        "gdl": gdl_list,
        "pixel_counts": pixel_counts.tolist()
    }, cache_path)

    return alpha_list, gdl_list


def run_hpo_phase(run_dir: str, inherit_weights, ModelClass, model_kwargs: dict,
                  train_loader, val_loader, num_classes: int, empirical_alpha, global_gdl,
                  device: torch.device, cfg_hpo: dict, accum_steps: int = 4, active_seed: int = 42,
                  enable_boundary_loss: bool = True, gdl_type: str = 'global_anchored',
                  teacher_model=None, enable_kd: bool = False, kd_weight: float = 0.25):
    hpo_bounds = resolve_hpo_search_bounds(cfg_hpo, enable_boundary_loss=enable_boundary_loss)
    lr_min, lr_max = hpo_bounds["lr"]
    wd_min, wd_max = hpo_bounds["weight_decay"]
    gamma_min, gamma_max = hpo_bounds["gamma"]
    dice_min, dice_max = hpo_bounds["dice_weight"]
    bnd_min, bnd_max = hpo_bounds["boundary_weight"]

    print(
        f"[*] HPO Search Bounds | lr=[{lr_min:.2e}, {lr_max:.2e}] | "
        f"wd=[{wd_min:.2e}, {wd_max:.2e}] | gamma=[{gamma_min:.2f}, {gamma_max:.2f}] | "
        f"dice=[{dice_min:.2f}, {dice_max:.2f}] | boundary=[{bnd_min:.2f}, {bnd_max:.2f}]"
    )

    db_path = os.path.join(run_dir, "hpo_sweep.db")
    sampler = optuna.samplers.TPESampler(seed=active_seed)
    study = optuna.create_study(
        study_name="TMLPN_HPO_Sweep",
        storage=f"sqlite:///{db_path}",
        direction="maximize",
        sampler=sampler,
        pruner=optuna.pruners.HyperbandPruner(),
        load_if_exists=True
    )

    # Restore global checkpoint threshold across COMPLETE, PRUNED, and crashed RUNNING trials
    # strictly when best_model.pt exists on disk so resumed trials never overwrite a better model
    # or skip writing a missing checkpoint.
    best_model_path = os.path.join(run_dir, "best_model.pt")
    if os.path.exists(best_model_path):
        candidate_scores = [-1.0]
        for t in study.trials:
            if t.value is not None and math.isfinite(float(t.value)):
                candidate_scores.append(float(t.value))
            for iv in t.intermediate_values.values():
                if iv is not None and math.isfinite(float(iv)):
                    candidate_scores.append(float(iv))
        best_study_miou = [max(candidate_scores)]
    else:
        best_study_miou = [-1.0]

    use_bf16 = (device.type == 'cuda')
    hpo_epochs = int(cfg_hpo.get('epochs_per_trial', 30))

    # Avoid repeated ImageNet disk reloads across Optuna trials when inherited weights exist
    hpo_model_kwargs = dict(model_kwargs)
    if inherit_weights and os.path.exists(inherit_weights):
        hpo_model_kwargs["encoder_weights"] = None

    def objective(trial):
        model = ModelClass(**hpo_model_kwargs).to(device)
        if inherit_weights and os.path.exists(inherit_weights):
            model.load_state_dict(torch.load(inherit_weights, map_location=device, weights_only=True), strict=True)

        for name, param in model.context_encoder.named_parameters():
            param.requires_grad = ('patch_embed1.proj' in name)

        lr = lr_min if lr_min == lr_max else trial.suggest_float("lr", lr_min, lr_max, log=True)
        wd = wd_min if wd_min == wd_max else trial.suggest_float("weight_decay", wd_min, wd_max, log=True)
        gamma = gamma_min if gamma_min == gamma_max else trial.suggest_float("gamma", gamma_min, gamma_max)
        dice = dice_min if dice_min == dice_max else trial.suggest_float("dice_weight", dice_min, dice_max)
        if not enable_boundary_loss:
            boundary_weight = 0.0
        elif bnd_min == bnd_max:
            boundary_weight = bnd_min
        else:
            boundary_weight = trial.suggest_float("boundary_weight", bnd_min, bnd_max)

        optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=wd)

        criterion = AlphaBalancedFocalGDLLoss(
            num_classes=num_classes,
            alpha=empirical_alpha,
            global_gdl_weights=global_gdl if gdl_type == 'global_anchored' else None,
            gamma=gamma,
            dice_weight=dice,
            boundary_weight=boundary_weight,
            use_batch_dynamic=(gdl_type == 'batch_dynamic')
        ).to(device)

        best_trial_miou = -1.0

        for epoch in range(hpo_epochs):
            model.train()
            optimizer.zero_grad(set_to_none=True)
            for batch_idx, batch in enumerate(train_loader):
                x_full = batch['x_full'].to(device, non_blocking=True)
                seg_mask = batch['seg_mask'].to(device, non_blocking=True)

                with autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                    pred_seg, s_feats = model(x_full, return_features=True)
                    loss = criterion(pred_seg, seg_mask)

                    if enable_kd and teacher_model is not None:
                        with torch.no_grad():
                            _, t_feats = teacher_model(x_full, return_features=True)
                        loss_kd, valid_stages = feature_distillation_loss(s_feats, t_feats)
                        if valid_stages > 0:
                            loss = loss + (kd_weight * loss_kd)

                    loss = loss / accum_steps

                loss.backward()

                if (batch_idx + 1) % accum_steps == 0 or (batch_idx + 1) == len(train_loader):
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                    is_valid = all(
                        torch.isfinite(p.grad).all()
                        for p in model.parameters()
                        if p.grad is not None
                    )
                    if is_valid:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)

                del pred_seg, s_feats, loss

            model.eval()
            val_iou = IoUMetric(num_classes, device)
            with torch.no_grad():
                for batch in val_loader:
                    x_full = batch['x_full'].to(device, non_blocking=True)
                    seg_mask = batch['seg_mask'].to(device, non_blocking=True)
                    with autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                        pred_seg = model(x_full)
                    val_iou.update(pred_seg, seg_mask)

            score = val_iou.get_miou()
            if score > best_trial_miou:
                best_trial_miou = score
            if score > best_study_miou[0]:
                best_study_miou[0] = score
                atomic_torch_save(model.state_dict(), best_model_path)

            trial.report(score, epoch)
            if trial.should_prune():
                raise optuna.exceptions.TrialPruned()

        return best_trial_miou

    print("\n" + "=" * 80)
    print("📊 [MONITOR HPO] To track the Optuna sweep in real-time, run in a new terminal:")
    print(f"    optuna-dashboard sqlite:///{db_path}")
    print("=" * 80 + "\n")

    # Enforce exact trial budget across crash-resume cycles
    finished = [
        t for t in study.trials
        if t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)
    ]
    remaining_trials = max(0, int(cfg_hpo['n_trials']) - len(finished))
    if remaining_trials > 0:
        print(f"[*] Executing {remaining_trials}/{cfg_hpo['n_trials']} remaining HPO trials...")
        study.optimize(objective, n_trials=remaining_trials)
    else:
        print(f"[>>] All {cfg_hpo['n_trials']} HPO trials already completed in study DB.")

    final_completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE and t.value is not None]
    if final_completed:
        resolved_best = dict(study.best_params)
        if lr_min == lr_max:
            resolved_best["lr"] = lr_min
        if wd_min == wd_max:
            resolved_best["weight_decay"] = wd_min
        if gamma_min == gamma_max:
            resolved_best["gamma"] = gamma_min
        if dice_min == dice_max:
            resolved_best["dice_weight"] = dice_min
        if not enable_boundary_loss:
            resolved_best["boundary_weight"] = 0.0
        elif bnd_min == bnd_max:
            resolved_best["boundary_weight"] = bnd_min
        atomic_json_save(resolved_best, os.path.join(run_dir, "best_params.json"))
        return study.best_value, hpo_bounds

    atomic_json_save({}, os.path.join(run_dir, "best_params.json"))
    return max(0.0, best_study_miou[0]), hpo_bounds


# ====================================================================================
# --- MAIN DOWNSTREAM ENGINE ---
# ====================================================================================

def main():
    args, config = parse_with_config("Phase 2: Downstream Supervised Semantic Segmentation")
    cfg = config['phase2_downstream']
    img_size = (config['dataset']['image_height'], config['dataset']['image_width'])
    dataset_name = config['dataset']['name']
    trial_name = cfg.get('trial_name', 'baseline')
    active_seed = cfg.get('seed', 42)
    enforce_reproducibility(active_seed)

    model_name = getattr(args, 'model', None) or config.get('metadata', {}).get('model', 'TMLPN_Downstream_v3')
    ModelClass = getattr(models, model_name, None)
    if ModelClass is None:
        raise ValueError(f"[-] CRITICAL: Architecture class '{model_name}' not found in models.py")

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = (DEVICE.type == 'cuda')
    splits_root = os.path.join("data", "splits")
    NUM_CLASSES = get_dynamic_class_count(os.path.join(splits_root, dataset_name))

    ablation_cfg = cfg.get('ablations', {})
    enable_modality_dropout = ablation_cfg.get('enable_modality_dropout', True)
    enable_boundary_loss = ablation_cfg.get('enable_boundary_loss', True)
    modality_dropout_prob = cfg.get('modality_dropout_prob', 0.15) if enable_modality_dropout else 0.0

    gdl_type = ablation_cfg.get('gdl_type', 'global_anchored')
    enable_kd = ablation_cfg.get('enable_kd', True)
    kd_weight = float(cfg.get('kd_weight', 0.25))
    min_lr_ratio = float(cfg.get('min_lr_ratio', 0.01))
    use_lora = ablation_cfg.get('use_lora', cfg.get('use_lora', False))
    accum_steps = cfg.get('gradient_accumulation_steps', 4)
    lora_r = cfg.get('lora', {}).get('r', 8)
    lora_alpha = cfg.get('lora', {}).get('alpha', 16)
    llrd_decay = float(ablation_cfg.get('llrd_decay', cfg.get('llrd_decay', 0.85)))
    encoder_weights_cfg = normalize_encoder_weights(
        ablation_cfg.get('encoder_weights', cfg.get('encoder_weights', None))
    )

    high_capacity_backbones = {'mit_b3', 'mit_b4', 'mit_b5'}
    if use_lora and ablation_cfg.get('dynamic_lora_rank', False) and cfg['backbone'] in high_capacity_backbones:
        print(f"[*] Dynamic LoRA Active: Scaling down adapter capacity for {cfg['backbone']}")
        lora_r = max(4, lora_r // 2)
        lora_alpha = max(8, lora_alpha // 2)

    # Gate adaptive_llrd_decay on llrd_decay < 1.0 so flat-LR ablations (NoLLRD/Vanilla_V1) are preserved
    if llrd_decay < 1.0 and ablation_cfg.get('adaptive_llrd_decay', False) and cfg['backbone'] in high_capacity_backbones:
        print(f"[*] Adaptive LLRD Active: Enforcing steeper gradient decay for {cfg['backbone']} (0.75)")
        llrd_decay = 0.75

    isolated_backbone = f"{cfg['backbone']}_{trial_name}" if trial_name != "baseline" else cfg['backbone']
    manager = ExperimentManager(model_name=ModelClass.__name__, dataset=dataset_name, backbone=isolated_backbone)
    state = manager.detect_state()
    if state is None:
        return
    run_dir, phase = state["run_dir"], state["phase"]
    checkpoint_path = os.path.join(run_dir, "checkpoint.pt")

    # Resolve Phase 1 JEPA encoder checkpoint before instantiating the model so we only load
    # external pretrained encoder weights (e.g., ImageNet) when starting a fresh Baseline without JEPA weights.
    pt_weights = None
    if phase == "baseline" and not os.path.exists(checkpoint_path):
        candidate_pt = os.path.join("weights", ModelClass.__name__, dataset_name, trial_name, f"jepa_context_encoder_{cfg['backbone']}.pt")
        if not os.path.exists(candidate_pt) and trial_name.startswith(("baseline", "Control_Optimal")):
            fallback_pt = os.path.join("weights", ModelClass.__name__, dataset_name, f"baseline_seed{active_seed}", f"jepa_context_encoder_{cfg['backbone']}.pt")
            if os.path.exists(fallback_pt):
                candidate_pt = fallback_pt
        pt_weights = candidate_pt

    load_external_encoder_weights = (
        encoder_weights_cfg
        if (phase == "baseline" and not os.path.exists(checkpoint_path) and not (pt_weights and os.path.exists(pt_weights)))
        else None
    )

    model_kwargs = build_model_kwargs(
        ModelClass=ModelClass,
        num_classes=NUM_CLASSES,
        backbone_name=cfg['backbone'],
        isolated_stem=ablation_cfg.get('enable_modality_isolation', True),
        enable_dirac=ablation_cfg.get('enable_dirac', True),
        enable_scse=ablation_cfg.get('enable_scse', True),
        use_lora=use_lora,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        encoder_weights=load_external_encoder_weights
    )

    model = ModelClass(**model_kwargs).to(DEVICE)

    # Fast-path export phase without spinning up training DataLoaders or dataset statistics
    if phase == "export":
        onnx_opset = int(cfg.get('onnx_opset', 16))
        export_to_onnx(model, state["inherit_weights"], run_dir, DEVICE, img_size=img_size, opset_version=onnx_opset)
        atomic_json_save({
            "phase": phase,
            "onnx_opset": onnx_opset,
            "phase1_weights_loaded": state.get("phase1_weights_loaded", None),
            "phase1_weights_path": state.get("phase1_weights_path", None),
            "encoder_init_source": state.get("encoder_init_source", None),
        }, os.path.join(run_dir, "results.json"))
        return

    # Deterministic full-split class statistics (never perturbs train_loader RNG)
    empirical_alpha, global_gdl = compute_dataset_statistics(dataset_name, splits_root, img_size, NUM_CLASSES)

    train_dataset = DownstreamSegmentationDataset(
        dataset_name=dataset_name,
        split="train",
        splits_root=splits_root,
        image_size=img_size,
        modality_dropout_prob=modality_dropout_prob
    )
    val_dataset = DownstreamSegmentationDataset(
        dataset_name=dataset_name,
        split="val",
        splits_root=splits_root,
        image_size=img_size,
        enable_augmentation=False
    )

    dl_generator = torch.Generator()
    dl_generator.manual_seed(active_seed)

    # Prevent Windows spawn/teardown churn: keep persistent workers on train_loader
    # and run small val/test splits in the main process (num_workers=0 on Windows).
    default_train_workers = 2 if os.name == 'nt' else 4
    default_eval_workers = 0 if os.name == 'nt' else 4
    train_num_workers = int(cfg.get('num_workers', default_train_workers))
    eval_num_workers = int(cfg.get('eval_num_workers', default_eval_workers))
    use_persistent_train = train_num_workers > 0
    use_persistent_eval = eval_num_workers > 0

    print(
        f"[*] DataLoader Config | Train workers: {train_num_workers} "
        f"(persistent={use_persistent_train}) | Eval/Test workers: {eval_num_workers} "
        f"(persistent={use_persistent_eval})"
    )

    train_dl_kwargs = dict(
        batch_size=cfg['batch_size'],
        shuffle=True,
        num_workers=train_num_workers,
        pin_memory=(DEVICE.type == 'cuda'),
        worker_init_fn=seed_worker,
        generator=dl_generator,
    )
    if use_persistent_train:
        train_dl_kwargs['persistent_workers'] = True
        train_dl_kwargs['prefetch_factor'] = 2
    train_loader = DataLoader(train_dataset, **train_dl_kwargs)

    val_dl_kwargs = dict(
        batch_size=cfg['batch_size'],
        shuffle=False,
        num_workers=eval_num_workers,
        pin_memory=(DEVICE.type == 'cuda'),
    )
    if use_persistent_eval:
        val_dl_kwargs['worker_init_fn'] = seed_worker
        val_dl_kwargs['persistent_workers'] = True
        val_dl_kwargs['prefetch_factor'] = 2
    val_loader = DataLoader(val_dataset, **val_dl_kwargs)

    # Reconstruct Teacher strictly from its own checkpoint topology (never student ablation kwargs)
    teacher_bb = cfg.get('teacher_backbone', 'mit_b5')
    teacher_model = None
    teacher_ckpt_path = resolve_teacher_checkpoint(args, cfg, model_name, dataset_name, active_seed) if enable_kd else None
    if enable_kd and teacher_ckpt_path and os.path.exists(teacher_ckpt_path):
        print(f"[*] Initializing Feature-Level KD Teacher ({teacher_bb}, w={kd_weight}) from: {teacher_ckpt_path}")
        t_state_dict = torch.load(teacher_ckpt_path, map_location=DEVICE, weights_only=True)
        teacher_model = models.instantiate_model_from_checkpoint(
            ModelClass=ModelClass,
            num_classes=NUM_CLASSES,
            backbone=teacher_bb,
            state_dict=t_state_dict,
            device=DEVICE,
            strict=True
        )
        teacher_model.eval()
        for p in teacher_model.parameters():
            p.requires_grad = False
    elif enable_kd and cfg.get('backbone') != teacher_bb:
        print(
            f"[!] WARNING: enable_kd=True for student '{cfg['backbone']}', but no teacher checkpoint "
            f"was found for '{teacher_bb}'. Proceeding without Feature-Level KD."
        )

    kd_active = bool(enable_kd and teacher_model is not None)

    patience_cfg = cfg.get('early_stopping_patience', {'default': 20})
    if isinstance(patience_cfg, dict):
        early_stop_patience = int(patience_cfg.get(phase, patience_cfg.get('default', 20)))
    else:
        early_stop_patience = int(patience_cfg)

    # Gate Phase 1 encoder loading on checkpoint.pt absence so Epoch-1 crashes still inherit JEPA weights.
    if phase == "baseline" and not os.path.exists(checkpoint_path):
        if pt_weights and os.path.exists(pt_weights):
            print(f"[*] Injecting Phase 1 MM-JEPA Foundation Weights: {pt_weights}")
            load_phase1_encoder_weights(model.context_encoder, pt_weights, DEVICE)
            state["phase1_weights_loaded"] = True
            state["phase1_weights_path"] = pt_weights
            state["encoder_init_source"] = "phase1_jepa"
        elif load_external_encoder_weights:
            print(
                f"[*] Phase 1 JEPA weights absent at {pt_weights}. "
                f"Initialized '{cfg['backbone']}' encoder from pretrained '{load_external_encoder_weights}' weights "
                f"(with freshly initialized physical stem and decoder)."
            )
            state["phase1_weights_loaded"] = False
            state["phase1_weights_path"] = None
            state["encoder_init_source"] = f"pretrained_{load_external_encoder_weights}"
        else:
            print(
                f"[!] WARNING: Phase 1 encoder weights not found at {pt_weights} and encoder_weights=None. "
                f"Training from random initialization!"
            )
            state["phase1_weights_loaded"] = False
            state["phase1_weights_path"] = None
            state["encoder_init_source"] = "random_init"
        atomic_json_save(state, os.path.join(run_dir, "state.json"))

    if phase in ["baseline", "hpo", "hero"]:
        print(f"[*] Enforcing frozen foundation (with trainable Modality-Isolated Stem) for phase: {phase}")
        for name, param in model.context_encoder.named_parameters():
            param.requires_grad = ('patch_embed1.proj' in name)

    if phase == "hpo":
        score, hpo_bounds = run_hpo_phase(
            run_dir=run_dir,
            inherit_weights=state["inherit_weights"],
            ModelClass=ModelClass,
            model_kwargs=model_kwargs,
            train_loader=train_loader,
            val_loader=val_loader,
            num_classes=NUM_CLASSES,
            empirical_alpha=empirical_alpha,
            global_gdl=global_gdl,
            device=DEVICE,
            cfg_hpo=cfg['hpo'],
            accum_steps=accum_steps,
            active_seed=active_seed,
            enable_boundary_loss=enable_boundary_loss,
            gdl_type=gdl_type,
            teacher_model=teacher_model,
            enable_kd=enable_kd,
            kd_weight=kd_weight
        )
        atomic_json_save({
            "phase": phase,
            "best_mIoU": score,
            "val_mIoU_checkpoint": score,
            "hpo_search_bounds": hpo_bounds,
            "phase1_weights_loaded": state.get("phase1_weights_loaded", None),
            "phase1_weights_path": state.get("phase1_weights_path", None),
            "encoder_init_source": state.get("encoder_init_source", None),
            "kd_active": kd_active,
            "teacher_checkpoint": teacher_ckpt_path if kd_active else None
        }, os.path.join(run_dir, "results.json"))
        return

    MAX_EPOCHS = int(cfg['epochs'].get(phase, cfg['epochs']['default']))
    lr = float(cfg['learning_rates'].get(phase, cfg['learning_rates']['default']))
    weight_decay = float(cfg.get('optimizer', {}).get('weight_decay', 1e-4))
    gamma, dice_weight = 2.0, 1.0
    boundary_weight = 0.5 if enable_boundary_loss else 0.0

    if phase in ["hero", "microtune"]:
        hpo_params_path = find_hpo_best_params(manager.model_dir)
        if hpo_params_path and os.path.exists(hpo_params_path):
            print(f"[*] Loading HPO optimal hyperparameters from: {hpo_params_path}")
            with open(hpo_params_path, 'r', encoding='utf-8') as f:
                best_params = json.load(f)
            lr = float(best_params.get("lr", lr))
            weight_decay = float(best_params.get("weight_decay", weight_decay))
            gamma = float(best_params.get("gamma", gamma))
            dice_weight = float(best_params.get("dice_weight", dice_weight))
            boundary_weight = float(best_params.get("boundary_weight", boundary_weight)) if enable_boundary_loss else 0.0
            if phase == "microtune":
                lr = float(cfg['learning_rates'].get('microtune', 1e-5))

        if not os.path.exists(checkpoint_path):
            inherit_path = state.get("inherit_weights")
            if inherit_path and os.path.exists(inherit_path):
                print(f"[*] Inheriting converged weights from previous phase: {inherit_path}")
                model.load_state_dict(torch.load(inherit_path, map_location=DEVICE, weights_only=True), strict=True)
            else:
                print(f"[!] WARNING: Inherited weights missing at '{inherit_path}' for phase '{phase}'. Proceeding from uninitialized weights!")

    if phase == "microtune":
        print("\n[*] Initializing Microtune Phase")
        if use_lora:
            llrd_desc = f"LLRD={llrd_decay}" if llrd_decay < 1.0 else "flat LR (LLRD disabled)"
            print(f"[*] LoRA Active (r={lora_r}, alpha={lora_alpha}, {llrd_desc}): Tuning Decoder, Modality-Isolated Stem, and Low-Rank matrices.")
            for name, param in model.named_parameters():
                param.requires_grad = ('lora_' in name or 'decode_head' in name or 'patch_embed1.proj' in name)
        else:
            if llrd_decay < 1.0:
                print(f"[*] LoRA Inactive: Full backbone unfreezing with Layer-Wise Learning Rate Decay (LLRD={llrd_decay}).")
            else:
                print(f"[*] LoRA Inactive: Full backbone unfreezing with uniform learning rate (LLRD disabled, decay={llrd_decay}).")
            for param in model.parameters():
                param.requires_grad = True

    optimizer = build_llrd_optimizer(model, lr, weight_decay, llrd_decay, phase)
    scheduler = build_cosine_scheduler(optimizer, max_epochs=MAX_EPOCHS, min_lr_ratio=min_lr_ratio)

    criterion = AlphaBalancedFocalGDLLoss(
        num_classes=NUM_CLASSES,
        alpha=empirical_alpha,
        global_gdl_weights=global_gdl if gdl_type == 'global_anchored' else None,
        gamma=gamma,
        dice_weight=dice_weight,
        boundary_weight=boundary_weight,
        use_batch_dynamic=(gdl_type == 'batch_dynamic')
    ).to(DEVICE)

    active_hparams = {
        **ablation_cfg,
        "lr": lr,
        "min_lr_ratio": min_lr_ratio,
        "weight_decay": weight_decay,
        "gamma": gamma,
        "dice_weight": dice_weight,
        "boundary_weight": boundary_weight,
        "kd_weight": kd_weight,
        "kd_active": kd_active,
        "batch_size": cfg['batch_size'],
        "use_lora": use_lora,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "llrd_decay": llrd_decay,
        "encoder_weights": encoder_weights_cfg,
        "encoder_init_source": state.get("encoder_init_source", None),
        "modality_dropout_prob": modality_dropout_prob,
        "teacher_checkpoint": teacher_ckpt_path if kd_active else None,
    }
    state["hyperparameters"] = active_hparams

    writer = SummaryWriter(log_dir=os.path.join(run_dir, "logs"))
    writer.add_text("Configuration/Hyperparameters", json.dumps(active_hparams, indent=4), 0)

    print("\n" + "=" * 80)
    print(f"📈 [MONITOR CURRENT PHASE] tensorboard --logdir {os.path.join(run_dir, 'logs')}")
    print(f"🌐 [MONITOR FULL PIPELINE] tensorboard --logdir {os.path.dirname(os.path.dirname(run_dir))}")
    print("=" * 80 + "\n")

    # Hook post-ReLU fused feature layer for genuine Grad-CAM (gated off during training)
    cam_extractor = SegmentationGradCAM(model, model.decode_head.linear_fuse[2])

    start_epoch = 0
    patience_counter = int(state.get("patience_counter", 0))

    if state["is_resume"] and os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        try:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        except ValueError:
            pass
        start_epoch = int(checkpoint['epoch'])
        if 'scheduler_state_dict' in checkpoint:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        else:
            for _ in range(start_epoch):
                scheduler.step()
        state["best_miou"] = float(checkpoint['best_miou'])
        state["best_train_loss"] = checkpoint.get('best_train_loss', state.get("best_train_loss"))
        state["best_val_loss"] = checkpoint.get('best_val_loss', state.get("best_val_loss"))
        patience_counter = int(checkpoint.get('patience_counter', 0))

    avg_train_loss = 0.0
    avg_val_loss = 0.0

    for epoch in range(start_epoch, MAX_EPOCHS):
        model.train()
        train_loss_sum = 0.0
        train_seg_sum = 0.0
        train_kd_sum = 0.0
        kd_steps = 0

        optimizer.zero_grad(set_to_none=True)
        loop = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{MAX_EPOCHS} [{phase}]")

        for batch_idx, batch in enumerate(loop):
            x_full = batch['x_full'].to(DEVICE, non_blocking=True)
            seg_mask = batch['seg_mask'].to(DEVICE, non_blocking=True)

            with autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                pred_seg, s_feats = model(x_full, return_features=True)
                loss_seg = criterion(pred_seg, seg_mask)
                loss = loss_seg

                if kd_active:
                    with torch.no_grad():
                        _, t_feats = teacher_model(x_full, return_features=True)
                    loss_kd, valid_stages = feature_distillation_loss(s_feats, t_feats)
                    if valid_stages > 0:
                        loss = loss_seg + (kd_weight * loss_kd)
                        train_kd_sum += loss_kd.item()
                        kd_steps += 1

                scaled_loss = loss / accum_steps

            scaled_loss.backward()

            if (batch_idx + 1) % accum_steps == 0 or (batch_idx + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                is_valid_gradients = all(
                    torch.isfinite(p.grad).all()
                    for p in model.parameters()
                    if p.grad is not None
                )
                if is_valid_gradients:
                    optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            step_loss_val = loss.item()
            train_loss_sum += step_loss_val
            train_seg_sum += loss_seg.item()
            del pred_seg, s_feats, loss_seg, loss, scaled_loss
            loop.set_postfix(
                loss=f"{step_loss_val:.4f}",
                lr=f"{optimizer.param_groups[0]['lr']:.2e}"
            )

        current_base_lr = optimizer.param_groups[0]['lr']
        scheduler.step()

        n_train_batches = max(1, len(train_loader))
        avg_train_loss = train_loss_sum / n_train_batches
        avg_seg_loss = train_seg_sum / n_train_batches
        writer.add_scalar("Loss/Train", avg_train_loss, epoch)
        writer.add_scalar("Loss/Train_Seg", avg_seg_loss, epoch)
        writer.add_scalar("LR/Base", current_base_lr, epoch)
        if kd_steps > 0:
            writer.add_scalar("Loss/Train_KD", train_kd_sum / kd_steps, epoch)

        model.eval()
        val_loss_sum = 0.0
        val_iou = IoUMetric(NUM_CLASSES, DEVICE)
        logged_image = False

        with torch.no_grad():
            for batch in val_loader:
                x_full = batch['x_full'].to(DEVICE, non_blocking=True)
                seg_mask = batch['seg_mask'].to(DEVICE, non_blocking=True)

                with autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                    pred_seg = model(x_full)
                    loss = criterion(pred_seg, seg_mask)
                    val_loss_sum += loss.item()
                val_iou.update(pred_seg, seg_mask)

                if not logged_image and epoch % 5 == 0:
                    sample_mask = seg_mask[0]
                    fg_classes = sample_mask[(sample_mask > 0) & (sample_mask < NUM_CLASSES)]
                    target_cls = int(fg_classes[0].item()) if fg_classes.numel() > 0 else min(1, NUM_CLASSES - 1)

                    with torch.enable_grad():
                        heatmap, _ = cam_extractor.generate_cam(x_full[0:1], target_class=target_cls)

                    rgb_vis = x_full[0, :3].cpu().numpy().transpose(1, 2, 0)
                    rgb_vis = (rgb_vis - rgb_vis.min()) / (rgb_vis.max() - rgb_vis.min() + 1e-8)
                    heatmap_resized = cv2.resize(heatmap, (rgb_vis.shape[1], rgb_vis.shape[0]))
                    heatmap_resized = np.nan_to_num(heatmap_resized, nan=0.0)
                    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
                    heatmap_color = (np.float32(heatmap_color) / 255.0)[:, :, ::-1]
                    overlay = 0.5 * rgb_vis + 0.5 * heatmap_color
                    writer.add_image("Explainability/GradCAM_Defect_Focus", overlay.transpose(2, 0, 1), epoch)
                    logged_image = True

        avg_val_loss = val_loss_sum / max(1, len(val_loader))
        avg_val_miou = val_iou.get_miou()
        writer.add_scalar("Loss/Validation", avg_val_loss, epoch)
        writer.add_scalar("Metrics/mIoU_Validation", avg_val_miou, epoch)

        if avg_val_miou > state.get("best_miou", -1.0):
            state["best_miou"] = avg_val_miou
            state["best_train_loss"] = avg_train_loss
            state["best_val_loss"] = avg_val_loss
            patience_counter = 0
            atomic_torch_save(model.state_dict(), os.path.join(run_dir, "best_model.pt"))
        else:
            patience_counter += 1

        state["patience_counter"] = patience_counter

        atomic_torch_save({
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'best_miou': state["best_miou"],
            'best_train_loss': state["best_train_loss"],
            'best_val_loss': state["best_val_loss"],
            'patience_counter': patience_counter
        }, checkpoint_path)

        atomic_json_save(state, os.path.join(run_dir, "state.json"))

        if patience_counter >= early_stop_patience:
            print(f"\n[*] Active Early Stopping Triggered at Epoch {epoch + 1} (Best Val mIoU: {state['best_miou']:.4f}).")
            break

    cam_extractor.remove_hooks()
    writer.close()

    best_train_loss = state["best_train_loss"] if state.get("best_train_loss") is not None else avg_train_loss
    best_val_loss = state["best_val_loss"] if state.get("best_val_loss") is not None else avg_val_loss

    results_payload = {
        "phase": phase,
        "hyperparameters": active_hparams,
        "phase1_weights_loaded": state.get("phase1_weights_loaded", None),
        "phase1_weights_path": state.get("phase1_weights_path", None),
        "encoder_init_source": state.get("encoder_init_source", None),
        "kd_active": kd_active,
        "teacher_checkpoint": teacher_ckpt_path if kd_active else None,
        "val_mIoU_checkpoint": state.get("best_miou", 0.0),
        "best_mIoU": state.get("best_miou", 0.0),
        "final_train_loss": best_train_loss,
        "final_val_loss": best_val_loss,
        "last_epoch_train_loss": avg_train_loss,
        "last_epoch_val_loss": avg_val_loss,
    }

    # Preserve blind test-set isolation: evaluate test.csv strictly at the final converged Microtune phase
    if phase == "microtune":
        print("\n[*] Microtune complete. Loading best validation checkpoint for Blind Test Set TTA Evaluation...")
        best_model_path = os.path.join(run_dir, "best_model.pt")
        if os.path.exists(best_model_path):
            model.load_state_dict(torch.load(best_model_path, map_location=DEVICE, weights_only=True), strict=True)

        test_dataset_tta = TTA_DownstreamSegmentationDataset(
            dataset_name=dataset_name,
            split="test",
            splits_root=splits_root,
            image_size=img_size
        )
        test_dl_kwargs = dict(
            batch_size=1,
            shuffle=False,
            num_workers=eval_num_workers,
            pin_memory=(DEVICE.type == 'cuda'),
        )
        if eval_num_workers > 0:
            test_dl_kwargs['worker_init_fn'] = seed_worker
        test_loader_tta = DataLoader(test_dataset_tta, **test_dl_kwargs)

        model.eval()
        base_test_iou = IoUMetric(NUM_CLASSES, DEVICE)
        tta_test_iou = IoUMetric(NUM_CLASSES, DEVICE)

        with torch.no_grad():
            for batch in tqdm(test_loader_tta, desc="Evaluating Blind Test TTA Multi-Views"):
                x_tta_batch = batch['x_tta_batch'].to(DEVICE, non_blocking=True)
                seg_mask = batch['seg_mask'].to(DEVICE, non_blocking=True)

                x_base = x_tta_batch[:, 0]
                x_hflip = x_tta_batch[:, 1]

                with autocast('cuda', dtype=torch.bfloat16, enabled=use_bf16):
                    pred_base = model(x_base)
                    pred_hflip = model(x_hflip)

                pred_hflip_inv = torch.flip(pred_hflip, dims=[3])
                pred_tta = (pred_base + pred_hflip_inv) / 2.0

                base_test_iou.update(pred_base, seg_mask)
                tta_test_iou.update(pred_tta, seg_mask)

        final_base_miou = base_test_iou.get_miou()
        final_tta_miou = tta_test_iou.get_miou()
        print(f"[*] Blind Test Base mIoU: {final_base_miou:.4f} | Blind Test TTA mIoU: {final_tta_miou:.4f}")

        results_payload.update({
            "best_mIoU": final_tta_miou,
            "test_tta_mIoU": final_tta_miou,
            "base_test_mIoU": final_base_miou,
        })

    atomic_json_save(results_payload, os.path.join(run_dir, "results.json"))


if __name__ == '__main__':
    main()