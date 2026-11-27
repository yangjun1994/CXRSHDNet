import numpy as np
import os, datetime, argparse, torch, random
import pandas as pd
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader  # [ADD] independent segmentation loader
from torch.optim.lr_scheduler import ReduceLROnPlateau
import torch.nn as nn
import torch.nn.functional as F  # [ADD] segmentation resize / Dice
import contextlib
from timm.scheduler import CosineLRScheduler
import torch
from mydataset import asdDatasetCached
from model.net import (Effnet, ResNet, DenseNet, SwinTransformer, convnext, ViTMultiHead, build_model,)
from metrics import print_metrics_multilabel, print_metrics_binary
from data_utils import make_transforms, split_dataset, make_loaders, make_extra_loaders
from ckpt import save_checkpoint, resume_model, MultiLabelFocalLoss

# ============================================================
# ===== [ADD] threshold analysis
# ============================================================
from sklearn.metrics import (roc_curve, confusion_matrix, f1_score,)
# ============================================================

@torch.no_grad()
def _concat_or_empty(buf):
    return np.concatenate(buf) if len(buf) else np.array([])

# ============================================================
# ===== [ADD] 根据目标 sensitivity 输出对应 threshold
# ============================================================
def analyze_binary_thresholds(name, y_true, y_pred, target_sensitivities=(0.75, 0.80, 0.85, 0.90, 0.95),):
    """
    Binary threshold analysis.
    主要输出：
    1. 达到指定 sensitivity 时对应的最高 threshold
    2. Youden index 最优 threshold
    3. 固定 threshold=0.50 的结果
    注意：
    - threshold 应该仅根据 validation set 决定
    - 不应该根据 prospective internal / external test set 调 threshold
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.ndim == 2:
        if y_true.shape[1] == 1:
            y_true_bin = y_true.reshape(-1).astype(int)
        else:
            y_true_bin = np.argmax(y_true, axis=1).astype(int)
    elif y_true.ndim == 1:
        y_true_bin = y_true.astype(int)
    else:
        raise ValueError(f"{name}: unsupported y_true shape = {y_true.shape}")

    if y_pred.ndim != 2 or y_pred.shape[1] != 2:
        raise ValueError(f"{name}: y_pred should be [N, 2], " f"but got {y_pred.shape}")
    if len(y_true_bin) != len(y_pred):
        raise ValueError(f"{name}: y_true length={len(y_true_bin)} " f"!= y_pred length={len(y_pred)}")
    if len(np.unique(y_true_bin)) < 2:
        print(f"[WARN] {name}: only one class present, " f"skip threshold analysis.")
        return {}

    y_score = y_pred[:, 1].astype(float)
    fpr, tpr, thresholds = roc_curve(y_true_bin, y_score)

    valid = np.isfinite(thresholds)
    fpr_valid = fpr[valid]
    tpr_valid = tpr[valid]
    thresholds_valid = thresholds[valid]

    def metrics_at_threshold(th):
        pred_bin = (y_score >= float(th)).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true_bin, pred_bin, labels=[0, 1]).ravel()
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else np.nan
        specificity = tn / (tn + fp) if (tn + fp) > 0 else np.nan
        ppv = tp / (tp + fp) if (tp + fp) > 0 else np.nan
        npv = tn / (tn + fn) if (tn + fn) > 0 else np.nan
        f1 = f1_score(y_true_bin, pred_bin, zero_division=0)
        pred_positive_rate = (tp + fp) / len(y_true_bin) if len(y_true_bin) > 0 else np.nan
        return {
            "threshold": float(th),
            "sensitivity": sensitivity,
            "specificity": specificity,
            "ppv": ppv,
            "npv": npv,
            "f1": f1,
            "pred_positive_rate": pred_positive_rate,
            "tp": int(tp),
            "fp": int(fp),
            "fn": int(fn),
            "tn": int(tn),
        }

    results = {}

    print("\n")
    print("=" * 125)
    print(f"[Threshold Analysis - {name}]")
    print("=" * 125)
    print(
        f"{'Method':<25}" f"{'Threshold':<12}" f"{'Sens':<10}" f"{'Spec':<10}"
        f"{'PPV':<10}" f"{'NPV':<10}" f"{'F1':<10}" f"{'Pred+%':<10}"
        f"{'TP':<8}" f"{'FP':<8}" f"{'FN':<8}" f"{'TN':<8}"
    )
    print("-" * 125)

    for target_sens in target_sensitivities:
        candidate_idx = np.where(tpr_valid >= float(target_sens))[0]

        if len(candidate_idx) == 0:
            print(f"{'Sens >= ' + str(target_sens):<25}" f"{'NA':<12}")
            continue

        candidate_thresholds = thresholds_valid[candidate_idx]
        best_idx = candidate_idx[np.argmax(candidate_thresholds)]
        selected_threshold = float(thresholds_valid[best_idx])
        m = metrics_at_threshold(selected_threshold)
        results[f"sensitivity_{target_sens:.2f}"] = m

        print(
            f"{'Sens >= ' + format(target_sens, '.2f'):<25}"
            f"{m['threshold']:<12.4f}" f"{m['sensitivity']:<10.4f}"
            f"{m['specificity']:<10.4f}" f"{m['ppv']:<10.4f}"
            f"{m['npv']:<10.4f}" f"{m['f1']:<10.4f}"
            f"{m['pred_positive_rate'] * 100:<10.1f}"
            f"{m['tp']:<8}" f"{m['fp']:<8}" f"{m['fn']:<8}" f"{m['tn']:<8}"
        )

    youden = tpr_valid - fpr_valid
    youden_idx = int(np.argmax(youden))
    youden_threshold = float(thresholds_valid[youden_idx])
    m_youden = metrics_at_threshold(youden_threshold)
    results["youden"] = m_youden

    print(
        f"{'Youden index':<25}"
        f"{m_youden['threshold']:<12.4f}" f"{m_youden['sensitivity']:<10.4f}"
        f"{m_youden['specificity']:<10.4f}" f"{m_youden['ppv']:<10.4f}"
        f"{m_youden['npv']:<10.4f}" f"{m_youden['f1']:<10.4f}"
        f"{m_youden['pred_positive_rate'] * 100:<10.1f}"
        f"{m_youden['tp']:<8}" f"{m_youden['fp']:<8}"
        f"{m_youden['fn']:<8}" f"{m_youden['tn']:<8}"
    )

    m_fixed = metrics_at_threshold(0.50)
    results["fixed_0.50"] = m_fixed

    print(
        f"{'Fixed 0.50':<25}"
        f"{m_fixed['threshold']:<12.4f}" f"{m_fixed['sensitivity']:<10.4f}"
        f"{m_fixed['specificity']:<10.4f}" f"{m_fixed['ppv']:<10.4f}"
        f"{m_fixed['npv']:<10.4f}" f"{m_fixed['f1']:<10.4f}"
        f"{m_fixed['pred_positive_rate'] * 100:<10.1f}"
        f"{m_fixed['tp']:<8}" f"{m_fixed['fp']:<8}"
        f"{m_fixed['fn']:<8}" f"{m_fixed['tn']:<8}"
    )

    print("=" * 125)
    print()
    return results


# ============================================================
# ===== [ADD] independent segmentation data / loss / metrics
# ============================================================
'''
def filter_seg_labeled_df(df, seg_dir, suffix=".pt"):
    """Only keep cases with a segmentation mask."""
    df = df.copy().reset_index(drop=True)
    keep = []
    for i in range(len(df)):
        image_id = str(df.loc[i, "imageid"])
        keep.append(os.path.exists(os.path.join(seg_dir, f"{image_id}{suffix}")))
    out = df[keep].reset_index(drop=True)
    print(f"[Seg Filter] mask-labeled samples: {len(out)} / {len(df)}")
    return out
'''
def filter_seg_labeled_df(df, seg_dir, suffix=".pt"):
    df = df.copy().reset_index(drop=True)

    print("\n========== SEG DEBUG ==========")
    print("Seg directory:", seg_dir)
    print("Directory exists:", os.path.isdir(seg_dir))

    if not os.path.isdir(seg_dir):
        raise FileNotFoundError(seg_dir)

    seg_files = [
        f for f in os.listdir(seg_dir)
        if f.lower().endswith(".pt")
    ]

    print("Number of seg files:", len(seg_files))
    print("First 10 seg files:", seg_files[:10])
    print(
        "First 10 Excel imageids:",
        df["imageid"].head(10).tolist()
    )

    seg_names = set(seg_files)

    keep = []
    for image_id in df["imageid"]:
        image_id = str(image_id).strip()

        # 处理 Excel 数字 ID 被转换成 123456.0 的情况
        if image_id.endswith(".0"):
            image_id = image_id[:-2]

        keep.append(f"{image_id}{suffix}" in seg_names)

    out = df.loc[keep].reset_index(drop=True)

    print(
        f"[Seg Filter] mask-labeled samples: "
        f"{len(out)} / {len(df)}"
    )

    print("========== SEG DEBUG END ==========\n")

    return out


class DiceLoss(nn.Module):
    def __init__(self, num_classes, smooth=1e-5):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth

    def forward(self, logits, target):
        probs = torch.softmax(logits, dim=1)
        one_hot = F.one_hot(target.long(), num_classes=self.num_classes).permute(0, 3, 1, 2).float()
        dims = (0, 2, 3)
        inter = (probs * one_hot).sum(dims)
        denom = probs.sum(dims) + one_hot.sum(dims)
        dice = (2.0 * inter + self.smooth) / (denom + self.smooth)
        return 1.0 - dice.mean()


class CombinedSegLoss(nn.Module):
    """Same CE + Dice segmentation loss as the segmentation-only script."""
    def __init__(self, num_classes, dice_weight=1.0):
        super().__init__()
        self.ce = nn.CrossEntropyLoss()
        self.dice = DiceLoss(num_classes)
        self.dice_weight = dice_weight

    def forward(self, logits, target):
        return self.ce(logits, target.long()) + self.dice_weight * self.dice(logits, target.long())


@torch.no_grad()
def _seg_metrics_from_cm(cm):
    cm = cm.float()
    tp = torch.diag(cm)
    gt = cm.sum(1)
    pred = cm.sum(0)
    fp = pred - tp
    fn = gt - tp
    eps = 1e-7

    dice = 2 * tp / (2 * tp + fp + fn + eps)
    iou = tp / (tp + fp + fn + eps)

    fg = [c for c in range(1, cm.shape[0]) if (gt[c] + pred[c]).item() > 0]
    mean_dice = float(torch.stack([dice[c] for c in fg]).mean().item()) if fg else float("nan")
    mean_iou = float(torch.stack([iou[c] for c in fg]).mean().item()) if fg else float("nan")

    out = {
        "mean_fg_dice": mean_dice,
        "mean_fg_iou": mean_iou,
        "per_class": {
            c: {"dice": float(dice[c].item()), "iou": float(iou[c].item())}
            for c in range(1, cm.shape[0])
        },
    }

    # Same exploratory evaluation as the segmentation-only script:
    # class 2 + class 3 are merged ONLY for evaluation.
    if cm.shape[0] == 4:
        mapping = [0, 1, 2, 2]
        merged_cm = torch.zeros((3, 3), dtype=cm.dtype, device=cm.device)
        for gt_old in range(4):
            for pred_old in range(4):
                merged_cm[mapping[gt_old], mapping[pred_old]] += cm[gt_old, pred_old]

        mtp = torch.diag(merged_cm)
        mgt = merged_cm.sum(1)
        mpred = merged_cm.sum(0)
        cls = 2
        mdice = 2 * mtp[cls] / (mgt[cls] + mpred[cls] + eps)
        miou = mtp[cls] / (mgt[cls] + mpred[cls] - mtp[cls] + eps)
        out["merged_23"] = {
            "dice": float(mdice.item()),
            "iou": float(miou.item()),
        }

    return out


def run_seg_epoch(model, dataloader, criterion_seg, device, num_classes,
                  train=True, optimizer=None, use_amp=False, scaler=None,
                  loss_scaler=None, detach_hier=False):
    """
    [ADD]
    Segmentation uses its own mask-only dataloader.
    It is NOT required to have the same cases/batches as the classification loader.
    The same model/optimizer are used, so an unfrozen encoder can still receive seg gradients.
    """
    if train:
        if detach_hier:
            # [MOD] frozen stage: keep encoder/classification branches in eval,
            # matching the original segmentation-only training behavior.
            model.eval()
            if hasattr(model, "seg_head"):
                model.seg_head.train()
        else:
            model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_samples = 0
    cm = torch.zeros((num_classes, num_classes), dtype=torch.int64, device=device)
    use_autocast = use_amp and device.type == "cuda"
    grad_context = contextlib.nullcontext() if train else torch.no_grad()

    with grad_context:
        for x, masks, mask_label, *_ in dataloader:
            x = x.to(device, non_blocking=True).float()

            # ====================================================
            # ===== [MOD] normalize segmentation target shape
            # CE requires: logits [B,C,H,W], target [B,H,W]
            # 支持 [B,H,W] / [B,1,H,W] / one-hot mask
            # ====================================================
            masks = masks.to(device, non_blocking=True)

            if masks.ndim == 4:
                if masks.shape[1] == 1:
                    masks = masks[:, 0]                # [B,1,H,W] -> [B,H,W]
                elif masks.shape[1] == num_classes:
                    masks = masks.argmax(dim=1)        # [B,C,H,W] -> [B,H,W]
                elif masks.shape[-1] == 1:
                    masks = masks[..., 0]              # [B,H,W,1] -> [B,H,W]
                elif masks.shape[-1] == num_classes:
                    masks = masks.argmax(dim=-1)       # [B,H,W,C] -> [B,H,W]
                else:
                    raise ValueError(
                        f"Unsupported segmentation mask shape: {tuple(masks.shape)}"
                    )

            if masks.ndim != 3:
                raise ValueError(
                    f"Segmentation target must be [B,H,W], got {tuple(masks.shape)}"
                )

            masks = masks.long()
            valid = mask_label.to(device, non_blocking=True).bool().reshape(-1)

            if not valid.any():
                continue

            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_autocast
            ):
                _, seg_out = model(x, return_seg=True, detach_hier=detach_hier)

                if seg_out.shape[-2:] != masks.shape[-2:]:
                    seg_out = F.interpolate(
                        seg_out, size=masks.shape[-2:],
                        mode="bilinear", align_corners=False
                    )

                valid_seg_out = seg_out[valid]
                valid_masks = masks[valid]
                raw_seg_loss = criterion_seg(valid_seg_out, valid_masks)

                # Keep segmentation at DynamicLossScaler index 3,
                # exactly matching the original 5-loss design.
                if loss_scaler is not None:
                    seg_loss = loss_scaler(
                        [None, None, None, raw_seg_loss, None],
                        valid_mask=[False, False, False, True, False]
                    )
                else:
                    seg_loss = raw_seg_loss

            if train:
                optimizer.zero_grad(set_to_none=True)
                if use_amp and scaler is not None:
                    scaler.scale(seg_loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    seg_loss.backward()
                    optimizer.step()

            n = int(valid.sum().item())
            total_loss += float(raw_seg_loss.item()) * n
            total_samples += n

            pred = torch.argmax(valid_seg_out.detach(), dim=1).reshape(-1)
            target = valid_masks.detach().reshape(-1)
            valid_pixel = (target >= 0) & (target < num_classes)
            idx = target[valid_pixel] * num_classes + pred[valid_pixel]
            cm += torch.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)

    avg_loss = total_loss / total_samples if total_samples else 0.0
    return avg_loss, _seg_metrics_from_cm(cm)


class DynamicLossScaler(nn.Module):
    def __init__(self, num_losses=5):
        super().__init__()
        self.log_vars = nn.Parameter(torch.tensor([-0.5, 0.5, 0.5, 2.0, 3.0]))

    def forward(self, losses, valid_mask=None):
        if valid_mask is None:
            valid_mask = [True] * len(losses)

        total_loss = 0.0
        for i, (loss, is_valid) in enumerate(zip(losses, valid_mask)):
            if loss is None or not is_valid:
                continue
            precision = torch.exp(-self.log_vars[i])
            total_loss = total_loss + precision * loss + self.log_vars[i]

        return total_loss


def compute_losses(pred_n, pred_c, pred, seg_out, label_n, label_c, label, masks, mask_label,
                   loss_fn_main, loss_fn_aux, criterion_seg, device, segment=True,
                   neg_w_l2=0.2, neg_w_l3=0.1, inter_weight=0.1, inter_temp=1.0):

    if label_n.ndim == 2:
        if label_n.shape[1] == 1:
            target_n = label_n.squeeze(1).long()
        else:
            target_n = label_n.argmax(dim=1).long()
    elif label_n.ndim == 1:
        target_n = label_n.long()
    else:
        raise ValueError(f"label_n shape 不支持: {label_n.shape}")

    if pred_n.ndim != 2:
        raise ValueError(f"pred_n 应该是 [B, num_classes]，当前 shape={pred_n.shape}")

    if pred_n.shape[0] != target_n.shape[0]:
        raise ValueError(
            f"pred_n batch={pred_n.shape[0]} 与 target_n batch={target_n.shape[0]} 不一致"
        )

    loss1 = loss_fn_main(pred_n, target_n)
    zero = loss1.new_zeros(())

    def _weighted_aux_loss(raw_loss, logits, neg_weight, name):
        batch_size = logits.shape[0]

        if raw_loss.ndim == 0:
            raise RuntimeError(
                f"{name} 返回的是 scalar loss，无法做 label_n 阳性/阴性的样本级加权。"
                f"请把 MultiLabelFocalLoss 改成 reduction='none'，"
                f"至少返回 [B, C]、[B] 或 [B, 1]。"
            )

        sample_w = torch.ones(batch_size, device=raw_loss.device, dtype=raw_loss.dtype)
        sample_w = torch.where(
            target_n.to(raw_loss.device) > 0,
            sample_w,
            sample_w.new_full(sample_w.shape, float(neg_weight))
        )

        if raw_loss.shape == logits.shape:
            return (raw_loss * sample_w.view(-1, 1)).mean()

        if raw_loss.ndim == 1 and raw_loss.shape[0] == batch_size:
            return (raw_loss * sample_w).mean()

        if raw_loss.ndim == 2 and raw_loss.shape[0] == batch_size and raw_loss.shape[1] == 1:
            return (raw_loss * sample_w.view(-1, 1)).mean()

        raise RuntimeError(
            f"{name} 返回 shape 不支持: raw_loss.shape={raw_loss.shape}, "
            f"logits.shape={logits.shape}。建议让 MultiLabelFocalLoss "
            f"返回 reduction='none' 的 [B, C]。"
        )

    if pred_c is not None:
        if label_c.shape != pred_c.shape:
            raise ValueError(f"label_c shape={label_c.shape} 与 pred_c shape={pred_c.shape} 不一致")
        raw_loss2 = loss_fn_aux(pred_c, label_c.float())
        loss2 = _weighted_aux_loss(raw_loss2, pred_c, neg_w_l2, "loss2 / pred_c")
    else:
        loss2 = zero

    if pred is not None:
        if label.shape != pred.shape:
            raise ValueError(f"label shape={label.shape} 与 pred shape={pred.shape} 不一致")
        raw_loss3 = loss_fn_aux(pred, label.float())
        loss3 = _weighted_aux_loss(raw_loss3, pred, neg_w_l3, "loss3 / pred")
    else:
        loss3 = zero

    neg_mask = target_n == 0
    inter_valid = bool(
        neg_mask.any().item()
        and inter_weight > 0
        and ((pred_c is not None) or (pred is not None))
    )

    loss_inter = zero

    if inter_valid:
        inter_terms = []

        if pred_c is not None:
            inter_c = torch.sigmoid(pred_c[neg_mask] / float(inter_temp)).pow(2).mean()
            inter_terms.append(inter_c)

        if pred is not None:
            inter_aux = torch.sigmoid(pred[neg_mask] / float(inter_temp)).pow(2).mean()
            inter_terms.append(inter_aux)

        if len(inter_terms) > 0:
            loss_inter = sum(inter_terms) * float(inter_weight)
        else:
            inter_valid = False
            loss_inter = zero

    seg_valid = bool(
        segment
        and seg_out is not None
        and mask_label is not None
        and mask_label.bool().any().item()
    )

    loss_seg = zero

    if seg_valid:
        mask_bool = mask_label.bool()
        loss_seg = criterion_seg(seg_out[mask_bool], masks[mask_bool].long())

    return loss1, loss2, loss3, loss_seg, loss_inter, seg_valid, inter_valid


def build_optimizer(model, loss_scaler, cfg):
    backbone_params = []
    head_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        if any(kw in name for kw in ["head", "gate", "refiner", "reduction", "embedding", "classifier"]):
            head_params.append(param)
        else:
            backbone_params.append(param)

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": cfg.opt_lr * 0.1, "weight_decay": 0.01, "name": "backbone"},
        {"params": head_params, "lr": cfg.opt_lr, "weight_decay": 0.01, "name": "head"},
    ])

    optimizer.add_param_group({
        "params": loss_scaler.parameters(),
        "lr": 1e-3,
        "weight_decay": 0.0,
        "name": "scaler"
    })

    return optimizer


def build_scheduler(optimizer, cfg, steps_per_epoch):
    total_steps = cfg.total_epoch * steps_per_epoch
    warmup_steps = int(total_steps * 0.05)

    scheduler = CosineLRScheduler(
        optimizer,
        t_initial=total_steps,
        lr_min=1e-6,
        warmup_t=warmup_steps,
        warmup_lr_init=1e-8,
        t_in_epochs=False
    )
    return scheduler


# ============================================================
# ===== [ADD] print freeze / trainable status
# ============================================================
def print_trainable_status(model, stage):
    named = list(model.named_parameters())
    total = sum(p.numel() for _, p in named)
    trainable = sum(p.numel() for _, p in named if p.requires_grad)

    encoder = [(n, p) for n, p in named if n.startswith("encoder.") or ".encoder." in n]
    seg_head = [(n, p) for n, p in named if n.startswith("seg_head.") or ".seg_head." in n]

    enc_total = sum(p.numel() for _, p in encoder)
    enc_train = sum(p.numel() for _, p in encoder if p.requires_grad)
    seg_total = sum(p.numel() for _, p in seg_head)
    seg_train = sum(p.numel() for _, p in seg_head if p.requires_grad)

    print(
        f"[{stage}] Trainable params: {trainable:,}/{total:,} "
        f"({100.0 * trainable / max(total, 1):.2f}%)"
    )
    frozen = total - trainable
    print(
        f"[{stage}] Frozen params: {frozen:,}/{total:,} "
        f"({100.0 * frozen / max(total, 1):.2f}%)"
    )

    if enc_total > 0:
        print(f"[{stage}] Encoder trainable: {enc_train:,}/{enc_total:,}")
    else:
        # [MOD] 模型参数名不一定包含 encoder，不再把 name not found 当成冻结失败
        print(f"[{stage}] Encoder prefix not found; check Frozen params above")

    if seg_total > 0:
        print(f"[{stage}] Seg head trainable: {seg_train:,}/{seg_total:,}")
    else:
        print(f"[{stage}] Seg head trainable: name not found")


def run_epoch(model, dataloader, loss_fn_main, loss_fn_aux, criterion_seg, device,
              train=True, optimizer=None, use_amp=False, backbone_frozen=None,
              scaler=None, segment=True, scheduler=None, loss_scaler=None,
              epoch=0, detach_hier=False):

    # [MOD] 主分类训练保持原逻辑：即使 encoder frozen，classification heads 仍处于 train mode
    model.train() if train else model.eval()

    total_loss = 0.0
    total_samples = 0.0
    preds_main, labels_main = [], []
    preds_aux, labels_aux = [], []
    preds_cls, labels_cls = [], []
    features_all = []

    model.to(device)

    use_autocast = use_amp and device.type == "cuda"
    grad_train = contextlib.nullcontext() if train else torch.no_grad()

    with grad_train:
        for step, (x, masks, mask_label, label, label_c, label_n, _, _) in enumerate(dataloader):
            x = x.to(device, non_blocking=True).float()
            label = label.to(device, non_blocking=True).float()
            label_c = label_c.to(device, non_blocking=True).float()
            label_n = label_n.to(device, non_blocking=True).long()
            masks = masks.to(device)
            mask_label = mask_label.to(device)

            batch_size = x.size(0)
            total_samples += batch_size

            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_autocast
            ):
                out, seg_out = model(x, return_seg=segment, detach_hier=detach_hier)

                if isinstance(out, (list, tuple)) and len(out) >= 2:
                    pred_n, pred_c, pred = out[1][0], out[1][1], out[1][2]
                    features = out[0]
                else:
                    raise ValueError(f"Unexpected model output format: {type(out)}")

                loss1, loss2, loss3, loss_seg, loss_inter, seg_valid, inter_valid = compute_losses(
                    pred_n, pred_c, pred, seg_out,
                    label_n, label_c, label,
                    masks, mask_label,
                    loss_fn_main, loss_fn_aux, criterion_seg,
                    device=device, segment=segment,
                    neg_w_l2=0.2, neg_w_l3=0.1,
                    inter_weight=0.1, inter_temp=1.0
                )

            if loss_scaler is not None:
                epoch_loss = loss_scaler(
                    [loss1, loss2, loss3, loss_seg, loss_inter],
                    valid_mask=[True, True, True, seg_valid, inter_valid]
                )
            else:
                w = 1.0 if backbone_frozen else 0.1
                epoch_loss = loss1 + w * (loss2 + loss3 + loss_inter) + (
                    loss_seg if seg_valid else 0.0
                )

            if train:
                optimizer.zero_grad(set_to_none=True)

                if use_amp and scaler is not None:
                    scaler.scale(epoch_loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    epoch_loss.backward()
                    optimizer.step()

                if scheduler is not None:
                    scheduler.step_update(num_updates=epoch * len(dataloader) + step)

            total_loss += float(epoch_loss.item()) * batch_size

            probs_main = torch.softmax(pred_n, dim=1)
            preds_main.append(probs_main.detach().cpu().numpy())
            labels_main.append(label_n.detach().cpu().numpy())

            if not train:
                features_all.append(features.detach().cpu().numpy())

            if pred_c is not None:
                probs_cls = torch.sigmoid(pred_c)
                preds_cls.append(probs_cls.detach().cpu().numpy())
                labels_cls.append(label_c.detach().cpu().numpy())

            if pred is not None:
                probs_aux = torch.sigmoid(pred)
                preds_aux.append(probs_aux.detach().cpu().numpy())
                labels_aux.append(label.detach().cpu().numpy())

    avg_loss = total_loss / total_samples if total_samples > 0 else 0.0

    return (
        avg_loss,
        _concat_or_empty(preds_main), _concat_or_empty(labels_main),
        _concat_or_empty(preds_cls), _concat_or_empty(labels_cls),
        _concat_or_empty(preds_aux), _concat_or_empty(labels_aux),
        _concat_or_empty(features_all)
    )


def run_combined_epoch(model, loader_gold, loader_large, loss_fn_main, loss_fn_aux,
                       criterion_seg, device, train=True, optimizer=None, use_amp=False,
                       scaler=None, scheduler=None, loss_scaler=None, epoch=0,
                       segment=True, backbone_frozen=False, detach_hier=False):

    # [MOD] 主分类训练保持原逻辑：即使 encoder frozen，classification heads 仍处于 train mode
    model.train() if train else model.eval()

    total_loss = 0.0
    total_samples = 0.0
    preds_main, labels_main = [], []
    preds_aux, labels_aux = [], []
    preds_cls, labels_cls = [], []
    features_all = []

    gold_iter = iter(loader_gold)
    use_autocast = use_amp and device.type == "cuda"
    grad_context = contextlib.nullcontext() if train else torch.no_grad()

    for step, batch_large in enumerate(loader_large):
        try:
            batch_gold = next(gold_iter)
        except StopIteration:
            gold_iter = iter(loader_gold)
            batch_gold = next(gold_iter)

        x = torch.cat([batch_gold[0], batch_large[0]], dim=0).to(
            device, non_blocking=True
        ).float().contiguous()

        masks = torch.cat([batch_gold[1], batch_large[1]], dim=0).to(device)
        mask_label = torch.cat([batch_gold[2], batch_large[2]], dim=0).to(device)
        label = torch.cat([batch_gold[3], batch_large[3]], dim=0).to(device).float()
        label_c = torch.cat([batch_gold[4], batch_large[4]], dim=0).to(device).float()
        label_n = torch.cat([batch_gold[5], batch_large[5]], dim=0).to(device).long()

        batch_size = x.size(0)
        total_samples += batch_size

        with grad_context:
            with torch.amp.autocast(
                device_type=device.type,
                dtype=torch.float16,
                enabled=use_autocast
            ):
                out, seg_out = model(x, return_seg=segment, detach_hier=detach_hier)

                if isinstance(out, (list, tuple)) and len(out) >= 2:
                    pred_n, pred_c, pred = out[1][0], out[1][1], out[1][2]
                    features = out[0]
                else:
                    raise ValueError(f"Unexpected model output format: {type(out)}")

                loss1, loss2, loss3, loss_seg, loss_inter, seg_valid, inter_valid = compute_losses(
                    pred_n, pred_c, pred, seg_out,
                    label_n, label_c, label,
                    masks, mask_label,
                    loss_fn_main, loss_fn_aux, criterion_seg,
                    device=device, segment=segment,
                    neg_w_l2=0.2, neg_w_l3=0.1,
                    inter_weight=0.1, inter_temp=1.0
                )

            if loss_scaler is not None:
                epoch_loss = loss_scaler(
                    [loss1, loss2, loss3, loss_seg, loss_inter],
                    valid_mask=[True, True, True, seg_valid, inter_valid]
                )
            else:
                w = 1.0 if backbone_frozen else 0.1
                epoch_loss = loss1 + w * (loss2 + loss3 + loss_inter) + (
                    loss_seg if seg_valid else 0.0
                )

            if train:
                optimizer.zero_grad(set_to_none=True)

                if use_amp and scaler is not None:
                    scaler.scale(epoch_loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    epoch_loss.backward()
                    optimizer.step()

                if scheduler is not None:
                    scheduler.step_update(num_updates=epoch * len(loader_large) + step)

            total_loss += float(epoch_loss.item()) * batch_size

            probs_main = torch.softmax(pred_n, dim=1)
            preds_main.append(probs_main.detach().cpu().numpy())
            labels_main.append(label_n.detach().cpu().numpy())

            if pred_c is not None:
                probs_cls = torch.sigmoid(pred_c)
                preds_cls.append(probs_cls.detach().cpu().numpy())
                labels_cls.append(label_c.detach().cpu().numpy())

            if pred is not None:
                probs_aux = torch.sigmoid(pred)
                preds_aux.append(probs_aux.detach().cpu().numpy())
                labels_aux.append(label.detach().cpu().numpy())

            if not train:
                features_all.append(features.detach().cpu().numpy())

    avg_loss = total_loss / total_samples if total_samples > 0 else 0.0

    return (
        avg_loss,
        _concat_or_empty(preds_main), _concat_or_empty(labels_main),
        _concat_or_empty(preds_cls), _concat_or_empty(labels_cls),
        _concat_or_empty(preds_aux), _concat_or_empty(labels_aux),
        _concat_or_empty(features_all)
    )


def parse_args():
    p = argparse.ArgumentParser()

    p.add_argument("--dataset", default="dataset", type=str)
    p.add_argument("--work_dir", default="/home/cmr/ASD/log/", type=str)
    p.add_argument("--data_list", default="/home/cmr/ASD/xraylistnew.xlsx", type=str)
    p.add_argument("--data_list_ju", default="/home/cmr/ASD/judata.xlsx", type=str)
    p.add_argument("--data_list2", default="/home/cmr/ASD/interdata.xlsx", type=str)
    p.add_argument("--data_list3", default="/home/cmr/ASD/outdata.xlsx", type=str)
    p.add_argument("--ex_data_list", default="/home/cmr/ASD/exlist.xlsx", type=str)
    p.add_argument("--data_dir", default="/home/cmr/ASD/dataset_pt", type=str)
    p.add_argument("--data_dir2", default="/home/cmr/ASD/dataset_inter_pt", type=str)
    p.add_argument("--data_dir3", default="/home/cmr/ASD/dataset_extra_pt", type=str)
    p.add_argument("--data_dir_ju", default="/media/cmr/Data2/ptdata", type=str)
    p.add_argument("--seg_data_dir", default="/media/cmr/Data/segment_pt", type=str)  # [MOD] real mask directory

    p.add_argument("--model", default="swin_large", type=str)
    p.add_argument("--model_name", default="swin_large", type=str)
    p.add_argument("--optimizer", default="Adam", type=str)

    p.add_argument("--n_class1", default=2, type=int)
    p.add_argument("--n_class2", default=3, type=int)
    p.add_argument("--n_class3", default=8, type=int)
    p.add_argument("--seg_classes", default=4, type=int)
    p.add_argument("--seg_val_size", default=200, type=int)  # [ADD]

    p.add_argument("--batch_size", default=16, type=int)

    p.add_argument("--dim", default=128, type=int)

    p.add_argument("--freeze", default=True, type=lambda x: str(x).lower() == "true")
    p.add_argument("--total_epoch", default=100, type=int)  #50
    p.add_argument("--inital_freeze_epoch", default=20, type=int)
    p.add_argument("--unfreeze_epoch", default=40, type=int)   #20
    p.add_argument("--refreeze_epoch", default=60, type=int)   #40

    p.add_argument("--image_size", default=224, type=int)
    p.add_argument("--cutoff", default=False, type=lambda x: str(x).lower() == "true")
    p.add_argument("--class_ids", default=None, type=str)
    p.add_argument("--random_seed", default=42, type=int)
    p.add_argument("--pretrain", default=False, type=lambda x: str(x).lower() == "true")
    p.add_argument("--segment", default=True, type=lambda x: str(x).lower() == "true")
    p.add_argument("--opt_lr", default=3e-4, type=float)
    p.add_argument("--amp", default=True, type=lambda x: str(x).lower() == "true")
    p.add_argument("--drop_path_rate", default=0.05, type=float)

    p.add_argument("--resume", default=True, type=lambda x: str(x).lower() == "true")


    return p.parse_args()


def main(cfg):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_dict = {
        "EffNet": Effnet,
        "ResNet": ResNet,
        "DenseNet": DenseNet,
        "SwinTransformer": SwinTransformer,
        "Conv": convnext,
        "Vit": ViTMultiHead
    }

    data_dict = {"dataset": asdDatasetCached}

    if cfg.model_name == "ResNet":
        model = ResNet(
            num_classes_list=[cfg.n_class1, cfg.n_class2, cfg.n_class3]
        ).to(device)
    else:
        model = build_model(
            cfg,
            [cfg.n_class1, cfg.n_class2, cfg.n_class3],
            key="state_dict"
        )

    model = model.to(device).float()

    weights = torch.tensor([1.0, 2.0]).to(device)
    loss_fn_main = nn.CrossEntropyLoss(weight=weights)
    loss_fn_aux = MultiLabelFocalLoss(
        alpha=0.75,
        gamma=2.0,
        reduction="none"
    )

    criterion_seg = CombinedSegLoss(cfg.seg_classes, dice_weight=1.0)  # [MOD] CE + Dice

    exlist = pd.read_excel(
        cfg.ex_data_list,
        dtype={"imageid": str},
        engine="openpyxl"
    )

    datalist = pd.read_excel(
        cfg.data_list,
        dtype={"imageid": str},
        engine="openpyxl"
    )

    full_dataset = data_dict[cfg.dataset](
        datalist,
        exlist,
        cfg.data_dir,
        cfg.seg_data_dir,
        cutoff=cfg.cutoff,
        image_size=cfg.image_size,
        transform=None,
        num=cfg.n_class3
    )

    train_tf, test_tf = make_transforms(cfg.image_size)

    train_idx, test_idx = split_dataset(
        full_dataset,
        ratio=0.7,
        seed=cfg.random_seed
    )


    TrainLoader, TestLoader = make_loaders(
        full_dataset,
        datalist,
        train_idx,
        test_idx,
        train_tf,
        test_tf,
        cfg.batch_size
    )

    # ============================================================
    # ===== [ADD] independent mask-only segmentation loaders
    # 主任务和 segmentation 每个 epoch 使用不同 dataloader
    # ============================================================
    seg_df = filter_seg_labeled_df(datalist, cfg.seg_data_dir)

    # [ADD] segmentation 仍遵循主训练/测试病例边界，避免 mask 训练病例泄漏到 TestLoader。
    # 只是 DataLoader 与主分类完全独立，因此每个 epoch 的 seg batch 不需要和主 batch 对齐。
    if not hasattr(full_dataset, "data_info"):
        raise AttributeError(
            "full_dataset 没有 data_info，无法安全按主 train/test 边界划分 segmentation 数据"
        )

    train_ids = {str(full_dataset.data_info[i][0]) for i in train_idx}
    test_ids = {str(full_dataset.data_info[i][0]) for i in test_idx}

    seg_train_df = seg_df[seg_df["imageid"].astype(str).isin(train_ids)].reset_index(drop=True)
    seg_val_df = seg_df[seg_df["imageid"].astype(str).isin(test_ids)].reset_index(drop=True)

    if len(seg_val_df) > cfg.seg_val_size:
        seg_val_df = seg_val_df.sample(
            n=cfg.seg_val_size,
            random_state=cfg.random_seed
        ).reset_index(drop=True)

    if len(seg_train_df) == 0 or len(seg_val_df) == 0:
        raise RuntimeError(
            f"seg split 为空: train={len(seg_train_df)}, val={len(seg_val_df)}"
        )

    # segmentation 不使用主训练的随机空间增强，避免 image / mask 错位；
    # 直接使用 deterministic test_tf，属于最小修改。
    SegTrainDataset = data_dict[cfg.dataset](
        seg_train_df, exlist, cfg.data_dir, cfg.seg_data_dir,
        cutoff=cfg.cutoff, image_size=cfg.image_size,
        transform=test_tf, num=cfg.n_class3
    )
    SegValDataset = data_dict[cfg.dataset](
        seg_val_df, exlist, cfg.data_dir, cfg.seg_data_dir,
        cutoff=cfg.cutoff, image_size=cfg.image_size,
        transform=test_tf, num=cfg.n_class3
    )

    SegTrainLoader = DataLoader(
        SegTrainDataset, batch_size=cfg.batch_size,
        shuffle=True, num_workers=0,
        pin_memory=(device.type == "cuda")
    )
    SegValLoader = DataLoader(
        SegValDataset, batch_size=cfg.batch_size,
        shuffle=False, num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    print(f"seg train size is {len(SegTrainDataset)}")
    print(f"seg val size is {len(SegValDataset)}")
    # ============================================================

    datalist_ju = pd.read_excel(
        cfg.data_list_ju,
        dtype={"imageid": str},
        engine="openpyxl"
    )

    ju_dataset = data_dict[cfg.dataset](
        datalist_ju,
        exlist,
        cfg.data_dir_ju,
        cfg.seg_data_dir,
        cutoff=cfg.cutoff,
        image_size=cfg.image_size,
        transform=train_tf,
        num=cfg.n_class3
    )

    TrainLoader2 = make_extra_loaders(
        ju_dataset,
        cfg.batch_size
    )

    datalist2 = pd.read_excel(
        cfg.data_list2,
        dtype={"imageid": str},
        engine="openpyxl"
    )

    extra_dataset = data_dict[cfg.dataset](
        datalist2,
        exlist,
        cfg.data_dir2,
        cfg.seg_data_dir,
        cutoff=cfg.cutoff,
        image_size=cfg.image_size,
        transform=test_tf,
        num=cfg.n_class3
    )

    ExtraLoader = make_extra_loaders(
        extra_dataset,
        cfg.batch_size
    )

    datalist3 = pd.read_excel(
        cfg.data_list3,
        dtype={"imageid": str},
        engine="openpyxl"
    )

    extra_out = data_dict[cfg.dataset](
        datalist3,
        exlist,
        cfg.data_dir3,
        cfg.seg_data_dir,
        cutoff=cfg.cutoff,
        image_size=cfg.image_size,
        transform=test_tf,
        num=cfg.n_class3
    )

    ExtraLoader2 = make_extra_loaders(
        extra_out,
        cfg.batch_size
    )

    print("ju size is %d" % len(ju_dataset))
    print("train size is %d" % len(train_idx))
    print("test size is %d" % len(test_idx))
    print("inter size is %d" % len(extra_dataset))
    print("outer size is %d" % len(extra_out))

    log_dir = os.path.join(
        cfg.work_dir,
        "class",
        f"{cfg.model_name}_{datetime.datetime.now().strftime('%d%H%M%S')}"
    )

    writer = SummaryWriter(
        log_dir=log_dir,
        comment="xray"
    )

    #resume_path = os.path.join(
    #    cfg.work_dir,
    #    f"best_weight/Best_class_model_{cfg.model_name}_{cfg.n_class3}.pth"
    #)
    #################################################################################################################
    resume_path = os.path.join(
        cfg.work_dir,
        f"best_weight/Best_contrastive_swin_model_large_student.pth"
    )
    ##################################################################################################################

    # ============================================================
    # ===== [ADD] breakpoint checkpoint
    # ============================================================
    last_ckpt_path = os.path.join(
        cfg.work_dir,
        f"last_checkpoint_{cfg.model_name}_{cfg.n_class3}.pth"
    )

    start_epoch = 0
    best_auc = 0.0
    resume_ckpt = None

    # ===== [ADD] 优先恢复真正的断点
    if cfg.resume and os.path.exists(last_ckpt_path):
        print(f"===> Resume checkpoint: {last_ckpt_path}")

        resume_ckpt = torch.load(
            last_ckpt_path,
            map_location="cpu",
            weights_only=False
        )

        model.load_state_dict(resume_ckpt["model"])

        start_epoch = int(resume_ckpt["epoch"]) + 1
        best_auc = float(resume_ckpt.get("best_auc", 0.0))

        print(
            f"===> Resume from epoch {start_epoch}, "
            f"best_auc={best_auc:.4f}"
        )

    # ===== 原来的 pretrain 逻辑保留
    elif os.path.exists(resume_path) and cfg.pretrain:
        resume_model(model, resume_path, device)

    # 这里是旧checkpoint使用的AUC阈值，不是分类probability threshold
    threshold = 0.6

    scaler = torch.amp.GradScaler(enabled=cfg.amp)

    loss_scaler = DynamicLossScaler(num_losses=5).to(device)

    # ============================================================
    # ===== [ADD] restore training stage
    # ============================================================
    if resume_ckpt is not None:
        backbone_frozen = resume_ckpt.get(
            "backbone_frozen", True if cfg.freeze else False
        )
        backbone_unfrozen_once = resume_ckpt.get(
            "backbone_unfrozen_once", False
        )
        backbone_refrozen_once = resume_ckpt.get(
            "backbone_refrozen_once", False
        )

        if "loss_scaler" in resume_ckpt:
            loss_scaler.load_state_dict(resume_ckpt["loss_scaler"])

        if "amp_scaler" in resume_ckpt:
            scaler.load_state_dict(resume_ckpt["amp_scaler"])

    else:
        backbone_frozen = True if cfg.freeze else False
        backbone_unfrozen_once = False
        backbone_refrozen_once = False

    # ============================================================
    # ===== [ADD] 恢复当前 freeze / unfreeze 状态
    # ============================================================
    restore_refrozen = False

    if cfg.freeze:

        # Stage 3 已经发生
        if backbone_refrozen_once:
            # 先临时解冻，用于建立和原 Stage 2 相同的 optimizer param groups
            model.unfreeze_backbone()
            restore_refrozen = True

        # Stage 2 已经发生，但还没 Stage 3
        elif backbone_unfrozen_once:
            print("===> Resume at Stage 2: backbone unfrozen")
            model.unfreeze_backbone()

        # 仍然处于 Stage 1
        else:
            print("===> Stage 1: Freeze backbone")
            model.freeze_parts = ["encoder"]
            model.freeze_backbone()
            backbone_frozen = True

    # ============================================================
    # optimizer 保持原来的创建方式
    # ============================================================
    optimizer = build_optimizer(
        model,
        loss_scaler,
        cfg
    )

    # ===== [ADD] Stage 3 恢复时，再重新 freeze
    if restore_refrozen:
        print("===> Resume at Stage 3: backbone re-frozen")

        model.freeze_parts = ["encoder"]
        model.freeze_backbone()

        backbone_frozen = True

        print_trainable_status(model, "Resume Stage 3")

    elif cfg.freeze and not backbone_unfrozen_once:
        print_trainable_status(model, "Resume Stage 1")

    steps_per_epoch = len(TrainLoader2)

    # Stage 3 原逻辑就是 scheduler=None
    if cfg.freeze and backbone_refrozen_once:
        scheduler = None
    else:
        scheduler = build_scheduler(
            optimizer,
            cfg,
            steps_per_epoch
        )

    # ============================================================
    # ===== [ADD] restore optimizer / scheduler
    # ============================================================
    if resume_ckpt is not None:

        if "optimizer" in resume_ckpt:
            #optimizer.load_state_dict(resume_ckpt["optimizer"])

            try:
                optimizer.load_state_dict(resume_ckpt["optimizer"])
                print("[Resume] Optimizer restored successfully.")

            except ValueError as e:
                print(f"[Warning] Optimizer state mismatch: {e}")
                print("[Resume] Model weights retained; optimizer starts fresh.")

        if (
                scheduler is not None
                and resume_ckpt.get("scheduler") is not None
        ):
            scheduler.load_state_dict(resume_ckpt["scheduler"])

        # ===== 恢复随机状态，尽量保证继续训练和原流程一致
        if "python_rng_state" in resume_ckpt:
            random.setstate(resume_ckpt["python_rng_state"])

        if "numpy_rng_state" in resume_ckpt:
            np.random.set_state(resume_ckpt["numpy_rng_state"])

        if "torch_rng_state" in resume_ckpt:
            torch.set_rng_state(resume_ckpt["torch_rng_state"])

        if (
                torch.cuda.is_available()
                and resume_ckpt.get("cuda_rng_state") is not None
        ):
            torch.cuda.set_rng_state_all(
                resume_ckpt["cuda_rng_state"]
            )

        print(
            f"===> Checkpoint fully restored. "
            f"Continue from epoch {start_epoch}."
        )
    # ============================================================

    for epoch in range(start_epoch, cfg.total_epoch):

        if cfg.freeze and not backbone_unfrozen_once and epoch >= cfg.unfreeze_epoch:
            print("===> Stage 2: Unfreeze backbone")

            model.unfreeze_backbone()
            print_trainable_status(model, "Stage 2")  # [ADD]
            optimizer = build_optimizer(model, loss_scaler, cfg)

            for pg in optimizer.param_groups:
                if pg.get("name") == "backbone":
                    pg["lr"] = cfg.opt_lr * 0.01
                    pg["initial_lr"] = cfg.opt_lr * 0.01

                elif pg.get("name") == "head":
                    pg["lr"] = cfg.opt_lr
                    pg["initial_lr"] = cfg.opt_lr

                elif pg.get("name") == "scaler":
                    pg["lr"] = 1e-3
                    pg["initial_lr"] = 1e-3

            scheduler = build_scheduler(
                optimizer,
                cfg,
                steps_per_epoch
            )

            backbone_unfrozen_once = True
            backbone_frozen = False

        if (
            cfg.freeze
            and backbone_unfrozen_once
            and not backbone_refrozen_once
            and epoch >= cfg.refreeze_epoch
        ):
            print(f"===> Stage 3: Re-freeze backbone at epoch {epoch}")

            model.freeze_parts = ["encoder"]
            model.freeze_backbone()
            print_trainable_status(model, "Stage 3")  # [ADD]

            for pg in optimizer.param_groups:
                if pg.get("name") == "backbone":
                    pg["lr"] = 0.0
                    pg["initial_lr"] = 0.0

                elif pg.get("name") == "head":
                    pg["lr"] = cfg.opt_lr * 0.1
                    pg["initial_lr"] = cfg.opt_lr * 0.1

                elif pg.get("name") == "scaler":
                    pg["lr"] = 1e-3
                    pg["initial_lr"] = 1e-3

            scheduler = None
            backbone_refrozen_once = True
            backbone_frozen = True

        if backbone_frozen:
            current_detach = True
        else:
            current_detach = False

        t0 = datetime.datetime.now().timestamp()

        tr_loss, tr_pred, tr_lab, tr2_pred, tr2_lab, tr3_pred, tr3_lab, tr_fea = run_combined_epoch(
            model,
            TrainLoader,
            TrainLoader2,
            loss_fn_main,
            loss_fn_aux,
            criterion_seg,
            device,
            train=True,
            optimizer=optimizer,
            use_amp=cfg.amp,
            backbone_frozen=backbone_frozen,
            scaler=scaler,
            scheduler=scheduler,
            detach_hier=current_detach,
            loss_scaler=loss_scaler,
            epoch=epoch,
            # segment=cfg.segment  # [DEL] 主分类 batch 不再顺便做 segmentation
            segment=False          # [MOD] segmentation 改用独立 mask-only loader
        )

        # ========================================================
        # ===== [ADD] segmentation training: independent data
        # ========================================================
        seg_tr_loss, seg_tr_metrics = run_seg_epoch(
            model,
            SegTrainLoader,
            criterion_seg,
            device,
            cfg.seg_classes,
            train=True,
            optimizer=optimizer,
            use_amp=cfg.amp,
            scaler=scaler,
            loss_scaler=loss_scaler,
            detach_hier=current_detach
        )

        te_loss, te_pred, te_lab, te2_pred, te2_lab, te3_pred, te3_lab, ts_fea = run_epoch(
            model,
            TestLoader,
            loss_fn_main,
            loss_fn_aux,
            criterion_seg,
            device,
            segment=False,
            train=False,
            optimizer=None,
            use_amp=cfg.amp,
            backbone_frozen=backbone_frozen,
            scaler=None,
            scheduler=None,
            loss_scaler=loss_scaler,
            epoch=0
        )

        # ========================================================
        # ===== [ADD] segmentation validation
        # ========================================================
        seg_val_loss, seg_val_metrics = run_seg_epoch(
            model,
            SegValLoader,
            criterion_seg,
            device,
            cfg.seg_classes,
            train=False,
            optimizer=None,
            use_amp=cfg.amp,
            scaler=None,
            loss_scaler=None,
            detach_hier=current_detach
        )

        t1 = datetime.datetime.now().timestamp()

        print(
            f"[Epoch {epoch}] train_loss={tr_loss:.4f} "
            f"test_loss={te_loss:.4f} | "
            f"time: {(t1 - t0):.2f}s | "
            f"lr={optimizer.param_groups[0]['lr']:.2e}"
        )

        print(
            f"[Seg Epoch {epoch}] "
            f"train_loss={seg_tr_loss:.4f} | "
            f"val_loss={seg_val_loss:.4f} | "
            f"train_Dice={seg_tr_metrics['mean_fg_dice']:.4f} | "
            f"val_Dice={seg_val_metrics['mean_fg_dice']:.4f} | "
            f"val_IoU={seg_val_metrics['mean_fg_iou']:.4f}"
        )

        if "merged_23" in seg_val_metrics:
            print(
                f"[Seg merged 2+3] "
                f"Dice={seg_val_metrics['merged_23']['dice']:.4f} | "
                f"IoU={seg_val_metrics['merged_23']['iou']:.4f}"
            )

        tr_auc, tr_prec, tr_rec, tr_f1, tr_pw, tr_rw, tr_fw = print_metrics_binary(
            "Train_main",
            tr_lab,
            tr_pred,
            epoch=epoch,
            log_interval=5
        )

        te_auc, te_prec, te_rec, te_f1, te_pw, te_rw, te_fw = print_metrics_binary(
            "Test_main",
            te_lab,
            te_pred,
            epoch=epoch,
            log_interval=5
        )

        threshold_results = analyze_binary_thresholds(
            name="Test_main",
            y_true=te_lab,
            y_pred=te_pred,
            target_sensitivities=(0.75, 0.80, 0.85, 0.90, 0.95)
        )

        tr2_auc, tr2_prec, tr2_rec, tr2_f1, tr2_pw, tr2_rw, tr2_fw = print_metrics_multilabel(
            "Train_cls",
            tr2_lab,
            tr2_pred,
            epoch=epoch
        )

        te2_auc, te2_prec, te2_rec, te2_f1, te2_pw, te2_rw, te2_fw = print_metrics_multilabel(
            "Test_cls",
            te2_lab,
            te2_pred,
            epoch=epoch
        )

        tr3_auc, tr3_prec, tr3_rec, tr3_f1, tr3_pw, tr3_rw, tr3_fw = print_metrics_multilabel(
            "Train_all",
            tr3_lab,
            tr3_pred,
            epoch=epoch
        )

        te3_auc, te3_prec, te3_rec, te3_f1, te3_pw, te3_rw, te3_fw = print_metrics_multilabel(
            "Test_all",
            te3_lab,
            te3_pred,
            epoch=epoch
        )

        ou_loss, ou_pred, ou_lab, ou2_pred, ou2_lab, ou3_pred, ou3_lab, _ = run_epoch(
            model,
            ExtraLoader2,
            loss_fn_main,
            loss_fn_aux,
            criterion_seg,
            device,
            train=False,
            segment=False,
            use_amp=cfg.amp,
            backbone_frozen=backbone_frozen,
            scaler=None,
            scheduler=None,
            loss_scaler=loss_scaler,
            epoch=epoch
        )

        print(f"[Epoch {epoch}] outer_loss={ou_loss:.4f}")

        outer_auc, ou_prec, ou_rec, ou_f1, ou_pw, ou_rw, ou_fw = print_metrics_binary(
            "Outer_main",
            ou_lab,
            ou_pred,
            epoch=epoch
        )

        from sklearn.metrics import precision_score, recall_score

        if ou_lab.ndim > 1 and ou_lab.shape[1] > 1:
            ou_lab_index = np.argmax(ou_lab, axis=1)
        else:
            ou_lab_index = ou_lab

        ou_probs = ou_pred[:, 1]

        print("\n>>> [Exploratory Threshold Analysis - Outer_main]")

        for th in [0.5, 0.6, 0.7, 0.8, 0.85, 0.9]:
            current_preds = (ou_probs > th).astype(int)

            tmp_p = precision_score(
                ou_lab_index,
                current_preds,
                zero_division=0
            )

            tmp_r = recall_score(
                ou_lab_index,
                current_preds,
                zero_division=0
            )

            marker = " [TARGET MET]" if tmp_p >= 0.4 else ""

            print(
                f"TH: {th:.2f} | "
                f"Prec: {tmp_p:.4f} | "
                f"Rec: {tmp_r:.4f}"
                f"{marker}"
            )

        print(">>> End Analysis\n")

        if epoch % 1 == 0:

            ex_loss, ex_pred, ex_lab, ex2_pred, ex2_lab, ex3_pred, ex3_lab, _ = run_epoch(
                model,
                ExtraLoader,
                loss_fn_main,
                loss_fn_aux,
                criterion_seg,
                device,
                train=False,
                segment=False,
                use_amp=cfg.amp,
                backbone_frozen=backbone_frozen,
                scaler=None,
                scheduler=None,
                loss_scaler=loss_scaler,
                epoch=epoch
            )

            print(f"[Epoch {epoch}] inter_loss={ex_loss:.4f}")

            inter_auc, in_prec, in_rec, in_f1, in_pw, in_rw, in_fw = print_metrics_binary(
                "Inter_main",
                ex_lab,
                ex_pred,
                epoch=epoch
            )

            inter2_auc, in2_prec, in2_rec, in2_f1, in2_pw, in2_rw, in2_fw = print_metrics_multilabel(
                "Inter_cls",
                ex2_lab,
                ex2_pred,
                epoch=epoch,
                log_interval=5
            )

            inter3_auc, in3_prec, in3_rec, in3_f1, in3_pw, in3_rw, in3_fw = print_metrics_multilabel(
                "Inter_all",
                ex3_lab,
                ex3_pred,
                epoch=epoch,
                log_interval=5
            )

            outer2_auc, ou2_prec, ou2_rec, ou2_f1, ou2_pw, ou2_rw, ou2_fw = print_metrics_multilabel(
                "Outer_cls",
                ou2_lab,
                ou2_pred,
                epoch=epoch,
                log_interval=5
            )

            outer3_auc, ou3_prec, ou3_rec, ou3_f1, ou3_pw, ou3_rw, ou3_fw = print_metrics_multilabel(
                "Outer_all",
                ou3_lab,
                ou3_pred,
                epoch=epoch,
                log_interval=5
            )

            single_test = False

        try:
            if epoch > cfg.inital_freeze_epoch and te_auc > best_auc:
            #if epoch > cfg.inital_freeze_epoch and te_auc > best_auc:
                #best_auc = te_auc  ##################################################################################
                best_auc = te_auc

                name = (
                    f"Best_class_model_{cfg.model_name}_2_"
                    f"{te_auc:.3f}_inter_{inter_auc:.3f}_outer_{outer_auc:.3f}_"
                    f"class_{cfg.n_class3}.pth"
                )

                save_checkpoint(
                    model,
                    optimizer,
                    loss_scaler,
                    epoch,
                    os.path.join(cfg.work_dir, name)
                )

        except Exception as e:
            print("save_error:", e)

        writer.add_scalar("loss/train", tr_loss, epoch)
        writer.add_scalar("loss/test", te_loss, epoch)
        writer.add_scalar("AUC/train_auc", tr_auc, epoch)
        writer.add_scalar("AUC/test_auc", te_auc, epoch)
        writer.add_scalar("seg/train_loss", seg_tr_loss, epoch)  # [ADD]
        writer.add_scalar("seg/val_loss", seg_val_loss, epoch)    # [ADD]
        writer.add_scalar("seg/train_dice", seg_tr_metrics["mean_fg_dice"], epoch)  # [ADD]
        writer.add_scalar("seg/val_dice", seg_val_metrics["mean_fg_dice"], epoch)    # [ADD]
        writer.add_scalar("seg/val_iou", seg_val_metrics["mean_fg_iou"], epoch)      # [ADD]

        try:
            writer.add_scalar("AUC/train_auc2", tr2_auc, epoch)
            writer.add_scalar("AUC/test_auc2", te2_auc, epoch)
            writer.add_scalar("AUC/inter_auc", inter_auc, epoch)
            writer.add_scalar("AUC/outer_auc", outer_auc, epoch)
            writer.add_scalar("lr", optimizer.param_groups[0]["lr"], epoch)
        except Exception:
            pass
        # ====================================================
        # ===== [ADD] save breakpoint every epoch
        # ====================================================
        try:
            checkpoint = {
                "epoch": epoch,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "loss_scaler": loss_scaler.state_dict(),
                "amp_scaler": scaler.state_dict(),
                "scheduler": (
                    scheduler.state_dict()
                    if scheduler is not None else None
                ),
                "best_auc": best_auc,

                # 保存当前训练阶段
                "backbone_frozen": backbone_frozen,
                "backbone_unfrozen_once": backbone_unfrozen_once,
                "backbone_refrozen_once": backbone_refrozen_once,

                # 保存随机状态
                "python_rng_state": random.getstate(),
                "numpy_rng_state": np.random.get_state(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": (
                    torch.cuda.get_rng_state_all()
                    if torch.cuda.is_available() else None
                ),
            }

            # 先写临时文件，避免保存过程中断导致 checkpoint 损坏
            tmp_ckpt_path = last_ckpt_path + ".tmp"

            torch.save(
                checkpoint,
                tmp_ckpt_path
            )



            os.replace(
                tmp_ckpt_path,
                last_ckpt_path
            )


            ###########################
            print(
                f"[Checkpoint] epoch {epoch} saved -> "
                f"{last_ckpt_path}"
            )

            # 2. 额外保存当前epoch权重（文件名包含AUC）
            auc_ckpt_path = os.path.join(
                cfg.work_dir,
                f"checkpoint_{cfg.model_name}_"
                f"test_{te_auc:.4f}_"
                f"inter_{inter_auc:.4f}_"
                f"outer_{outer_auc:.4f}.pth"
            )

            torch.save(checkpoint, auc_ckpt_path)

            print(f"[AUC Checkpoint] saved -> {auc_ckpt_path}")
            ###########################

        except Exception as e:
            print("[Checkpoint save error]:", e)


if __name__ == "__main__":
    cfg = parse_args()
    main(cfg)


# CUDA_VISIBLE_DEVICES=1 python code/train.py --model_name resnet152 --n_class1 2 --n_class2 10 --batch_size 32
# CUDA_VISIBLE_DEVICES=2 python code/train.py --model_name vit_large --n_class1 2 --n_class2 10 --batch_size 32
# CUDA_VISIBLE_DEVICES=3 python code/train.py --model_name swin_large_768 --n_class1 2 --n_class2 10 --batch_size 32
# CUDA_VISIBLE_DEVICES=2 python code/train.py --model_name swin_base --n_class1 2 --n_class2 7 --batch_size 32 --image_size 224
# CUDA_VISIBLE_DEVICES=1 python code/train.py --model_name swin_large --n_class1 2 --n_class2 3 --n_class3 10 --batch_size 32 --image_size 224
