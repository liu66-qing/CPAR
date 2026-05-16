"""
Training script for CPAR-MedSeg.
Supports: Base (no CPAR), Base+CPAR, and ablation variants.
"""
import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.amp import GradScaler, autocast

from src.model import CPARSegModel
from src.loss import SegmentationLoss, CPARLoss
from src.dataset import MedSegDataset


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_text_embeddings(text_labels, text_encoder, device):
    """Get text embeddings from BiomedCLIP (or fallback to random)."""
    if text_encoder is not None:
        with torch.no_grad():
            embeddings = text_encoder(text_labels)
        return embeddings.to(device)
    return torch.randn(len(text_labels), 512, device=device)


def train_one_epoch(model, dataloader, seg_loss_fn, cpar_loss_fn, optimizer,
                    scaler, device, config, text_encoder=None):
    model.train()
    total_loss = 0
    total_seg = 0
    total_cpar = 0
    n_batches = 0

    prompt_types = config["prompt_types"]
    use_cpar = config["lambda_cpar"] > 0
    prompt_dropout = config.get("prompt_dropout", 0.0)

    for batch in dataloader:
        image = batch["image"].float().to(device)
        mask = batch["mask"].float().to(device)
        point = batch["point"].float().to(device)
        box = batch["box"].float().to(device)
        text_labels = batch["text_label"]
        has_target = batch["has_target"].float().to(device)

        # Skip samples without target
        valid = has_target > 0
        if valid.sum() == 0:
            continue
        image = image[valid]
        mask = mask[valid]
        point = point[valid]
        box = box[valid]
        text_labels = [t for t, v in zip(text_labels, valid) if v]

        text_emb = get_text_embeddings(text_labels, text_encoder, device)

        optimizer.zero_grad()

        with autocast("cuda"):
            logits_all = []
            seg_loss_total = torch.tensor(0.0, device=device)

            # Decide which prompts to use (ensure >=2 when CPAR active)
            active_types = []
            for ptype in prompt_types:
                if prompt_dropout > 0 and random.random() < prompt_dropout:
                    continue
                active_types.append(ptype)
            if use_cpar and len(active_types) < 2:
                active_types = random.sample(prompt_types, 2)
            if len(active_types) == 0:
                active_types = [random.choice(prompt_types)]

            for ptype in active_types:
                if ptype == "point":
                    logits = model(image, "point", point)
                elif ptype == "box":
                    logits = model(image, "box", box)
                elif ptype == "text":
                    logits = model(image, "text", text_emb)
                else:
                    continue

                seg_loss_total = seg_loss_total + seg_loss_fn(logits, mask)
                logits_all.append(logits)

            seg_loss_total = seg_loss_total / len(logits_all)

            # CPAR loss
            cpar_loss = torch.tensor(0.0, device=device)
            if use_cpar and len(logits_all) >= 2:
                cpar_loss = cpar_loss_fn(logits_all)

            loss = seg_loss_total + config["lambda_cpar"] * cpar_loss

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        total_seg += seg_loss_total.item()
        total_cpar += cpar_loss.item()
        n_batches += 1

    return {
        "loss": total_loss / max(n_batches, 1),
        "seg_loss": total_seg / max(n_batches, 1),
        "cpar_loss": total_cpar / max(n_batches, 1),
    }


@torch.no_grad()
def evaluate(model, dataloader, device, text_encoder=None):
    model.eval()
    results = {"point": [], "box": [], "text": []}

    for batch in dataloader:
        image = batch["image"].float().to(device)
        mask = batch["mask"].float().to(device)
        point = batch["point"].float().to(device)
        box = batch["box"].float().to(device)
        text_labels = batch["text_label"]
        has_target = batch["has_target"].float().to(device)

        valid = has_target > 0
        if valid.sum() == 0:
            continue
        image = image[valid]
        mask = mask[valid]
        point = point[valid]
        box = box[valid]
        text_labels = [t for t, v in zip(text_labels, valid) if v]
        text_emb = get_text_embeddings(text_labels, text_encoder, device)

        for ptype, pdata in [("point", point), ("box", box), ("text", text_emb)]:
            logits = model(image, ptype, pdata)
            pred = (torch.sigmoid(logits) > 0.5).float()
            dice = compute_dice(pred, mask)
            results[ptype].extend(dice.cpu().tolist())

    metrics = {}
    for ptype in results:
        if results[ptype]:
            metrics[f"dice_{ptype}"] = np.mean(results[ptype])
    if metrics:
        metrics["dice_mean"] = np.mean(list(metrics.values()))
        metrics["dice_worst"] = min(metrics.values())
        metrics["dice_std"] = np.std([metrics[f"dice_{p}"] for p in ["point", "box", "text"] if f"dice_{p}" in metrics])
    return metrics


def compute_dice(pred, target):
    pred_flat = pred.flatten(1)
    target_flat = target.flatten(1)
    intersection = (pred_flat * target_flat).sum(1)
    return (2 * intersection + 1) / (pred_flat.sum(1) + target_flat.sum(1) + 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    with open(args.config) as f:
        config = json.load(f)

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    set_seed(config.get("seed", 42))

    # Dataset
    train_ds = MedSegDataset(
        data_dir=config["data_dir"],
        dataset_name=config["dataset"],
        split="train",
        label_fraction=config.get("label_fraction", 1.0),
        patch_size=tuple(config.get("patch_size", [96, 96, 96])),
        seed=config.get("seed", 42),
    )
    val_ds = MedSegDataset(
        data_dir=config["data_dir"],
        dataset_name=config["dataset"],
        split="val",
        patch_size=tuple(config.get("patch_size", [96, 96, 96])),
    )

    train_loader = DataLoader(train_ds, batch_size=config["batch_size"],
                              shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=config["batch_size"],
                            shuffle=False, num_workers=4, pin_memory=True)

    # Model
    model = CPARSegModel(
        in_channels=1,
        base_channels=config.get("base_channels", 32),
        num_levels=config.get("num_levels", 4),
        prompt_dim=config.get("prompt_dim", 256),
        num_prompt_tokens=config.get("num_prompt_tokens", 4),
        spatial_dim=3,
        text_embed_dim=config.get("text_embed_dim", 512),
    ).to(device)

    # Loss
    seg_loss_fn = SegmentationLoss()
    cpar_loss_fn = CPARLoss(temperature=config.get("temperature", 1.0))

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.get("lr", 1e-4),
        weight_decay=config.get("weight_decay", 1e-5),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["epochs"]
    )
    scaler = GradScaler("cuda")

    # Training loop
    save_dir = Path(config.get("save_dir", "checkpoints")) / config["exp_name"]
    save_dir.mkdir(parents=True, exist_ok=True)

    best_worst_dice = 0
    for epoch in range(config["epochs"]):
        train_metrics = train_one_epoch(
            model, train_loader, seg_loss_fn, cpar_loss_fn,
            optimizer, scaler, device, config
        )
        scheduler.step()

        val_metrics = {}
        if (epoch + 1) % config.get("eval_every", 5) == 0:
            val_metrics = evaluate(model, val_loader, device)
            worst_dice = val_metrics.get("dice_worst", 0)
            if worst_dice > best_worst_dice:
                best_worst_dice = worst_dice
                torch.save(model.state_dict(), save_dir / "best.pth")

        print(f"Epoch {epoch+1}/{config['epochs']} | "
              f"Loss: {train_metrics['loss']:.4f} | "
              f"Seg: {train_metrics['seg_loss']:.4f} | "
              f"CPAR: {train_metrics['cpar_loss']:.4f} | "
              f"Val: {val_metrics}")

    # Save final
    torch.save(model.state_dict(), save_dir / "final.pth")
    with open(save_dir / "metrics.json", "w") as f:
        json.dump({"best_worst_dice": best_worst_dice}, f)


if __name__ == "__main__":
    main()
