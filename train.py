"""
Fine-tune PrithviChangeDetector on the osapiens Makeathon 2026 challenge data.

Model
-----
  Dual backbone: Prithvi-100M (NASA ViT, frozen) + ResNet-50 (ImageNet, trainable)
  Features concatenated at 14×14 patch grid → Progressive decoder → 224×224 change map
  AEF pixel MLP blended with learned gate (sigmoid(gate)×Prithvi + (1−gate)×AEF)

Loss
----
  Noise-robust Symmetric Cross Entropy + Dice (75% Dice weight)
  Dice directly optimises IoU — the competition metric
  Symmetric CE is robust to wrong RADD/GLAD weak labels
  Label smoothing (eps=0.05) prevents overconfidence on noisy positives
  pos_weight=2.0 balances FP/FN cost without aggressively chasing recall

Usage
-----
    # Phase 1: LoRA only, AEF embeddings as training signal
    python train.py --epochs 15 --lr 3e-4 --patches-per-tile 32 --aef-embed-dim 64

    # Phase 2: unfreeze last 2 Prithvi blocks, lower lr
    python train.py --epochs 10 --lr 1e-4 --unfreeze-blocks 2 --aef-embed-dim 64 \\
                    --output checkpoints/aef_phase2.pt

    # Resume interrupted training
    python train.py --resume --aef-embed-dim 64 --output checkpoints/aef_phase1.pt

    # Custom
    python train.py --epochs 20 --batch-size 8 --patch-size 256 --patches-per-tile 32

Speed notes
-----------
  First run  : reads all TIF files, reprojects labels → saves .tile_cache/*.npz
  Later runs : loads from cache — startup goes from ~3 min → ~10 seconds
  --resume   : continues from last saved epoch checkpoint, no wasted work
"""
from __future__ import annotations

import argparse
import logging
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*cadam32bit.*")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fine-tune Prithvi-100M on local tiles",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data-dir", default="./data/makeathon-challenge")
    p.add_argument("--label-sources", nargs="+", default=["radd", "gladl", "glads2"],
                   choices=["radd", "gladl", "glads2"])
    p.add_argument("--baseline-year",   type=int,   default=2020)
    p.add_argument("--current-year",    type=int,   default=2023)
    p.add_argument("--patch-size",      type=int,   default=256)
    p.add_argument("--patches-per-tile",type=int,   default=16)
    p.add_argument("--epochs",          type=int,   default=10)
    p.add_argument("--batch-size",      type=int,   default=4)
    p.add_argument("--lr",              type=float, default=1e-4)
    p.add_argument("--output", default="checkpoints/prithvi_eudr_local.pt")
    p.add_argument("--no-lora", action="store_true",
                   help="Train full model instead of LoRA adapters only")
    p.add_argument("--unfreeze-blocks", type=int, default=0, metavar="N",
                   help="Unfreeze last N backbone transformer blocks in addition to LoRA "
                        "(0=LoRA only ~1%%, 6=~50%% trainable). Backbone blocks train at "
                        "10x lower LR to avoid overwriting NASA pre-training.")
    p.add_argument("--aef-embed-dim", type=int, default=64,
                   help="AEF embedding dimension (0 to disable AEF fusion)")
    p.add_argument("--resume", action="store_true",
                   help="Resume from the last epoch checkpoint in checkpoints/")
    return p.parse_args()


def _epoch_ckpt(output: Path, epoch: int) -> Path:
    """Path for the per-epoch checkpoint file."""
    return output.parent / f"{output.stem}_epoch{epoch:02d}.pt"


def _find_last_epoch_ckpt(output: Path) -> tuple[Path, int] | None:
    """Return (checkpoint_path, epoch_number) of the latest saved epoch, or None."""
    import re
    pattern = re.compile(rf"^{re.escape(output.stem)}_epoch(\d+)\.pt$")
    best_epoch, best_path = -1, None
    for p in output.parent.glob(f"{output.stem}_epoch*.pt"):
        m = pattern.match(p.name)
        if m:
            epoch = int(m.group(1))
            if epoch > best_epoch:
                best_epoch, best_path = epoch, p
    return (best_path, best_epoch) if best_path else None


def main() -> None:
    args = parse_args()

    # ── Validate data ──────────────────────────────────────────────────────────
    data_root = Path(args.data_dir)
    if (data_root / "makeathon-challenge").exists():
        data_root = data_root / "makeathon-challenge"
    for sub, sensor in [("sentinel-2/train", "sentinel-2"), ("labels/train", "labels")]:
        if not (data_root / sub).exists():
            log.error("Missing: %s", data_root / sub)
            log.error("Run: python download_data.py --sensors %s", sensor)
            sys.exit(1)

    # ── Import model ───────────────────────────────────────────────────────────
    log.info("Loading model …")
    sys.path.insert(0, str(Path(__file__).parent / "src"))
    try:
        import torch
        from eudr.models.change_detector import PrithviChangeDetector
        from eudr.models.fine_tuning import FineTuner
        from eudr.training.dataset import LocalTileDataset
        from torch.utils.data import DataLoader
    except ImportError as exc:
        log.error("Import failed: %s", exc)
        sys.exit(1)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Detect AEF embeddings ──────────────────────────────────────────────────
    aef_dir = data_root / "aef-embeddings" / "train"
    aef_embed_dim = args.aef_embed_dim
    if aef_embed_dim > 0 and not (aef_dir.exists() and any(aef_dir.glob("*.tiff"))):
        log.warning("AEF embeddings not found at %s — disabling AEF fusion", aef_dir)
        aef_embed_dim = 0
    log.info("AEF embed dim: %d", aef_embed_dim)

    # ── Build model ────────────────────────────────────────────────────────────
    model = PrithviChangeDetector(freeze_backbone=not args.no_lora, aef_embed_dim=aef_embed_dim)
    if not args.no_lora:
        model.apply_lora()
        if args.unfreeze_blocks > 0:
            model.unfreeze_last_blocks(args.unfreeze_blocks)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total     = sum(p.numel() for p in model.parameters())
    log.info("Trainable params: %s / %s  (%.1f%%)", f"{trainable:,}", f"{total:,}",
             100 * trainable / total)

    tuner = FineTuner(model, learning_rate=args.lr)

    # ── Resume from checkpoint if requested ───────────────────────────────────
    start_epoch = 1
    if args.resume:
        result = _find_last_epoch_ckpt(output_path)
        if result:
            ckpt_path, last_epoch = result
            log.info("Resuming from epoch %d checkpoint: %s", last_epoch, ckpt_path)
            state = torch.load(ckpt_path, map_location=model._device)
            model.load_state_dict(state["model_state_dict"], strict=False)
            tuner.optimizer.load_state_dict(state["optimizer_state_dict"])
            start_epoch = last_epoch + 1
            if start_epoch > args.epochs:
                log.info("Already completed %d epochs. Done.", last_epoch)
                return
        else:
            log.warning("--resume set but no epoch checkpoint found — starting fresh")

    # ── Build dataset (uses cache after first run) ─────────────────────────────
    log.info("Building dataset …")
    dataset = LocalTileDataset(
        data_dir=args.data_dir,
        label_sources=tuple(args.label_sources),
        baseline_year=args.baseline_year,
        current_year=args.current_year,
        patch_size=args.patch_size,
        patches_per_tile=args.patches_per_tile,
        augment=True,
        aef_embed_dim=aef_embed_dim,
    )
    def _collate(batch):
        """Custom collate that handles None AEF tensors (tiles missing embeddings)."""
        from torch.utils.data.dataloader import default_collate
        t1s, t2s, labels, specs, aef_t1s, aef_t2s = zip(*batch)
        out = list(default_collate(list(zip(t1s, t2s, labels, specs))))
        # AEF: if ANY sample in the batch lacks AEF, drop AEF for the whole batch
        if all(a is not None for a in aef_t1s):
            import torch as _torch
            out.append(_torch.stack(list(aef_t1s)))
            out.append(_torch.stack(list(aef_t2s)))
        else:
            out.append(None)
            out.append(None)
        return out

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        drop_last=False, collate_fn=_collate)

    # ── Training loop with per-epoch checkpointing ────────────────────────────
    log.info("Training epochs %d–%d …", start_epoch, args.epochs)
    model.train()
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_loss = tuner._train_epoch(loader, epoch)
        log.info("  Epoch %d/%d — loss: %.4f", epoch, args.epochs, epoch_loss)

        # Save per-epoch checkpoint so --resume can pick up from here
        ckpt = _epoch_ckpt(output_path, epoch)
        torch.save({
            "epoch": epoch,
            "model_state_dict":     model.state_dict(),
            "optimizer_state_dict": tuner.optimizer.state_dict(),
            "loss": epoch_loss,
        }, ckpt)
        log.info("  Checkpoint saved: %s", ckpt.name)

    # ── Save final model ───────────────────────────────────────────────────────
    torch.save({
        "model_state_dict":     model.state_dict(),
        "optimizer_state_dict": tuner.optimizer.state_dict(),
    }, output_path)
    log.info("Final checkpoint: %s", output_path)
    log.info("To evaluate: python evaluate.py --no-temporal --out results_trained.json")
    log.info("To submit:   python submit.py")


if __name__ == "__main__":
    main()
