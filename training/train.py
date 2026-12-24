import argparse
import random

from pathlib import Path
from dataclasses import replace, asdict

import torch

from configs.config import (
    PROJECT_ROOT,
    MODEL_CONFIG,
    TRAINING_CONFIG,
    RUN_DIR, DATA_DIR, TOKENIZER_PATH, V2_TOKENIZER_PATH, V2_CHECKPOINT, V2_ROOT
)

from model.transformer import RecipeTransformer

from training.dataset import create_dataloader
from training.trainer import Trainer


def parse_arguments():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=int,
        default=TRAINING_CONFIG.epochs
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=TRAINING_CONFIG.batch_size
    )

    parser.add_argument(
        "--accumulation-steps",
        type=int,
        default=(
            TRAINING_CONFIG
            .gradient_accumulation_steps
        )
    )

    parser.add_argument(
        "--resume",
        action="store_true"
    )

    parser.add_argument(
        "--run-dir",
        type=Path,
        default=RUN_DIR
    )

    parser.add_argument("--init-checkpoint", type=Path, default=None, help="Compatible base checkpoint; not used with --resume")
    parser.add_argument("--from-scratch", action="store_true", help="Random initialization for a new experiment using the current dataset")
    parser.add_argument("--learning-rate", type=float, default=TRAINING_CONFIG.learning_rate)
    parser.add_argument("--num-workers", type=int, default=TRAINING_CONFIG.num_workers)
    return parser.parse_args()


def set_seed(seed):

    random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():

        torch.cuda.manual_seed_all(seed)


def main():

    args = parse_arguments()

    config = replace(
        TRAINING_CONFIG,

        epochs=args.epochs,
        learning_rate=args.learning_rate,
        num_workers=args.num_workers,

        batch_size=args.batch_size,

        gradient_accumulation_steps=(
            args.accumulation_steps
        )
    )

    if min(
        config.epochs,
        config.batch_size,
        config.gradient_accumulation_steps
    ) <= 0:

        raise ValueError(
            "Training arguments must be positive"
        )

    if config.learning_rate <= 0:
        raise ValueError("Learning rate must be positive")

    if args.resume and args.init_checkpoint is not None:
        raise ValueError("--resume and --init-checkpoint cannot be combined")

    if args.from_scratch and (args.resume or args.init_checkpoint is not None):
        raise ValueError("--from-scratch cannot be combined with --resume or --init-checkpoint")
    if args.from_scratch and args.run_dir.resolve() == RUN_DIR.resolve():
        raise ValueError("Use a separate --run-dir for a from-scratch experiment")

    for split in ("train", "validation", "test"):
        if not (DATA_DIR / f"{split}.jsonl").is_file():
            raise FileNotFoundError("V3 curated data is not ready. Complete preprocessing before training.")

    if not TOKENIZER_PATH.is_file():
        raise FileNotFoundError("Install the matching tokenizer; for new scratch training only, use python -m tokenizer.train_tokenizer")

    if not args.resume and not args.from_scratch:
        if not V2_TOKENIZER_PATH.is_file():
            raise FileNotFoundError(f"Matching base tokenizer required: {V2_TOKENIZER_PATH}. Set RECIPE_BASE_ROOT if necessary.")
        if TOKENIZER_PATH.read_bytes() != V2_TOKENIZER_PATH.read_bytes():
            raise ValueError("V3 tokenizer must be byte-identical to the V2 tokenizer")

    if config.num_workers < 0:
        raise ValueError("Worker count must be nonnegative")

    if not torch.cuda.is_available():

        raise RuntimeError(
            "CUDA GPU is required for full training"
        )

    last_checkpoint = (
        args.run_dir / "last.pt"
    )

    if args.resume and not last_checkpoint.exists():

        raise FileNotFoundError(
            last_checkpoint
        )

    if (last_checkpoint.exists() or (args.run_dir / "best.pt").exists()) and not args.resume:

        raise FileExistsError(
            "Existing training checkpoint found. "
            "Use --resume or a new --run-dir."
        )

    if args.run_dir.resolve().is_relative_to(V2_ROOT.resolve()):
        raise ValueError("V3 cannot write into V2 checkpoints")

    set_seed(config.seed)

    device = torch.device("cuda")

    model = RecipeTransformer(
        MODEL_CONFIG
    ).to(device)

    if args.from_scratch:
        print("Initialized from random weights (new experiment)")
    elif not args.resume:
        checkpoint_path = args.init_checkpoint or V2_CHECKPOINT
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint.get("model_config") != asdict(MODEL_CONFIG):
            raise ValueError("V2 checkpoint architecture differs from V3 model")
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        print(f"Initialized from: {checkpoint_path}")
        print(f"Source epoch: {checkpoint.get('epoch', 'unknown')}")
        del checkpoint

    print(
        f"GPU: {torch.cuda.get_device_name(0)}"
    )

    print(
        f"Total VRAM: "
        f"{torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.2f} GB"
    )

    print(
        f"Trainable parameters: "
        f"{model.count_parameters():,}"
    )

    print(
        f"Physical batch size: "
        f"{config.batch_size}"
    )

    print(
        f"Effective batch size: "
        f"{config.batch_size * config.gradient_accumulation_steps}"
    )

    print(
        f"Training epochs: {config.epochs}"
    )

    train_loader = create_dataloader(
        split="train",
        batch_size=config.batch_size,
        config=config
    )

    validation_loader = create_dataloader(
        split="validation",
        batch_size=config.batch_size,
        config=config
    )

    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        validation_loader=validation_loader,
        config=config,
        device=device,
        checkpoint_dir=args.run_dir
    )

    print(
        f"\nOptimizer updates per epoch: "
        f"{trainer.updates_per_epoch:,}"
    )

    print(
        f"Planned optimizer updates: "
        f"{trainer.total_updates:,}"
    )

    trainer.fit(
        resume=args.resume
    )


if __name__ == "__main__":
    main()