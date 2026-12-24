import math
import random
import time

from dataclasses import asdict
from itertools import islice
from pathlib import Path

import torch
import torch.nn.functional as F

from tqdm import tqdm

from evaluation.metrics import assess, aggregate, selection_score
from inference.generate import RecipeGenerator
from tokenizer.recipe_tokenizer import RecipeTokenizer


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if v.is_floating_point():
                self.shadow[k].lerp_(v.detach(), 1 - self.decay)
            else:
                self.shadow[k].copy_(v)

    @torch.no_grad()
    def swap(self, model):
        backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(self.shadow)
        return backup

    def load_state_dict(self, state):
        if self.shadow.keys() != state.keys():
            raise ValueError("EMA checkpoint keys differ")
        for key, value in state.items():
            self.shadow[key].copy_(value)


def coverage_loss(logits, labels, coverage_ids, pad_id, instructions_id, special_max=8):
    # Compute only probabilities needed for supplied ingredient tokens.
    # Restrict expected counts to cooking instructions, not title/list.
    norms = torch.logsumexp(logits, dim=-1)
    instruction_mask = (labels == instructions_id).cumsum(dim=1) > 0
    instruction_mask = instruction_mask & (labels >= special_max) & (labels != pad_id)
    losses = []
    for b in range(coverage_ids.size(0)):
        unique = coverage_ids[b][coverage_ids[b] >= special_max].unique()
        if unique.numel() == 0 or not instruction_mask[b].any():
            continue
        selected = logits[b].index_select(-1, unique)
        probs = (selected - norms[b].unsqueeze(-1)).exp()
        mass = (probs * instruction_mask[b].unsqueeze(-1)).sum(0).clamp(max=1.0)
        losses.append(-torch.log(mass + 1e-6).mean())
    return torch.stack(losses).mean() if losses else logits.new_zeros(())



class Trainer:

    def __init__(
        self,
        model,
        train_loader,
        validation_loader,
        config,
        device,
        checkpoint_dir
    ):

        self.model = model
        self.train_loader = train_loader
        self.validation_loader = validation_loader

        self.config = config
        self.device = device

        self.checkpoint_dir = Path(
            checkpoint_dir
        )

        self.checkpoint_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.last_checkpoint = (
            self.checkpoint_dir / "last.pt"
        )

        self.best_checkpoint = (
            self.checkpoint_dir / "best.pt"
        )

        self.amp_enabled = (
            config.mixed_precision
            and device.type == "cuda"
        )

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=config.learning_rate,
            betas=(
                config.beta1,
                config.beta2
            ),
            eps=config.optimizer_eps,
            weight_decay=config.weight_decay
        )

        self.updates_per_epoch = math.ceil(
            len(self.train_loader)
            / config.gradient_accumulation_steps
        )

        self.total_updates = (
            self.updates_per_epoch
            * config.epochs
        )

        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            lr_lambda=self.lr_multiplier
        )

        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=self.amp_enabled
        )

        self.ema = EMA(self.model, config.ema_decay)

        self.state = {
            "epoch": 0,
            "next_batch": 0,
            "global_step": 0,
            "epoch_loss_sum": 0.0,
            "epoch_tokens": 0,
            "best_val_loss": float("inf"),
            "best_generation_score": float("-inf"),
            "bad_epochs": 0,
            "history": []
        }

    def lr_multiplier(self, step):

        warmup = min(
            self.config.warmup_steps,
            max(1, self.total_updates - 1)
        )

        if step < warmup:

            return (step + 1) / warmup

        progress = (
            (step - warmup)
            / max(1, self.total_updates - warmup)
        )

        progress = min(
            max(progress, 0.0),
            1.0
        )

        cosine = 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )

        return (
            self.config.min_lr_ratio
            + (1.0 - self.config.min_lr_ratio)
            * cosine
        )

    def move_batch(self, batch):

        return {
            key: value.to(
                self.device,
                non_blocking=True
            )

            for key, value in batch.items()
        }

    def forward_loss(self, batch, smoothing=None):
        if smoothing is None:
            smoothing = self.config.label_smoothing if self.model.training else 0.0

        with torch.autocast(
            device_type=self.device.type, dtype=torch.float16, enabled=self.amp_enabled
        ):
            logits = self.model(
                source_ids=batch["source_ids"],
                local_position_ids=batch["local_position_ids"],
                ingredient_group_ids=batch["ingredient_group_ids"],
                decoder_input_ids=batch["decoder_input_ids"],
            )

        logits = logits.float()
        labels = batch["labels"]
        pad_id = self.model.config.pad_id
        ce_sum = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), labels.reshape(-1),
            ignore_index=pad_id, reduction="sum", label_smoothing=smoothing
        )
        if self.model.training and self.config.coverage_weight > 0:
            # Preserve the trainer's token-weighted accumulation contract.
            token_count = (labels != pad_id).sum()
            aux = coverage_loss(
                logits, labels, batch["coverage_ids"], pad_id,
                self.model.config.instructions_id
            )
            return ce_sum + self.config.coverage_weight * aux * token_count
        return ce_sum

    def count_tokens(self, batch):

        return int(
            (
                batch["labels"]
                != self.model.config.pad_id
            ).sum().item()
        )

    def atomic_save(self, data, path):

        temporary_path = path.with_suffix(
            ".tmp"
        )

        torch.save(
            data,
            temporary_path
        )

        temporary_path.replace(path)

    def save_checkpoint(self):

        checkpoint = {
            "model_state_dict":
                self.model.state_dict(),

            "optimizer_state_dict":
                self.optimizer.state_dict(),
            "ema_state_dict": self.ema.shadow,

            "scheduler_state_dict":
                self.scheduler.state_dict(),

            "scaler_state_dict":
                self.scaler.state_dict(),

            "model_config":
                asdict(self.model.config),

            "training_config":
                asdict(self.config),

            "training_state":
                self.state,

            "torch_rng_state":
                torch.get_rng_state(),

            "python_rng_state":
                random.getstate(),

            "cuda_rng_state": (
                torch.cuda.get_rng_state_all()

                if self.device.type == "cuda"

                else None
            )
        }

        self.atomic_save(
            checkpoint,
            self.last_checkpoint
        )

    def load_checkpoint(self):

        checkpoint = torch.load(
            self.last_checkpoint,
            map_location="cpu",
            weights_only=True
        )

        if checkpoint["model_config"] != asdict(
            self.model.config
        ):
            raise ValueError(
                "Model configuration differs from checkpoint"
            )

        if checkpoint["training_config"] != asdict(
            self.config
        ):
            raise ValueError(
                "Training configuration differs from checkpoint"
            )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.ema.load_state_dict(checkpoint["ema_state_dict"])

        self.optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

        self.scheduler.load_state_dict(
            checkpoint["scheduler_state_dict"]
        )

        self.scaler.load_state_dict(
            checkpoint["scaler_state_dict"]
        )

        self.state = checkpoint[
            "training_state"
        ]

        torch.set_rng_state(
            checkpoint["torch_rng_state"]
        )

        random.setstate(
            checkpoint["python_rng_state"]
        )

        if (
            self.device.type == "cuda"
            and checkpoint["cuda_rng_state"] is not None
        ):

            torch.cuda.set_rng_state_all(
                checkpoint["cuda_rng_state"]
            )

        print(
            f"Resuming epoch "
            f"{self.state['epoch'] + 1}, "
            f"batch {self.state['next_batch']:,}"
        )

    def save_best_model(self, epoch, val_loss, generation_metrics):

        checkpoint = {
            "model_state_dict":
                self.ema.shadow,

            "model_config":
                asdict(self.model.config),

            "epoch":
                epoch,

            "validation_loss":
                val_loss,
            "generation_metrics": generation_metrics,
            "model_type": "slm_v3"
        }

        self.atomic_save(
            checkpoint,
            self.best_checkpoint
        )

    def train_epoch(self, epoch):

        self.model.train()

        self.train_loader.batch_sampler.set_epoch(epoch)
        self.train_loader.dataset.set_epoch(epoch)

        start_batch = self.state["next_batch"]

        iterator = iter(
            self.train_loader
        )

        for _ in range(start_batch):
            next(iterator)

        progress = tqdm(
            total=len(self.train_loader),
            initial=start_batch,
            desc=f"Epoch {epoch + 1}/{self.config.epochs}",
            unit="batch"
        )

        try:

            while True:

                window = list(
                    islice(
                        iterator,
                        self.config.gradient_accumulation_steps
                    )
                )

                if not window:
                    break

                window_tokens = sum(
                    self.count_tokens(batch)
                    for batch in window
                )

                if window_tokens == 0:
                    raise ValueError(
                        "Accumulation window has no target tokens"
                    )

                self.optimizer.zero_grad(
                    set_to_none=True
                )

                window_loss = torch.zeros(
                    (),
                    device=self.device,
                    dtype=torch.float32
                )

                for cpu_batch in window:

                    batch = self.move_batch(
                        cpu_batch
                    )

                    loss_sum = self.forward_loss(
                        batch
                    )

                    loss = (
                        loss_sum / window_tokens
                    )

                    self.scaler.scale(
                        loss
                    ).backward()

                    window_loss += loss_sum.detach()

                    del batch, loss, loss_sum

                loss_value = window_loss.item()

                if not math.isfinite(loss_value):

                    self.optimizer.zero_grad(
                        set_to_none=True
                    )

                    raise FloatingPointError(
                        "Non-finite training loss"
                    )

                self.scaler.unscale_(
                    self.optimizer
                )

                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    max_norm=self.config.grad_clip
                )

                previous_scale = (
                    self.scaler.get_scale()
                )

                self.scaler.step(
                    self.optimizer
                )

                self.scaler.update()

                updated_scale = (
                    self.scaler.get_scale()
                )

                if updated_scale >= previous_scale:

                    self.ema.update(self.model)
                    self.scheduler.step()

                    self.state["global_step"] += 1

                self.optimizer.zero_grad(
                    set_to_none=True
                )

                self.state["next_batch"] += len(
                    window
                )

                self.state["epoch_loss_sum"] += (
                    loss_value
                )

                self.state["epoch_tokens"] += (
                    window_tokens
                )

                running_loss = (
                    self.state["epoch_loss_sum"]
                    / self.state["epoch_tokens"]
                )

                progress.update(
                    len(window)
                )

                metrics = {
                    "loss": f"{running_loss:.4f}",

                    "lr": (
                        f"{self.optimizer.param_groups[0]['lr']:.2e}"
                    )
                }

                if self.device.type == "cuda":

                    peak_memory = (
                        torch.cuda.max_memory_allocated()
                        / 1024 ** 3
                    )

                    metrics["VRAM"] = (
                        f"{peak_memory:.2f} GB"
                    )

                progress.set_postfix(
                    metrics
                )

                completed_windows = math.ceil(
                    self.state["next_batch"]
                    / self.config.gradient_accumulation_steps
                )

                if (
                    completed_windows
                    % self.config.checkpoint_interval == 0
                ):

                    self.save_checkpoint()

        finally:

            progress.close()

        return (
            self.state["epoch_loss_sum"]
            / self.state["epoch_tokens"]
        )

    @torch.inference_mode()
    def validate(self):

        self.model.eval()

        total_loss = torch.zeros(
            (),
            device=self.device,
            dtype=torch.float32
        )

        total_tokens = 0

        for cpu_batch in tqdm(
            self.validation_loader,
            desc="Validation",
            unit="batch"
        ):

            total_tokens += self.count_tokens(
                cpu_batch
            )

            batch = self.move_batch(
                cpu_batch
            )

            loss_sum = self.forward_loss(
                batch
            )

            total_loss += loss_sum

        average_loss = (
            total_loss.item() / total_tokens
        )

        if not math.isfinite(average_loss):

            raise FloatingPointError(
                "Non-finite validation loss"
            )

        return average_loss

    @torch.inference_mode()
    def validate_generation(self):
        self.model.eval()
        generator = RecipeGenerator.__new__(RecipeGenerator)
        generator.model = self.model
        generator.config = self.model.config
        generator.tokenizer = RecipeTokenizer()
        generator.device = self.device
        generator.use_cache = True

        dataset = self.validation_loader.dataset
        indices = random.Random(self.config.seed).sample(
            range(len(dataset)), min(self.config.validation_generation_samples, len(dataset))
        )
        outcomes = []
        # A fixed inexpensive greedy sample for early stopping. Final
        # metrics use the actual deployed decoding configuration.
        for i in tqdm(indices, desc="Validation generation"):
            supplied, reference = dataset.get_ingredients(i)
            recipe = generator.generate(supplied, method="greedy", max_new_tokens=self.model.config.max_tgt_len - 1)
            outcomes.append(assess(supplied, reference, recipe))
        return aggregate(outcomes)

    def fit(self, resume=False):

        if resume:

            self.load_checkpoint()

        else:

            self.save_checkpoint()

        while self.state["epoch"] < self.config.epochs:

            if (
                self.state["bad_epochs"]
                >= self.config.early_stopping_patience
            ):
                print("Early stopping triggered.")
                break

            epoch = self.state["epoch"]

            start_time = time.time()

            if self.device.type == "cuda":

                torch.cuda.reset_peak_memory_stats()

            train_loss = self.train_epoch(
                epoch
            )

            backup = self.ema.swap(self.model)
            try:
                val_loss = self.validate()
                generation_metrics = self.validate_generation()
            finally:
                self.model.load_state_dict(backup)
                del backup

            gen_score = selection_score(generation_metrics)

            val_perplexity = (
                math.exp(val_loss)
                if val_loss < 700
                else float("inf")
            )

            elapsed_minutes = (
                time.time() - start_time
            ) / 60

            previous_best_loss = self.state["best_val_loss"]
            self.state["best_val_loss"] = min(previous_best_loss, val_loss)
            improved = gen_score > self.state["best_generation_score"]
            if improved:
                self.state["best_generation_score"] = gen_score
                self.save_best_model(epoch + 1, val_loss, generation_metrics)
            if improved or val_loss < previous_best_loss:
                self.state["bad_epochs"] = 0
            else:
                self.state["bad_epochs"] += 1

            self.state["history"].append({
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "validation_loss": val_loss,
                "generation_metrics": generation_metrics,
                "generation_score": gen_score,
                "validation_perplexity": val_perplexity,
                "elapsed_minutes": elapsed_minutes
            })

            print(
                f"\nEpoch {epoch + 1}"
                f"/{self.config.epochs}"
            )

            print(f"Train objective (smoothed CE + coverage): {train_loss:.4f}")
            print(f"Validation loss: {val_loss:.4f}")

            print(f"Validation ingredient coverage: {generation_metrics['ingredient_coverage']:.2%}")
            print(f"Validation input-list coverage: {generation_metrics['input_list_coverage']:.2%}")
            print(f"Validation unexpected extra rate: {generation_metrics['unexpected_extra_ingredient_rate']:.2%}")
            print(f"Validation generation score: {gen_score:.4f}")

            print(
                f"Validation perplexity: "
                f"{val_perplexity:.2f}"
            )

            print(
                f"Epoch time: "
                f"{elapsed_minutes:.2f} minutes"
            )

            if improved:

                print(
                    f"Best model saved: "
                    f"{self.best_checkpoint}"
                )

            self.state["epoch"] += 1
            self.state["next_batch"] = 0
            self.state["epoch_loss_sum"] = 0.0
            self.state["epoch_tokens"] = 0

            self.save_checkpoint()

        print("\nTraining finished.")

        print(
            f"Best validation loss: "
            f"{self.state['best_val_loss']:.4f}"
        )

        print(
            f"Best model: {self.best_checkpoint}"
        )