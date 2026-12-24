import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
V2_ROOT = Path(os.environ.get("RECIPE_BASE_ROOT", str(PROJECT_ROOT / "artifacts" / "base"))).expanduser().resolve()
V2_TOKENIZER_PATH = V2_ROOT / "tokenizer" / "artifacts" / "tokenizer.json"
V2_CHECKPOINT = V2_ROOT / "checkpoints" / "recipe_slm_v2_corrected" / "best.pt"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_DIR = PROJECT_ROOT / "data" / "processed"
TOKENIZER_PATH = PROJECT_ROOT / "tokenizer" / "artifacts" / "tokenizer.json"
RUN_DIR = PROJECT_ROOT / "checkpoints" / "recipe_slm_v3_finetune"

@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 12000
    d_model: int = 512
    num_heads: int = 8
    num_encoder_layers: int = 6
    num_decoder_layers: int = 6
    d_ff: int = 2048
    max_src_len: int = 128
    max_tgt_len: int = 640
    dropout: float = 0.15
    layer_norm_eps: float = 1e-5
    pad_id: int = 0
    unk_id: int = 1
    bos_id: int = 2
    eos_id: int = 3
    sep_id: int = 4
    title_id: int = 5
    instructions_id: int = 6
    step_id: int = 7
    local_encoder_layers: int = 1

@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    batch_size: int = 4
    gradient_accumulation_steps: int = 16
    num_workers: int = 0
    bucket_size: int = 512
    epochs: int = 5
    learning_rate: float = 1e-4
    min_lr_ratio: float = 0.05
    warmup_steps: int = 200
    weight_decay: float = 0.05
    beta1: float = 0.9
    beta2: float = 0.98
    optimizer_eps: float = 1e-8
    grad_clip: float = 1.0
    mixed_precision: bool = True
    early_stopping_patience: int = 4
    checkpoint_interval: int = 100
    label_smoothing: float = 0.1
    ema_decay: float = 0.999
    coverage_weight: float = 0.05
    subset_probability: float = 0.35
    validation_generation_samples: int = 256

MODEL_CONFIG = ModelConfig()
TRAINING_CONFIG = TrainingConfig()
