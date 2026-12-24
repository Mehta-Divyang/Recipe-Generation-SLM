# Recipe SLM — Ingredient-Conditioned Recipe Generation

A custom small language model for generating structured recipes from unordered ingredient sets. The model was trained from scratch with PyTorch, then fine-tuned on curated recipe data. Inference runs locally on CPU or CUDA without an external LLM or inference API.

## Overview

- Custom encoder–decoder Transformer with 50,284,544 trainable parameters
- Permutation-invariant recipe predictions with respect to ingredient order; local positions preserve word order within each ingredient
- Autoregressive decoder that generates title, ingredient list and ordered cooking instructions
- Byte-level BPE tokenizer, structured special tokens, mixed precision, EMA, label smoothing and ingredient-token coverage loss
- Greedy, beam, sampling and quality-aware decoding; local Streamlit interface and text export

## Architecture

```mermaid
flowchart TD
    A[Unordered ingredient set] --> B[Byte-level BPE + local ingredient positions]
    B --> C[6-layer ingredient encoder]
    C --> D[6-layer autoregressive decoder]
    E[Previously generated tokens + absolute positions] --> D
    D --> F[Title / Ingredient list / Cooking steps]
```

| Configuration | Value |
|---|---:|
| Trainable parameters | 50,284,544 |
| Encoder / decoder layers | 6 / 6 |
| Hidden dimension | 512 |
| Attention heads | 8 |
| Feed-forward dimension | 2,048 |
| Vocabulary | 12,000 |
| Maximum source / target tokens | 128 / 640 |

Encoder memory is permutation-equivariant to ingredient block permutations, while decoder predictions are invariant to those permutations in evaluation mode (up to floating point differences). Decoder positions preserve procedural ordering. The model has no explicit cooking-state tracker or safety verifier.

## Repository layout

```text
app/                    Streamlit interface
configs/                Model and training configuration
data_preprocessing/     Dataset acquisition, audit and curated split construction
evaluation/             Test loss, generation and ingredient metrics
inference/              Cached generation and decoding strategies
model/                  Custom attention, embeddings and Transformer layers
tokenizer/              BPE training, reuse and structured encoding
training/               Dataset loader, training loop and checkpoint management
tests/                  Lightweight regression checks
.streamlit/             Local application configuration
checkpoints/            Local model weights (ignored)
data/                   Local raw and processed datasets (ignored)
artifacts/base/         Optional local earlier-stage artifacts (ignored)
reports/                Local generated evaluation reports (ignored)
```

Only the latest model implementation is maintained here. Earlier versions are summarized in the training history rather than duplicated as separate source trees.

## Setup

Python 3.12 was used. Create an isolated environment from the repository root (Windows CMD):

```cmd
python -m venv .venv
.venv\Scripts\activate
```

For the original GPU setup (RTX 4050 Laptop GPU, 6 GB VRAM), install the CUDA 12.4 PyTorch wheel; for CPU-only use, use the CPU index instead. Confirm the wheel and driver are compatible with your machine.

```cmd
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

CPU alternative: `python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu`, followed by `python -m pip install -r requirements.txt`.

### Required local inference artifacts

The source repository intentionally **does not distribute** weights, datasets or the trained tokenizer. To run the existing trained model, copy the original matching files from the previous `slm_v3` folder to these exact paths in this repository:

| File | Destination |
|---|---|
| Selected epoch 4 checkpoint | `checkpoints/recipe_slm_v3_finetune/best.pt` |
| Original 12,000-token tokenizer | `tokenizer/artifacts/tokenizer.json` |

The reported checkpoint is the one selected by validation generation score. Use only trusted checkpoints. Re-training a tokenizer changes its token IDs and makes it incompatible with existing weights. No retraining is required to use the already trained model. A new clone cannot reproduce the displayed results until the matching artifacts are installed.

### Run inference

```cmd
python -m streamlit run app/app.py
```

Open `http://localhost:8501`. Enter ingredient names to generate a recipe, choose the decoding method and device, inspect additional ingredient and quantity warnings, and download the result.

Command-line alternative:

```cmd
python -m inference.generate --ingredients "chicken, garlic, tomato, onion" --method quality --device cuda
```

Replace `cuda` with `cpu` if needed. Quality-aware decoding generates and ranks multiple candidates and is slower than beam or greedy decoding.

## Data and training history

| Stage | Train recipes | Validation / test | Model |
|---|---:|---:|---|
| Initial model | 80,000 | 10,000 / 10,000 | 19.05M, scratch training on Food.com |
| Expanded base model | 179,992 | 22,499 / 22,500 | 50.28M, scratch training on expanded Food.com |
| Quality-focused fine-tuning | 45,302 | 2,239 / 2,239 | Same 50.28M architecture, ReciFine and Epicurious plus 5,000 replay recipes |

The final model initialized from the expanded base model's epoch 8 checkpoint. It fine-tuned for five epochs with physical batch 4, gradient accumulation 16, initial learning rate 1e-4, and EMA. Epoch 4 was selected by the validation generation score. Novel records were screened against earlier dataset splits with exact and approximate content signatures; approximate screening does not prove absence of leakage.

### Optional: continue training from existing base artifacts

The current training and preprocessing modules preserve the final-stage pipeline. They require the original base splits and matching base checkpoint/tokenizer for exact continuation. They don't reconstruct the historical Food.com splits from scratch.

Set `RECIPE_BASE_ROOT` to the existing earlier-stage folder (for example the local `slm_v2` directory), or place the matching artifacts under `artifacts/base/` using this layout:

```text
artifacts/base/
├── data/processed/{train,validation,test}.jsonl
├── tokenizer/artifacts/tokenizer.json
└── checkpoints/recipe_slm_v2_corrected/best.pt
```

Review dataset terms before acquisition. ReciFine: https://huggingface.co/datasets/nuhuibrahim/recifine; RecipeNLG: https://recipenlg.cs.put.poznan.pl/dataset; Epicurious redistribution: https://github.com/josephrmartinez/recipe-dataset. Also review the original Food.com data terms. This repository does not establish permission to redistribute any third-party data or trained artifacts commercially.

```cmd
python -m data_preprocessing.dataset_download --accept-research-terms
python -m data_preprocessing.dataset_audit
python -m tokenizer.reuse_tokenizer
python -m data_preprocessing.dataset_prepare
python -m training.train --run-dir checkpoints/continuation
```

If the final processed splits already exist locally, copy them into `data/processed/` and skip dataset preparation. To resume that continuation, use the same flags and run directory with `--resume`. Never overwrite the original trained checkpoint. The previous datasets/checkpoints are not published here.

For a new random-initialization experiment on compatible processed data, use `python -m training.train --from-scratch --run-dir checkpoints/scratch_experiment`. If starting with no tokenizer or weights, `python -m tokenizer.train_tokenizer` trains a new byte-level BPE tokenizer on `data/processed/train.jsonl`; do not use it to replace the tokenizer of existing weights. This optional entry point uses the current final-stage objective and data, not a bit-for-bit recreation of the historical expanded-base run.

## Evaluation

Reported local results for the final epoch 4 checkpoint (RTX 4050 Laptop GPU; mixed input mode, quality-aware decoding):

| Metric | Result |
|---|---:|
| Test loss (2,239 recipes) | 1.6626 |
| Perplexity | 5.2728 |
| Generation samples | 256 |
| Input-list coverage | 86.54% |
| Input ingredient coverage in instructions | 58.75% |
| Generated ingredient list coverage in instructions | 62.33% |
| Reference-relative unexpected extra rate | 45.70% |
| Structural completion | 100% |
| Repeated step rate | 0.10% |
| BLEU-4 | 0.0754 |
| ROUGE-1 / ROUGE-2 / ROUGE-L | 0.4515 / 0.1540 / 0.2662 |
| Average generation latency | 21.25 s |

To evaluate, install the matching test split and checkpoint/tokenizer locally:

```cmd
python -m evaluation.evaluate --split test --method quality --input-mode mixed --samples 256 --device cuda
```

The numbers above are previous training/evaluation logs, not a new benchmark on the cleaned repository. Lexical coverage, reference overlap and structural completion do not establish culinary correctness. Earlier stages used different splits and metric definitions, so no controlled V1–V3 comparison is claimed.

## Limitations and future work

Generated recipes may omit quantities, introduce ingredients, skip preparation steps or contain incorrect procedural dependencies. The UI flags approximate ingredient inconsistencies but does not ensure cooking correctness or food safety. One planned improvement is an explicit recipe planning and ingredient-state mechanism. The current implementation does not contain that mechanism.

## Tests

```cmd
python -m unittest discover -s tests -v
```

The small-model regression tests do not require the trained checkpoint or real recipe data. They require the Python dependencies above. All actual training and inference are performed on the user's local system.
