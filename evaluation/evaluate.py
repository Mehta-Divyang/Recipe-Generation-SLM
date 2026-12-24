import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from nltk.translate.bleu_score import corpus_bleu
from rouge_score import rouge_scorer
from tqdm import tqdm

from configs.config import PROJECT_ROOT, RUN_DIR
from evaluation.metrics import assess, aggregate, words, selection_score
from inference.generate import RecipeGenerator
from training.dataset import create_dataloader

@torch.inference_mode()
def evaluate_loss(model, loader, device):
    total_loss = 0.0
    total_tokens = 0
    for batch in tqdm(loader, desc="Evaluating loss"):
        batch = {k:v.to(device, non_blocking=True) for k,v in batch.items()}
        labels = batch.pop("labels")
        batch.pop("coverage_ids", None)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type=="cuda"):
            logits = model(**batch)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), labels.reshape(-1),
                               reduction="sum", ignore_index=model.config.pad_id)
        total_loss += loss.item()
        total_tokens += (labels != model.config.pad_id).sum().item()
    loss = total_loss / total_tokens
    return {"loss": loss, "perplexity": math.exp(loss), "evaluated_tokens": total_tokens,
            "evaluated_recipes": len(loader.dataset)}

def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    parser.add_argument("--method", choices=["auto", "greedy", "beam", "sample", "quality"], default="auto")
    parser.add_argument("--input-mode", choices=["full", "subset", "mixed"], default="mixed")
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--checkpoint", type=Path, default=RUN_DIR / "best.pt")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-loss", action="store_true")
    args = parser.parse_args()
    if args.samples <= 0 or args.batch_size <= 0:
        raise ValueError("Samples and batch size must be positive")

    torch.manual_seed(42)
    generator = RecipeGenerator(args.checkpoint, device=args.device)
    device = generator.device
    loader = create_dataloader(args.split, batch_size=args.batch_size, input_mode=args.input_mode)
    dataset = loader.dataset
    report_dir = PROJECT_ROOT / "reports" / "evaluation"
    report_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.split}_{args.input_mode}_{args.method}"
    result = {"split": args.split, "input_mode": args.input_mode, "method": args.method,
              "checkpoint": str(args.checkpoint), "eligible_recipes": len(dataset), "overlength_skipped": dataset.skipped, "invalid_token_records": dataset.skipped_invalid}
    if not args.skip_loss:
        result["language_model"] = evaluate_loss(generator.model, loader, device)
        print(result["language_model"])

    indices = random.Random(42).sample(range(len(dataset)), min(args.samples, len(dataset)))
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    rows, references, predictions, latencies = [], [], [], []
    def method_for(supplied):
        return ("quality" if len(supplied) <= 4 else "beam") if args.method == "auto" else args.method

    if indices:
        warmup, _ = dataset.get_ingredients(indices[0])
        generator.generate(warmup, method=method_for(warmup))
        torch.manual_seed(42)

    with (report_dir / f"{prefix}_predictions.jsonl").open("w", encoding="utf-8") as file:
        for i in tqdm(indices, desc="Generating"):
            supplied, complete = dataset.get_ingredients(i)
            recipe_id, _, _, _, target, _ = dataset.samples[i]
            reference = generator.tokenizer.decode_target(target)
            synchronize(device)
            start = time.perf_counter()
            prediction = generator.generate(supplied, method=method_for(supplied))
            synchronize(device)
            latency = time.perf_counter() - start
            metrics = assess(supplied, complete, prediction)
            ref_text = " ".join([reference["title"], *reference["steps"]])
            pred_text = " ".join([prediction.get("title") or "", *prediction.get("steps", [])])
            metrics.update({k:v.fmeasure for k,v in scorer.score(ref_text,pred_text).items()})
            references.append([words(ref_text)])
            predictions.append(words(pred_text))
            rows.append(metrics)
            latencies.append(latency)
            file.write(json.dumps({"recipe_id": recipe_id, "supplied_ingredients": supplied,
                                   "reference_ingredients": complete, "reference": reference,
                                   "prediction": prediction, "metrics": metrics,
                                   "latency_seconds": latency}, ensure_ascii=False)+"\n")
    summary = aggregate(rows)
    summary["bleu4"] = float(corpus_bleu(references, predictions))
    summary["average_latency_seconds"] = float(np.mean(latencies))
    summary["p95_latency_seconds"] = float(np.percentile(latencies, 95))
    summary["tokens_per_second"] = sum(r["generated_tokens"] for r in rows) / max(sum(latencies), 1e-9)
    summary["generation_score"] = selection_score(summary)
    result["generation"] = summary
    result["evaluated_generation_samples"] = len(rows)
    file = report_dir / f"{prefix}_results.json"
    file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    for key, value in summary.items():
        print(f"{key}: {value:.4f}")
    print(f"Results saved to: {file}")

if __name__ == "__main__":
    main()
