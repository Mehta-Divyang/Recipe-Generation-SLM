import argparse
import ast
import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

from configs.config import PROJECT_ROOT, RAW_DIR

REPORT_DIR = PROJECT_ROOT / "reports" / "preprocessing"
TOMATO = re.compile(r"\btomato(?:es)?\b", re.I)
PROCESSED_TOMATO = re.compile(r"\btomato(?:es)?\s+(?:sauce|paste|puree|purée|juice|ketchup)\b|\b(?:canned|tinned|dried|sun-dried|crushed|diced)\s+tomatoes\b", re.I)
SAUCE = re.compile(r"\b(?:tomato|pasta|marinara|pizza|spaghetti)\s+sauce\b|\bmarinara\b", re.I)
QUANTITY = re.compile(r"\d|[¼½¾⅓⅔⅛⅜⅝⅞]|\b(?:one|two|three|half|quarter)\b", re.I)


def parse_list(value, *, prose=False):
    if not value or not value.strip():
        return []
    value = value.strip()
    if value.startswith("["):
        try:
            parsed = json.loads(value)
        except (ValueError, TypeError):
            try:
                parsed = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                return []
        if isinstance(parsed, (list, tuple)):
            return [item.strip() for item in parsed if isinstance(item, str) and item.strip()]
        return []
    if prose:
        # Keep paragraphs intact; periods in measurements are not step boundaries.
        return [item.strip() for item in value.splitlines() if item.strip()]
    return []


def reservoir_add(sample, item, count, limit, rng):
    if len(sample) < limit:
        sample.append(item)
    else:
        selected = rng.randrange(count)
        if selected < limit:
            sample[selected] = item


def classify(row):
    title = row["title"]
    ingredients = row["ingredients"]
    steps = row["steps"]
    raw = any(TOMATO.search(x) and not PROCESSED_TOMATO.search(x) for x in ingredients)
    processed = any(PROCESSED_TOMATO.search(x) for x in ingredients)
    sauce = any(SAUCE.search(x) for x in ingredients)
    sauce_mentioned = any(SAUCE.search(x) for x in steps)
    return {
        "raw_tomato_candidate": raw,
        "processed_tomato": processed,
        "prepared_sauce_ingredient": sauce,
        "sauce_in_steps_without_listed_sauce": raw and sauce_mentioned and not sauce,
        "standalone_sauce_candidate": raw and not processed and bool(SAUCE.search(title)),
    }


def iter_records(paths, source):
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            for row_num, original in enumerate(reader, 2):
                row = {str(k).strip().lower(): v for k, v in original.items() if k is not None}
                title = (row.get("title") or "").strip()
                ingredients = parse_list(row.get("ingredients"))
                steps = parse_list(row.get("directions") or row.get("instructions"), prose=True)
                yield {
                    "source": source,
                    "file": str(path.relative_to(RAW_DIR)),
                    "csv_record": row_num,
                    "title": title,
                    "ingredients": ingredients,
                    "steps": steps,
                    "ner": parse_list(row.get("ner")),
                    "link": (row.get("link") or "").strip(),
                    "food_state": row.get("food_state") or "",
                    "action_by_chef": row.get("action_by_chef") or "",
                    "duration": row.get("duration") or "",
                }


def audit(source, paths, limit, sample_size, seed):
    rng = random.Random(seed)
    counts = Counter()
    sums = Counter()
    samples = []
    candidates = {key: [] for key in (
        "standalone_sauce_candidate", "prepared_sauce_ingredient",
        "sauce_in_steps_without_listed_sauce",
    )}
    for row in iter_records(paths, source):
        counts["records_scanned"] += 1
        if row["title"] and row["ingredients"] and row["steps"]:
            counts["parseable"] += 1
            n_ingredients = len(row["ingredients"])
            words = len(" ".join(row["steps"]).split())
            sums["ingredients"] += n_ingredients
            sums["instruction_words"] += words
            sums["instruction_segments"] += len(row["steps"])
            sums["quantity_lines"] += sum(bool(QUANTITY.search(x)) for x in row["ingredients"])
            flags = classify(row)
            row["flags"] = flags
            for name, active in flags.items():
                if active:
                    counts[name] += 1
                    if name in candidates:
                        reservoir_add(candidates[name], row, counts[name], 25, rng)
            reservoir_add(samples, row, counts["parseable"], sample_size, rng)
        else:
            counts["unparseable"] += 1
        if counts["records_scanned"] % 100000 == 0:
            print(f"{source}: {counts['records_scanned']:,} records scanned", flush=True)
        if limit and counts["records_scanned"] >= limit:
            break
    valid = counts["parseable"]
    summary = {
        "source": source,
        "files": [str(p.relative_to(RAW_DIR)) for p in paths],
        "max_records": limit,
        "counts": dict(counts),
        "mean_ingredients": sums["ingredients"] / max(valid, 1),
        "mean_instruction_words": sums["instruction_words"] / max(valid, 1),
        "mean_instruction_segments": sums["instruction_segments"] / max(valid, 1),
        "ingredient_lines_with_quantity_proxy": sums["quantity_lines"] / max(sums["ingredients"], 1),
        "note": "Lexical flags are candidate detections, not culinary correctness or proof of ingredient transformation. Instruction segments differ by source. With --max-records, the scan covers only the initial records.",
    }
    with (REPORT_DIR / f"{source}_audit_samples.jsonl").open("w", encoding="utf-8") as file:
        for row in samples:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")
    with (REPORT_DIR / f"{source}_tomato_candidates.jsonl").open("w", encoding="utf-8") as file:
        for name, rows in candidates.items():
            for row in rows:
                file.write(json.dumps({"candidate_type": name, **row}, ensure_ascii=False) + "\n")
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description="Inspect raw recipe datasets using bounded memory")
    parser.add_argument("--dataset", choices=["all", "recifine", "epicurious"], default="all")
    parser.add_argument("--max-records", type=int, default=0, help="0 scans all records")
    parser.add_argument("--sample-size", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.max_records < 0 or args.sample_size <= 0:
        parser.error("Invalid record limit or sample size")
    csv.field_size_limit(10 * 1024 * 1024)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    names = ["recifine", "epicurious"] if args.dataset == "all" else [args.dataset]
    reports = {}
    for source in names:
        paths = sorted((RAW_DIR / source).rglob("*.csv"))
        if not paths:
            raise FileNotFoundError(f"No CSV files in {RAW_DIR / source}; run dataset_download first")
        reports[source] = audit(source, paths, args.max_records, args.sample_size, args.seed)
    path = REPORT_DIR / "dataset_audit.json"
    path.write_text(json.dumps(reports, indent=2), encoding="utf-8")
    print(f"Audit report: {path}")


if __name__ == "__main__":
    main()
