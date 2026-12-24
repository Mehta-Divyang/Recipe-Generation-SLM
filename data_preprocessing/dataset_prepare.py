import argparse
import csv
import hashlib
import heapq
import json
import random
import re
from collections import Counter, defaultdict
from urllib.parse import urlsplit

from configs.config import DATA_DIR, PROJECT_ROOT, RAW_DIR, V2_ROOT, MODEL_CONFIG
from data_preprocessing.dataset_audit import parse_list
from data_preprocessing.ingredient_text import clean, header, EQUIPMENT, ingredient_name, is_ambiguous, quantity_present

REPORT_DIR = PROJECT_ROOT / "reports" / "preprocessing"
ACTIONS = re.compile(r"\b(?:add|mix|stir|whisk|blend|chop|slice|dice|mince|heat|cook|bake|roast|fry|boil|simmer|combine|pour|fold|knead|beat|season|drain|spread|grill|saute|sauté|reduce|melt|crush|puree|purée|toss|cut|serve|set aside|cover|marinate|peel|cool|refrigerate)\b", re.I)
COMPONENTS = re.compile(r"\b(?:sauce|dressing|marinade|dough|batter|puree|purée|glaze|filling|vinaigrette|salsa|pesto|topping|dip|roux)\b", re.I)
CREATION = re.compile(r"\b(?:combine|mix|whisk|blend|puree|purée|crush|mash|knead|beat|reduce|thicken|make|prepare|stir|simmer)\b", re.I)
DEPENDENCY = re.compile(r"\b(?:recipe follows|see (?:separate|other|following) recipe|see recipe for|recipe not included|see page \d+|recipe below)\b", re.I)
RESERVED = re.compile(r"<(?:pad|unk|bos|eos|sep|title|instructions|step)>", re.I)
TOMATO = re.compile(r"\btomatoes?\b", re.I)
PROCESSED = re.compile(r"\b(?:sauce|paste|puree|purée|juice|ketchup|canned|tinned|stewed|dried|fire-roasted)\b", re.I)
SAUCE = re.compile(r"\b(?:tomato|pizza|pasta|spaghetti) sauce\b|\bmarinara\b", re.I)
USE = re.compile(r"\b(?:add|pour|spread|spoon|serve|toss|fold|stir|coat|brush|top|return|place)\b", re.I)
WORD = re.compile(r"[a-z0-9]+")
PARTS = ("train", "validation", "test")


def words(s):
    return WORD.findall(clean(s).lower())


def canonical(s):
    return " ".join(words(s))


def digest(s):
    return hashlib.blake2b(s.encode("utf-8"), digest_size=12).digest()


def keyset(record):
    names = [ingredient_name(x) for x in record["ingredients"]]
    # Exact input-set match plus exact normalized instruction text.
    ing = "|".join(sorted(set(canonical(n) for n in names if n)))
    steps = canonical(" ".join(record["steps"]))
    return digest(ing), digest(steps), digest(canonical(record["title"]) + "|" + ing)


def sketch(record):
    w = words(" ".join(record["steps"]))
    return frozenset(heapq.nsmallest(16, {digest(" ".join(w[i:i+5])) for i in range(len(w)-4)}))


class DuplicateIndex:
    def __init__(self):
        self.keys = set()
        self.sketches = []
        self.postings = defaultdict(list)

    def check(self, record, signature=None):
        if any(key in self.keys for key in keyset(record)):
            return True
        signature = sketch(record) if signature is None else signature
        if len(signature) < 8:
            return False
        candidates = Counter(i for h in signature for i in self.postings.get(h, ()))
        for i, shared in candidates.items():
            if shared < 6:
                continue
            previous = self.sketches[i]
            union_bottom = set(heapq.nsmallest(16, signature | previous))
            if len(union_bottom & signature & previous) / len(union_bottom) >= 0.8:
                return True
        return False

    def add(self, record, signature=None):
        self.keys.update(keyset(record))
        signature = sketch(record) if signature is None else signature
        if len(signature) >= 8:
            i = len(self.sketches)
            self.sketches.append(signature)
            for h in signature:
                self.postings[h].append(i)


def json_records(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                yield json.loads(line)


def raw_records(source, paths):
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as file:
            for i, raw in enumerate(csv.DictReader(file), 1):
                row = {k.strip().lower(): v or "" for k, v in raw.items() if k is not None}
                yield dict(
                    id=f"{source}:{path.name}:{i}", source=source,
                    title=row.get("title", ""), ingredients=parse_list(row.get("ingredients")),
                    steps=parse_list(row.get("directions") or row.get("instructions"), prose=True),
                    origin=row.get("source", ""), link=row.get("link", ""),
                    ner=parse_list(row.get("ner")), action_by_chef=parse_list(row.get("action_by_chef")),
                )


def natural_component(title, names, steps):
    text = " ".join(steps)
    # Only natural, same-record components; never combine two unrelated instructions.
    # This is a candidate heuristic, not a proof of culinary correctness.
    raw_tomato = any(TOMATO.search(x) and not PROCESSED.search(x) for x in names)
    listed_tomato_sauce = any(SAUCE.search(x) for x in names)
    if raw_tomato and not listed_tomato_sauce:
        for j, step in enumerate(steps):
            if TOMATO.search(step) and CREATION.search(step):
                tail = " ".join(steps[j:])
                if SAUCE.search(tail) or (re.search(r"\bsauce\b", tail, re.I) and SAUCE.search(title)):
                    return "tomato_component_candidate"
    for j, step in enumerate(steps):
        for match in COMPONENTS.finditer(step):
            term = match.group().lower()
            if any(re.search(rf"\b{re.escape(term)}\b", x, re.I) for x in names):
                continue
            if CREATION.search(step) and any(re.search(rf"\b{re.escape(term)}\b", s, re.I) and USE.search(s) for s in steps[j+1:]):
                return "natural_component_candidate"
    return ""


def prepare(row):
    if row["source"] == "recifine":
        if row.get("origin", "").strip().lower() != "gathered":
            return None, "non_gathered"
        site = urlsplit("//" + row["link"] if "://" not in row["link"] else row["link"]).hostname or ""
        if site == "food.com" or site.endswith(".food.com") or site == "geniuskitchen.com" or site.endswith(".geniuskitchen.com") or site == "epicurious.com" or site.endswith(".epicurious.com"):
            return None, "overlapping_source"
    title = clean(row["title"])
    steps = [clean(s) for s in row["steps"] if clean(s)]
    steps = [s for s in steps if not re.fullmatch(r"\d+[.)]?|(?:step\s+)?\d+\s*:", s, re.I)]
    measured = [clean(s) for s in row["ingredients"] if clean(s) and not header(clean(s)) and not EQUIPMENT.fullmatch(clean(s))]
    if not title or not measured or not steps or len(title) > 180:
        return None, "empty_or_invalid"
    if any(is_ambiguous(x) for x in measured):
        return None, "ambiguous_quantity"
    if any(RESERVED.search(x) for x in [title, *measured, *steps]):
        return None, "reserved_token"
    if DEPENDENCY.search(" ".join(measured + steps)):
        return None, "external_recipe_reference"
    names = [ingredient_name(s) for s in measured]
    if any(not x or not re.search(r"[a-z]", x) or len(x.split()) > 12 or len(x) > 100 for x in names):
        return None, "unusable_ingredient_name"
    names = list(dict.fromkeys(names))
    if not 2 <= len(names) <= 22:
        return None, "ingredient_count"
    instruction = " ".join(steps)
    n_words = len(words(instruction))
    component = natural_component(title, names, steps)
    standalone = bool(re.match(r"^(?:(?:basic|simple|classic|fresh|raw|homemade|quick|easy|uncooked|spicy|roasted)\s+)*(?:tomato sauce|marinara sauce|salsa|pesto|vinaigrette|pizza dough|salad dressing)(?:\b|$)", title, re.I))
    if not (70 if component or standalone else 100) <= n_words <= 360:
        return None, "instruction_length"
    if len(ACTIONS.findall(instruction)) < 3:
        return None, "insufficient_actions"
    if len(set(canonical(s) for s in steps)) < len(steps):
        return None, "duplicate_steps"
    if sum(quantity_present(x) for x in measured) / len(measured) < 0.65:
        return None, "few_measured_ingredients"
    # Use ingredient wording, not lossy NER substitutions, to build inputs.
    # NER is kept as metadata for inspection, not treated as ground truth.
    # Reject clearly ungrounded tomato sauce, not every occurrence of the word sauce.
    if any(TOMATO.search(x) and not PROCESSED.search(x) for x in names) and not any(SAUCE.search(x) for x in names) and SAUCE.search(instruction) and component != "tomato_component_candidate":
        return None, "unresolved_tomato_sauce"
    return dict(id=row["id"], source=row["source"], title=title,
                ingredients=names, target_ingredients=measured, steps=steps,
                link=row.get("link", ""), component_candidate=component or ("standalone_candidate" if standalone else ""),
                original_ner=row.get("ner", [])), None


def add_reservoir(pool, row, count, cap, rng):
    if len(pool) < cap:
        pool.append(row)
    else:
        i = rng.randrange(count)
        if i < cap:
            pool[i] = row


def scan_sources(rng, capacity):
    pools = {k: [] for k in ("recifine", "epicurious", "component")}
    counts = Counter()
    for source in ("recifine", "epicurious"):
        paths = sorted((RAW_DIR / source).rglob("*.csv"))
        if not paths:
            raise FileNotFoundError(f"Missing {source} raw CSV")
        for row in raw_records(source, paths):
            counts[f"{source}:scanned"] += 1
            item, reason = prepare(row)
            if reason:
                counts[f"{source}:reject:{reason}"] += 1
            else:
                category = "component" if item["component_candidate"] else source
                counts[f"eligible:{category}"] += 1
                limit = capacity[category]
                add_reservoir(pools[category], item, counts[f"eligible:{category}"], limit, rng)
            if counts[f"{source}:scanned"] % 100000 == 0:
                print(f"{source}: {counts[f'{source}:scanned']:,} scanned", flush=True)
    return pools, counts


def check_tokens(tok, row):
    try:
        source = tok.encode_ingredients(row["ingredients"])
        target = tok.encode_target(row["title"], row["steps"], row.get("target_ingredients", row["ingredients"]))
        return len(source) <= MODEL_CONFIG.max_src_len and len(target) <= MODEL_CONFIG.max_tgt_len and len(tok.encode_text(row["title"])) <= 32 and all(len(tok.encode_text(s)) <= 48 for s in row.get("target_ingredients", row["ingredients"]))
    except ValueError:
        return False


def build_prior_index():
    prior = DuplicateIndex()
    holdout = DuplicateIndex()
    for split in PARTS:
        path = V2_ROOT / "data" / "processed" / f"{split}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"V2 split required for leakage prevention: {path}")
        for row in json_records(path):
            signature = sketch(row)
            prior.add(row, signature)
            if split != "train":
                holdout.add(row, signature)
        print(f"Indexed V2 {split}")
    return prior, holdout


def select_replay(tok, holdout, selected, rng, n, counts):
    pool = []
    valid = 0
    # Replay is only drawn from the existing V2 training partition.
    for row in json_records(V2_ROOT / "data" / "processed" / "train.jsonl"):
        if len(words(" ".join(row["steps"]))) < 100:
            continue
        valid += 1
        add_reservoir(pool, row, valid, max(n * 4, 1), rng)
    rng.shuffle(pool)
    output = []
    for row in pool:
        if len(output) >= n:
            break
        signature = sketch(row)
        if holdout.check(row, signature) or selected.check(row, signature):
            counts["replay:duplicate"] += 1
            continue
        item = dict(id=f"replay:{row['id']}", source="foodcom_replay", title=row["title"],
                    ingredients=row["ingredients"], steps=row["steps"], component_candidate="")
        if not check_tokens(tok, item):
            counts["replay:overlength"] += 1
            continue
        output.append(item)
        selected.add(item, signature)
    return output


def main():
    from tokenizer.recipe_tokenizer import RecipeTokenizer
    parser = argparse.ArgumentParser(description="Build new V3 fine-tuning split with no automatic recipe splicing")
    parser.add_argument("--recifine", type=int, default=30000)
    parser.add_argument("--epicurious", type=int, default=10000)
    parser.add_argument("--components", type=int, default=5000)
    parser.add_argument("--replay", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    targets = {"recifine":args.recifine,"epicurious":args.epicurious,"component":args.components}
    if min(*targets.values(), args.replay) < 0 or sum(targets.values()) == 0:
        parser.error("Counts must be nonnegative with some novel recipes")
    if any((DATA_DIR / f"{s}.jsonl").exists() for s in PARTS):
        raise FileExistsError("V3 split already exists; move it aside deliberately before rebuilding")
    tok = RecipeTokenizer()
    if tok.vocab_size != MODEL_CONFIG.vocab_size:
        raise ValueError("Use the existing 12,000-token V2 tokenizer")
    csv.field_size_limit(10 * 1024 * 1024)
    rng = random.Random(args.seed)
    pools, counts = scan_sources(rng, {k: max(1, n * 3) for k,n in targets.items()})
    print("Indexing prior V2 splits for exact and approximate duplicate exclusion...")
    prior, holdout = build_prior_index()
    selected = DuplicateIndex()
    output = {s: [] for s in PARTS}
    allocation = {}
    for category in ("component", "epicurious", "recifine"):
        cap = targets[category]
        if not cap:
            continue
        rng.shuffle(pools[category])
        accepted = []
        # Novel total target is ~111% of training target: held-out sets are each ~5%.
        required = cap + 2 * max(1, round(cap / 18))
        for row in pools[category]:
            if len(accepted) >= required:
                break
            if not check_tokens(tok, row):
                counts[f"{category}:token_length_or_invalid"] += 1
                continue
            signature = sketch(row)
            if prior.check(row, signature) or selected.check(row, signature):
                counts[f"{category}:duplicate"] += 1
                continue
            selected.add(row, signature)
            accepted.append(row)
        rng.shuffle(accepted)
        n_eval = min(max(1, round(len(accepted) * .05)), len(accepted)//3)
        output["validation"].extend(accepted[:n_eval])
        output["test"].extend(accepted[n_eval:2*n_eval])
        train = accepted[2*n_eval:][:cap]
        output["train"].extend(train)
        allocation[category] = {"train":len(train),"validation":n_eval,"test":n_eval,"train_target":cap}
        print(f"{category}: {allocation[category]}")
    replay = select_replay(tok, holdout, selected, rng, args.replay, counts)
    output["train"].extend(replay)
    allocation["replay"] = {"train":len(replay),"train_target":args.replay}
    if any(not output[s] for s in PARTS):
        raise RuntimeError("Not enough eligible independent recipes to build all three splits")
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    for split in PARTS:
        rng.shuffle(output[split])
        path = DATA_DIR / f"{split}.jsonl"
        tmp = path.with_suffix(".jsonl.part")
        with tmp.open("w", encoding="utf-8") as file:
            for row in output[split]:
                file.write(json.dumps(row, ensure_ascii=False)+"\n")
        tmp.replace(path)
    report = {"allocation":allocation,"counts":dict(counts),
              "split_sizes":{s:len(output[s]) for s in PARTS},
              "source_counts":{s:dict(Counter(x["source"] for x in output[s])) for s in PARTS},
              "notes":["Quotas are upper targets, not forced; shortfalls are intentional.",
                       "No synthetic recipe merges. Component examples are naturally occurring heuristic candidates, not human validated.",
                       "Prior V2 recipes excluded from novel data by exact and approximate content signatures; replay only from V2 train.",
                       "Near-duplicate exclusion is approximate, not a proof of no leakage."]}
    path=REPORT_DIR/"dataset_prepare_report.json"
    path.write_text(json.dumps(report,indent=2),encoding="utf-8")
    with (REPORT_DIR/"selected_component_samples.jsonl").open("w",encoding="utf-8") as f:
        for r in [x for x in output["train"] if x.get("component_candidate")][:50]:
            f.write(json.dumps(r,ensure_ascii=False)+"\n")
    print(json.dumps(report,indent=2))
    print(f"Report: {path}")


if __name__ == "__main__":
    main()
