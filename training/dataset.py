import json
import math
import random
from array import array

import torch
from torch.utils.data import Dataset, DataLoader, Sampler
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm

from configs.config import DATA_DIR, MODEL_CONFIG, TRAINING_CONFIG
from tokenizer.recipe_tokenizer import RecipeTokenizer

# Only known pantry staples are eligible for omission. Do not omit a primary
# ingredient or a processed component to manufacture an artificial shortcut.
from data_preprocessing.ingredient_text import ingredient_name

OPTIONAL_PANTRY = {
    "water", "salt", "kosher salt", "sea salt", "black pepper", "pepper",
    "ground black pepper", "salt and pepper", "oil", "cooking oil",
    "vegetable oil", "olive oil", "extra virgin olive oil", "canola oil",
}

def choose_indices(ingredients, title, rng, probability=0.35, mode="mixed"):
    n = len(ingredients)
    all_indices = list(range(n))
    if mode == "full" or n <= 1 or (mode == "mixed" and rng.random() >= probability):
        return all_indices
    eligible = [i for i, item in enumerate(ingredients) if ingredient_name(item) in OPTIONAL_PANTRY]
    if not eligible:
        return all_indices
    if mode == "subset":
        removed = set(eligible)
    else:
        removed = set(rng.sample(eligible, rng.randint(1, len(eligible))))
    supplied = [i for i in all_indices if i not in removed]
    return supplied or all_indices

class RecipeDataset(Dataset):
    def __init__(self, split="train", config=TRAINING_CONFIG, input_mode="mixed"):
        self.split = split
        self.config = config
        self.input_mode = input_mode
        self.epoch = 0
        self.samples = []
        self.lengths = []
        self.skipped = 0
        self.skipped_invalid = 0
        tokenizer = RecipeTokenizer()
        if tokenizer.vocab_size != MODEL_CONFIG.vocab_size:
            raise ValueError("Tokenizer/model vocabulary mismatch")
        with (DATA_DIR / f"{split}.jsonl").open(encoding="utf-8") as file:
            for line in tqdm(file, desc=f"Loading {split} recipes"):
                if not line.strip():
                    continue
                r = json.loads(line)
                try:
                    pieces = [tokenizer.encode_text(x) for x in r["ingredients"]]
                    mids = tuple(array("H", tokenizer.encode_mid_sentence(x)) for x in r["ingredients"])
                    target = tokenizer.encode_target(r["title"], r["steps"], r.get("target_ingredients", r["ingredients"]))
                except ValueError:
                    self.skipped_invalid += 1
                    continue
                if len(target) > MODEL_CONFIG.max_tgt_len or len(tokenizer.source_from_pieces(pieces)["source_ids"]) > MODEL_CONFIG.max_src_len:
                    self.skipped += 1
                    continue
                # Compact storage avoids prebuilding large tensors in host RAM.
                self.samples.append((
                    r["id"], r["title"], tuple(r["ingredients"]),
                    tuple(array("H", piece) for piece in pieces),
                    array("H", target), mids
                ))
                self.lengths.append(len(target) - 1)
        if not self.samples:
            raise ValueError(f"No eligible records: {split}")
        print(f"{split}: {len(self.samples):,} eligible; {self.skipped:,} over length limits; {self.skipped_invalid:,} invalid token records")

    def set_epoch(self, epoch):
        self.epoch = int(epoch) if self.split == "train" else 0

    def indices(self, i):
        _, title, ingredients, _, _, _ = self.samples[i]
        rng = random.Random(self.config.seed + 1000003 * self.epoch + 1009 * i)
        return choose_indices(ingredients, title, rng, self.config.subset_probability, self.input_mode)

    def get_ingredients(self, i):
        ingredients = self.samples[i][2]
        return [ingredients[j] for j in self.indices(i)], list(ingredients)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        _, _, _, pieces, target, mids = self.samples[i]
        chosen = self.indices(i)
        src = RecipeTokenizer.source_from_pieces([pieces[j] for j in chosen])
        sample = {key: torch.tensor(value, dtype=torch.long) for key, value in src.items()}
        sample["coverage_ids"] = torch.tensor(
            sorted({token for j in chosen for token in mids[j] if token >= 8}),
            dtype=torch.long
        )
        sample["decoder_input_ids"] = torch.tensor(list(target[:-1]), dtype=torch.long)
        sample["labels"] = torch.tensor(list(target[1:]), dtype=torch.long)
        return sample

class LengthAwareBatchSampler(Sampler):
    def __init__(self, lengths, batch_size, bucket_size=512, shuffle=True, seed=42):
        self.lengths, self.batch_size = lengths, batch_size
        self.bucket_size = max(batch_size, bucket_size // batch_size * batch_size)
        self.shuffle, self.seed, self.epoch = shuffle, seed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def __len__(self):
        return math.ceil(len(self.lengths) / self.batch_size)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        indices = list(range(len(self.lengths)))
        if self.shuffle:
            rng.shuffle(indices)
        else:
            indices.sort(key=self.lengths.__getitem__)
        batches = []
        for start in range(0, len(indices), self.bucket_size):
            bucket = sorted(indices[start:start + self.bucket_size], key=self.lengths.__getitem__)
            batches.extend(bucket[i:i+self.batch_size] for i in range(0, len(bucket), self.batch_size))
        if self.shuffle:
            rng.shuffle(batches)
        yield from batches

def collate_batch(samples):
    return {
        key: pad_sequence(
            [sample[key] for sample in samples], batch_first=True,
            padding_value=-1 if key in ("local_position_ids", "ingredient_group_ids", "coverage_ids") else MODEL_CONFIG.pad_id
        )
        for key in samples[0]
    }

def create_dataloader(split, batch_size=None, config=TRAINING_CONFIG, input_mode="mixed"):
    dataset = RecipeDataset(split, config=config, input_mode=input_mode)
    sampler = LengthAwareBatchSampler(
        dataset.lengths, batch_size or config.batch_size,
        config.bucket_size, shuffle=split=="train", seed=config.seed
    )
    return DataLoader(dataset, batch_sampler=sampler, collate_fn=collate_batch,
                      num_workers=config.num_workers, pin_memory=torch.cuda.is_available())
