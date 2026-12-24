import argparse
import math
import re
from difflib import SequenceMatcher

from pathlib import Path

import torch

from configs.config import (
    PROJECT_ROOT,
    TOKENIZER_PATH,
    RUN_DIR,
    ModelConfig
)

from model.transformer import RecipeTransformer

from tokenizer.recipe_tokenizer import RecipeTokenizer
from evaluation.metrics import ingredient_matches, ingredient_mentioned
from data_preprocessing.ingredient_text import quantity_present


DEFAULT_CHECKPOINT = RUN_DIR / "best.pt"


class RecipeGenerator:

    def __init__(
        self,
        checkpoint_path=DEFAULT_CHECKPOINT,
        device=None,
        use_cache=True
    ):

        self.use_cache = use_cache
        self.device = torch.device(
            device
            or (
                "cuda"
                if torch.cuda.is_available()
                else "cpu"
            )
        )

        checkpoint_path = Path(checkpoint_path)

        if not checkpoint_path.exists():

            raise FileNotFoundError(
                f"Checkpoint not found: {checkpoint_path}"
            )

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True
        )

        self.config = ModelConfig(
            **checkpoint["model_config"]
        )

        self.tokenizer = RecipeTokenizer(
            TOKENIZER_PATH
        )

        if self.tokenizer.vocab_size != self.config.vocab_size:
            raise ValueError("Checkpoint and tokenizer vocabulary sizes differ")

        self.model = RecipeTransformer(
            self.config
        ).to(self.device)

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.model.eval()

        print(f"Device: {self.device}")

        if "epoch" in checkpoint:

            print(
                f"Checkpoint epoch: {checkpoint['epoch']}"
            )

    def encode_ingredients(self, ingredients):

        source = self.tokenizer.encode_source(
            ingredients
        )

        source = {
            key: torch.tensor(
                [value],
                dtype=torch.long,
                device=self.device
            )

            for key, value in source.items()
        }

        if (
            source["source_ids"].size(1)
            > self.config.max_src_len
        ):
            raise ValueError(
                "Ingredient sequence is too long"
            )

        return self.model.encode(
            **source
        )

    def next_token_logits(
        self,
        token_ids,
        encoder_memory,
        encoder_mask,
        cache=None
    ):

        decoder_input = torch.tensor(
            token_ids,
            dtype=torch.long,
            device=self.device
        )

        batch_size = decoder_input.size(0)

        if cache is not None:
            prefixes = [tuple(ids) for ids in token_ids]
            previous = None

            if decoder_input.size(1) > 1:
                parents = [cache["prefixes"][ids[:-1]] for ids in prefixes]
                previous = [
                    (
                        torch.cat([parent[i][0] for parent in parents], dim=0),
                        torch.cat([parent[i][1] for parent in parents], dim=0)
                    )
                    for i in range(len(parents[0]))
                ]

            logits, current = self.model.decode_step(
                decoder_input, cache["cross"], encoder_mask, previous
            )
            # Reorder by actual parent prefix, not by beam index.
            cache["prefixes"] = {
                prefix: [
                    (key[i:i + 1], value[i:i + 1])
                    for key, value in current
                ]
                for i, prefix in enumerate(prefixes)
            }
            return logits[:, -1, :].float()

        logits = self.model.decode(
            decoder_input,

            encoder_memory.expand(
                batch_size, -1, -1
            ),

            encoder_mask.expand(
                batch_size, -1, -1, -1
            )
        )

        return logits[:, -1, :].float()

    def new_cache(self, encoder_memory):
        if not self.use_cache:
            return None
        return {
            "cross": self.model.prepare_cross_cache(encoder_memory),
            "prefixes": {}
        }

    def apply_repetition_penalty(
        self,
        logits,
        token_ids,
        penalty
    ):

        if penalty == 1.0:
            return logits

        logits = logits.clone()

        repeated_ids = list({
            token_id

            for token_id in token_ids

            if token_id not in
            self.tokenizer.SPECIAL_TOKEN_IDS
        })

        if not repeated_ids:
            return logits

        ids = torch.tensor(
            repeated_ids,
            dtype=torch.long,
            device=logits.device
        )

        scores = logits[ids]

        logits[ids] = torch.where(
            scores < 0,
            scores * penalty,
            scores / penalty
        )

        return logits

    def force_token(self, logits, token_id):

        filtered = torch.full_like(
            logits,
            float("-inf")
        )

        filtered[token_id] = logits[token_id]

        return filtered

    def apply_structure_constraints(self, logits, token_ids, remaining_tokens):
        t = self.tokenizer
        if len(token_ids) == 1:
            return self.force_token(logits, t.TITLE_ID)

        filtered = logits.clone()
        filtered[list(t.SPECIAL_TOKEN_IDS)] = float("-inf")

        if t.SEP_ID not in token_ids:
            title_length = len(token_ids) - 2
            if title_length and (title_length >= 32 or remaining_tokens <= 6):
                return self.force_token(logits, t.SEP_ID)
            if title_length:
                filtered[t.SEP_ID] = logits[t.SEP_ID]
            return filtered

        if t.INSTRUCTIONS_ID not in token_ids:
            last_separator = len(token_ids) - 1 - token_ids[::-1].index(t.SEP_ID)
            count = token_ids.count(t.SEP_ID)
            ingredient_length = len(token_ids) - last_separator - 1
            if ingredient_length:
                if remaining_tokens <= 4 or count >= 40 and ingredient_length >= 48:
                    return self.force_token(logits, t.INSTRUCTIONS_ID)
                filtered[t.INSTRUCTIONS_ID] = logits[t.INSTRUCTIONS_ID]
                if remaining_tokens > 6 and count < 40:
                    filtered[t.SEP_ID] = logits[t.SEP_ID]
                if ingredient_length >= 48:
                    # Finish an overlong ingredient; let the model decide
                    # between another ingredient and the instructions.
                    filtered = torch.full_like(logits, float("-inf"))
                    filtered[t.INSTRUCTIONS_ID] = logits[t.INSTRUCTIONS_ID]
                    if remaining_tokens > 6 and count < 40:
                        filtered[t.SEP_ID] = logits[t.SEP_ID]
            return filtered

        if token_ids[-1] == t.INSTRUCTIONS_ID:
            return self.force_token(logits, t.STEP_ID)
        if token_ids[-1] == t.STEP_ID:
            return filtered
        if remaining_tokens == 1:
            return self.force_token(logits, t.EOS_ID)
        filtered[t.EOS_ID] = logits[t.EOS_ID]
        if remaining_tokens > 2:
            filtered[t.STEP_ID] = logits[t.STEP_ID]
        return filtered

    @staticmethod
    def contains_tokens(sequence, pattern):
        return bool(pattern) and any(
            sequence[i:i + len(pattern)] == pattern
            for i in range(len(sequence) - len(pattern) + 1)
        )

    def ingredient_patterns(self, ingredients):
        return [
            tuple(dict.fromkeys((
                tuple(self.tokenizer.encode_text(ingredient)),
                tuple(self.tokenizer.encode_mid_sentence(ingredient)),
            )))
            for ingredient in ingredients
        ]

    def boost_uncovered(self, logits, token_ids, patterns, bonus=0.5):
        t = self.tokenizer
        # In measured ingredient lines the first token is often a quantity.
        # Biasing ingredient-name tokens here suppresses those learned quantities.
        if not patterns or t.INSTRUCTIONS_ID not in token_ids:
            return logits
        section = tuple(token_ids[token_ids.index(t.INSTRUCTIONS_ID) + 1:])
        candidates = set()
        for variants in patterns:
            if any(self.contains_tokens(section, p) for p in variants):
                continue
            for pattern in variants:
                if not pattern:
                    continue
                match = 0
                for n in range(1, min(len(pattern) - 1, len(section)) + 1):
                    if section[-n:] == pattern[:n]:
                        match = n
                candidates.add(pattern[match])
        if candidates:
            logits = logits.clone()
            logits[list(candidates)] += bonus
        return logits

    def block_repeated_trigrams(self, logits, token_ids):
        step_id = self.tokenizer.STEP_ID
        if step_id not in token_ids:
            return logits
        start = len(token_ids) - 1 - token_ids[::-1].index(step_id)
        step = token_ids[start + 1:]
        if len(step) < 2:
            return logits
        blocked = {
            step[i + 2] for i in range(len(step) - 2)
            if step[i:i + 2] == step[-2:]
        }
        if blocked:
            filtered = logits.clone()
            filtered[list(blocked)] = float("-inf")
            if torch.isfinite(filtered).any():
                return filtered
        return logits

    def prepare_logits(self, logits, token_ids, remaining_tokens,
                       repetition_penalty, ingredient_patterns=()):
        logits = self.apply_repetition_penalty(logits, token_ids, repetition_penalty)
        logits = self.boost_uncovered(logits, token_ids, ingredient_patterns)
        logits = self.apply_structure_constraints(logits, token_ids, remaining_tokens)
        return self.block_repeated_trigrams(logits, token_ids)

    def sample_token(
        self,
        logits,
        temperature,
        top_k,
        top_p
    ):

        logits = logits / temperature

        if top_k > 0:

            k = min(
                top_k,
                logits.numel()
            )

            threshold = torch.topk(
                logits,
                k
            ).values[-1]

            logits = logits.masked_fill(
                logits < threshold,
                float("-inf")
            )

        sorted_logits, sorted_indices = torch.sort(
            logits,
            descending=True
        )

        if top_p < 1.0:

            probabilities = torch.softmax(
                sorted_logits,
                dim=-1
            )

            cumulative = torch.cumsum(
                probabilities,
                dim=-1
            )

            remove = cumulative > top_p

            remove[1:] = remove[:-1].clone()

            remove[0] = False

            sorted_logits = sorted_logits.masked_fill(
                remove,
                float("-inf")
            )

        probabilities = torch.softmax(
            sorted_logits,
            dim=-1
        )

        sampled_index = torch.multinomial(
            probabilities,
            num_samples=1
        )

        return sorted_indices[
            sampled_index
        ].item()

    def generate_sequence(
        self,
        encoder_memory,
        encoder_mask,
        method,
        max_new_tokens,
        temperature,
        top_k,
        top_p,
        repetition_penalty,
        ingredient_patterns=()
    ):

        token_ids = [
            self.tokenizer.BOS_ID
        ]

        cache = self.new_cache(encoder_memory)
        for step in range(max_new_tokens):

            logits = self.next_token_logits(
                [token_ids],
                encoder_memory,
                encoder_mask,
                cache
            )[0]

            logits = self.prepare_logits(
                logits,
                token_ids,
                max_new_tokens - step,
                repetition_penalty,
                ingredient_patterns
            )

            if method == "greedy":

                next_token = logits.argmax().item()

            else:

                next_token = self.sample_token(
                    logits,
                    temperature,
                    top_k,
                    top_p
                )

            token_ids.append(next_token)

            if next_token == self.tokenizer.EOS_ID:

                break

        return token_ids

    def beam_score(
        self,
        token_ids,
        score,
        length_penalty
    ):

        length = max(
            1,
            len(token_ids) - 1
        )

        penalty = (
            (5.0 + length) / 6.0
        ) ** length_penalty

        return score / penalty

    def beam_search(
        self,
        encoder_memory,
        encoder_mask,
        max_new_tokens,
        beam_width,
        length_penalty,
        repetition_penalty,
        return_candidates=False,
        ingredient_patterns=()
    ):

        cache = self.new_cache(encoder_memory)
        beams = [
            ([self.tokenizer.BOS_ID], 0.0)
        ]

        for step in range(max_new_tokens):

            active = [
                (tokens, score)

                for tokens, score in beams

                if tokens[-1] != self.tokenizer.EOS_ID
            ]

            completed = [
                (tokens, score)

                for tokens, score in beams

                if tokens[-1] == self.tokenizer.EOS_ID
            ]

            if not active:

                break

            logits_batch = self.next_token_logits(
                [
                    tokens
                    for tokens, _ in active
                ],
                encoder_memory,
                encoder_mask,
                cache
            )

            candidates = list(completed)

            for index, (tokens, score) in enumerate(
                active
            ):

                logits = self.prepare_logits(
                    logits_batch[index],
                    tokens,
                    max_new_tokens - step,
                    repetition_penalty,
                    ingredient_patterns
                )

                log_probs = torch.log_softmax(
                    logits,
                    dim=-1
                )

                values, indices = torch.topk(
                    log_probs,
                    min(
                        beam_width,
                        log_probs.numel()
                    )
                )

                for value, token_id in zip(
                    values.tolist(),
                    indices.tolist()
                ):

                    if not math.isfinite(value):
                        continue

                    candidates.append((
                        tokens + [token_id],
                        score + value
                    ))

            candidates.sort(
                key=lambda item: self.beam_score(
                    item[0],
                    item[1],
                    length_penalty
                ),
                reverse=True
            )

            beams = candidates[:beam_width]

        completed = [
            (tokens, score)

            for tokens, score in beams

            if tokens[-1] == self.tokenizer.EOS_ID
        ]

        final_candidates = completed or beams

        if return_candidates:
            return [tokens for tokens, _ in final_candidates]

        best_tokens, _ = max(
            final_candidates,

            key=lambda item: self.beam_score(
                item[0],
                item[1],
                length_penalty
            )
        )

        return best_tokens

    @staticmethod
    def words(text):
        def normalize(word):
            if word.endswith("oes") and len(word) > 4:
                return word[:-2]
            if word.endswith("ies") and len(word) > 4:
                return word[:-3] + "y"
            if word.endswith("s") and len(word) > 3 and not word.endswith(("ss", "us")):
                return word[:-1]
            return word
        return tuple(normalize(w) for w in re.findall(r"[a-z0-9]+", text.lower()))

    @staticmethod
    def has_phrase(words, phrase):
        return bool(phrase) and any(
            words[i:i + len(phrase)] == phrase
            for i in range(len(words) - len(phrase) + 1)
        )

    def ingredient_forms(self, text):
        full = self.words(text)
        modifiers = {
            "fresh", "frozen", "dried", "chopped", "diced", "sliced",
            "minced", "crushed", "boneless", "skinless", "lean",
            "small", "medium", "large", "clove", "fillet",
            "extra", "virgin", "all", "purpose", "natural", "style"
        }
        shorter = tuple(w for w in full if w not in modifiers)
        forms = [full]
        if shorter and shorter != full:
            forms.append(shorter)
        # A specific ingredient is not interchangeable with its category.
        # Do not shorten e.g. tomato sauce to tomato or olive oil to oil.
        return tuple(x for x in forms if x)

    @staticmethod
    def adjacent_repetitions(words):
        return sum(
            words[i:i + n] == words[i + n:i + 2 * n]
            for n in range(1, min(4, len(words) // 2) + 1)
            for i in range(len(words) - 2 * n + 1)
        )

    def quality_features(self, recipe, ingredients):
        title = self.words(recipe["title"])
        steps = [self.words(step) for step in recipe["steps"]]
        forms = [self.ingredient_forms(ingredient) for ingredient in ingredients]

        matched = sum(
            any(ingredient_mentioned(ingredient, step) for step in recipe["steps"])
            for ingredient in ingredients
        )
        list_coverage = sum(ingredient_matches(ingredient, recipe["ingredients"]) for ingredient in ingredients) / max(1, len(ingredients))
        coverage = matched / max(1, len(forms))

        def has_amount(line):
            return quantity_present(line) or bool(re.search(
                r"\b(?:to taste|as needed|as required)\b", line, re.I
            ))

        listed = recipe["ingredients"]
        quantity_coverage = sum(has_amount(line) for line in listed) / max(1, len(listed))

        # Check repeated preparation actions across steps, not just exact
        # duplicate steps. This is a soft heuristic, not a validity check.
        seen_preparations = set()
        repeated_preparations = 0
        for step in recipe["steps"]:
            action = re.match(r"^\s*(?:first\s+)?(peel|chop|dice|mince|slice|grate|trim)\b", step, re.I)
            if not action:
                continue
            for ingredient in ingredients:
                if ingredient_mentioned(ingredient, step):
                    key = (action.group(1).lower(), ingredient)
                    if key in seen_preparations:
                        repeated_preparations += 1
                    seen_preparations.add(key)

        duplicate_steps = 0
        for i, step in enumerate(steps):
            if any(
                step == earlier or (
                    min(len(step), len(earlier)) >= 5
                    and SequenceMatcher(None, step, earlier).ratio() >= 0.92
                )
                for earlier in steps[:i]
            ):
                duplicate_steps += 1

        title_content = [
            word for word in title
            if word not in {"a", "an", "the", "and", "or", "of", "with", "in", "for"}
        ]
        title_repetitions = len(title_content) - len(set(title_content))
        step_repetitions = sum(self.adjacent_repetitions(step) for step in steps)

        # A conservative continuity hint, not a determination of correctness:
        # detect explicitly named ingredients set aside and never mentioned again.
        continuity = 0
        for i, step in enumerate(steps[:-1]):
            if not (
                self.has_phrase(step, ("set", "aside"))
                or self.has_phrase(step, ("keep", "warm"))
                or ("remove" in step and "from" in step)
            ) or "discard" in step:
                continue
            for variants in forms:
                if not any(self.has_phrase(step, term) for term in variants):
                    continue
                if any(
                    self.has_phrase(later, term)
                    for later in steps[i + 1:] for term in variants
                ):
                    continue
                if any(
                    self.has_phrase(later, phrase)
                    for later in steps[i + 1:]
                    for phrase in (("add", "back"), ("return", "to"), ("reserved",))
                ):
                    continue
                continuity += 1

        return {
            "explicit_ingredient_coverage": coverage,
            "input_list_coverage": list_coverage,
            "quantity_coverage": quantity_coverage,
            "repeated_preparations": repeated_preparations,
            "duplicate_steps": duplicate_steps,
            "title_repetitions": title_repetitions,
            "step_repetitions": step_repetitions,
            "possible_continuity_gaps": continuity
        }

    def sequence_log_probability(self, tokens, encoder_memory, encoder_mask):
        inputs = torch.tensor([tokens[:-1]], dtype=torch.long, device=self.device)
        labels = torch.tensor([tokens[1:]], dtype=torch.long, device=self.device)
        logits = self.model.decode(inputs, encoder_memory, encoder_mask).float()
        scores = torch.log_softmax(logits, dim=-1).gather(
            -1, labels.unsqueeze(-1)
        ).squeeze(-1)
        return scores.mean().item()

    def quality_search(
        self, ingredients, encoder_memory, encoder_mask, max_new_tokens,
        beam_width, length_penalty, repetition_penalty, temperature, top_k, top_p,
        ingredient_patterns=()
    ):
        candidates = self.beam_search(
            encoder_memory, encoder_mask, max_new_tokens,
            max(beam_width, 4), length_penalty, repetition_penalty,
            return_candidates=True,
            ingredient_patterns=ingredient_patterns
        )
        candidates.append(self.generate_sequence(
            encoder_memory, encoder_mask, "greedy", max_new_tokens,
            temperature, top_k, top_p, repetition_penalty, ingredient_patterns
        ))
        candidates.append(self.generate_sequence(
            encoder_memory, encoder_mask, "sample", max_new_tokens,
            temperature, top_k, top_p, max(repetition_penalty, 1.05), ingredient_patterns
        ))

        ranked = []
        for tokens in dict.fromkeys(map(tuple, candidates)):
            if tokens[-1] != self.tokenizer.EOS_ID:
                continue
            try:
                recipe = self.tokenizer.decode_target(list(tokens))
            except ValueError:
                continue
            if not recipe.get("title") or not recipe.get("steps"):
                continue

            features = self.quality_features(recipe, ingredients)
            probability = self.sequence_log_probability(
                list(tokens), encoder_memory, encoder_mask
            )
            # Small grounding bonus; do not force every ingredient to be repeated.
            # Repetition and continuity penalties are soft, not hard filters.
            score = (
                probability
                + 1.0 * features["explicit_ingredient_coverage"]
                + 0.85 * features["input_list_coverage"]
                + 0.85 * features["quantity_coverage"]
                - 0.45 * min(features["repeated_preparations"], 5)
                - 0.45 * features["duplicate_steps"]
                - 0.25 * features["title_repetitions"]
                - 0.12 * features["step_repetitions"]
                - 0.20 * min(features["possible_continuity_gaps"], 2)
            )
            if (
                len(ingredients) >= 5
                and len(recipe["steps"]) <= 3
                and features["explicit_ingredient_coverage"] < 0.25
            ):
                score -= 0.15
            ranked.append((score, list(tokens), features))

        if ranked:
            _, tokens, features = max(ranked, key=lambda item: item[0])
            return tokens, features, len(ranked)

        # Retain the original fallback rather than falsely marking a recipe valid.
        return candidates[0], None, 0

    @torch.inference_mode()
    def generate(
        self,
        ingredients,
        method="greedy",
        max_new_tokens=639,
        temperature=0.8,
        top_k=40,
        top_p=0.9,
        beam_width=4,
        length_penalty=0.7,
        repetition_penalty=1.0
    ):

        if method not in (
            "greedy",
            "sample",
            "beam",
            "quality"
        ):
            raise ValueError(
                f"Invalid decoding method: {method}"
            )

        if not (
            8 <= max_new_tokens
            < self.config.max_tgt_len
        ):
            raise ValueError(
                "Invalid generation length"
            )

        if temperature <= 0:

            raise ValueError(
                "Temperature must be positive"
            )

        if top_k < 0 or not 0 < top_p <= 1:

            raise ValueError(
                "Invalid sampling configuration"
            )

        if beam_width < 1 or repetition_penalty < 1:

            raise ValueError(
                "Invalid beam width or repetition penalty"
            )

        encoder_memory, encoder_mask = (
            self.encode_ingredients(
                ingredients
            )
        )

        patterns = self.ingredient_patterns(ingredients)
        quality_features = None
        candidates_considered = None

        if method == "quality":
            token_ids, quality_features, candidates_considered = self.quality_search(
                ingredients, encoder_memory, encoder_mask, max_new_tokens,
                beam_width, length_penalty, repetition_penalty,
                temperature, top_k, top_p, patterns
            )

        elif method == "beam":

            token_ids = self.beam_search(
                encoder_memory,
                encoder_mask,
                max_new_tokens,
                beam_width,
                length_penalty,
                repetition_penalty,
                ingredient_patterns=patterns
            )

        else:

            token_ids = self.generate_sequence(
                encoder_memory,
                encoder_mask,
                method,
                max_new_tokens,
                temperature,
                top_k,
                top_p,
                repetition_penalty,
                patterns
            )

        completed = (
            token_ids[-1]
            == self.tokenizer.EOS_ID
        )

        display_ids = list(token_ids)

        if not completed:

            display_ids.append(
                self.tokenizer.EOS_ID
            )

        try:

            recipe = self.tokenizer.decode_target(
                display_ids
            )

        except ValueError:

            recipe = {
                "title": None,
                "ingredients": [],
                "steps": [],

                "raw_text": (
                    self.tokenizer.tokenizer.decode(
                        token_ids,
                        skip_special_tokens=False
                    )
                )
            }

        recipe["completed"] = completed and bool(
            recipe.get("title") and recipe.get("ingredients") and recipe.get("steps")
        )

        if method == "quality":
            recipe["quality_features"] = quality_features
            recipe["candidates_considered"] = candidates_considered

        recipe["generated_tokens"] = (
            len(token_ids) - 1
        )

        return recipe


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--ingredients",
        type=str,
        required=True
    )

    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=DEFAULT_CHECKPOINT
    )

    parser.add_argument(
        "--method",
        choices=["greedy", "sample", "beam", "quality"],
        default="greedy"
    )

    parser.add_argument(
        "--device",
        choices=["cpu", "cuda"],
        default=None
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=639
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.8
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=40
    )

    parser.add_argument(
        "--top-p",
        type=float,
        default=0.9
    )

    parser.add_argument(
        "--beam-width",
        type=int,
        default=4
    )

    parser.add_argument(
        "--length-penalty",
        type=float,
        default=0.7
    )

    parser.add_argument(
        "--repetition-penalty",
        type=float,
        default=1.0
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42
    )

    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Use the original full-prefix decoding path"
    )

    args = parser.parse_args()

    torch.manual_seed(args.seed)

    ingredients = [
        ingredient.strip().lower()

        for ingredient in args.ingredients.split(",")

        if ingredient.strip()
    ]

    if not ingredients:

        raise ValueError(
            "Provide at least one ingredient"
        )

    generator = RecipeGenerator(
        checkpoint_path=args.checkpoint,
        device=args.device,
        use_cache=not args.no_cache
    )

    recipe = generator.generate(
        ingredients,

        method=args.method,

        max_new_tokens=args.max_new_tokens,

        temperature=args.temperature,

        top_k=args.top_k,

        top_p=args.top_p,

        beam_width=args.beam_width,

        length_penalty=args.length_penalty,

        repetition_penalty=args.repetition_penalty
    )

    print("\nIngredients:")

    for ingredient in ingredients:

        print(f"- {ingredient}")

    if recipe["title"] is not None:

        print(
            f"\nRecipe: {recipe['title'].title()}"
        )

        print("\nRecipe ingredients:")
        for ingredient in recipe["ingredients"]:
            print(f"- {ingredient}")
        print("\nInstructions:")
        for index, step in enumerate(
            recipe["steps"],
            start=1
        ):

            print(f"{index}. {step}")

    else:

        print(
            f"\nGenerated text: {recipe['raw_text']}"
        )

    if not recipe["completed"]:
        print("\nThe recipe may be incomplete or malformed.")

    if args.method == "quality":
        print(f"\nCandidates considered: {recipe['candidates_considered']}")
        if recipe["quality_features"]:
            hints = recipe["quality_features"]
            if hints["possible_continuity_gaps"]:
                print("Review ingredients set aside during preparation.")
        print("Generated recipe; cooking correctness and safety are not verified.")

    print(
        f"\nGenerated tokens: "
        f"{recipe['generated_tokens']}"
    )


if __name__ == "__main__":
    main()