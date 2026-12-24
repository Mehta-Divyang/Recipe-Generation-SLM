import re
import unicodedata
from tokenizers import Tokenizer
from configs.config import TOKENIZER_PATH

def normalize(text):
    # Replace fractions before NFKD (which decomposes them).
    text = text.lower().replace("½", " 1/2").replace("¼", " 1/4").replace("¾", " 3/4")
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", text).strip()

class RecipeTokenizer:
    PAD_ID, UNK_ID, BOS_ID, EOS_ID, SEP_ID, TITLE_ID, INSTRUCTIONS_ID, STEP_ID = range(8)
    SPECIAL_TOKENS = {t: i for i, t in enumerate(
        ("<pad>", "<unk>", "<bos>", "<eos>", "<sep>", "<title>", "<instructions>", "<step>")
    )}
    SPECIAL_TOKEN_IDS = frozenset(range(8))

    def __init__(self, tokenizer_path=TOKENIZER_PATH):
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.vocab_size = self.tokenizer.get_vocab_size()
        for token, expected in self.SPECIAL_TOKENS.items():
            if self.tokenizer.token_to_id(token) != expected:
                raise ValueError(f"Incorrect special token ID for {token}")

    def encode_text(self, text):
        if not isinstance(text, str) or not normalize(text):
            raise ValueError("Expected nonempty text")
        ids = self.tokenizer.encode(normalize(text), add_special_tokens=False).ids
        if any(i in self.SPECIAL_TOKEN_IDS for i in ids):
            raise ValueError("Reserved token in input")
        return ids

    def encode_mid_sentence(self, text):
        return self.tokenizer.encode(" " + normalize(text), add_special_tokens=False).ids

    def decode_text(self, ids):
        if not ids or any(i in self.SPECIAL_TOKEN_IDS for i in ids):
            raise ValueError("Invalid content segment")
        value = self.tokenizer.decode(list(ids), skip_special_tokens=False).strip()
        if not value:
            raise ValueError("Empty decoded content")
        return value

    @classmethod
    def source_from_pieces(cls, pieces):
        if not pieces or any(not p for p in pieces):
            raise ValueError("Ingredients must be nonempty")
        ids, local, groups = [cls.BOS_ID], [-1], [-1]
        for group, piece in enumerate(pieces):
            if group:
                ids.append(cls.SEP_ID)
                local.append(-1)
                groups.append(-1)
            ids.extend(piece)
            local.extend(range(len(piece)))
            groups.extend([group] * len(piece))
        ids.append(cls.EOS_ID)
        local.append(-1)
        groups.append(-1)
        return {"source_ids": ids, "local_position_ids": local, "ingredient_group_ids": groups}

    def encode_source(self, ingredients):
        return self.source_from_pieces([self.encode_text(x) for x in ingredients])

    def encode_ingredients(self, ingredients):
        return self.encode_source(ingredients)["source_ids"]

    def encode_target(self, title, steps, ingredients):
        if not ingredients or not steps:
            raise ValueError("Target requires ingredients and instructions")
        ids = [self.BOS_ID, self.TITLE_ID] + self.encode_text(title)
        for ingredient in ingredients:
            ids += [self.SEP_ID] + self.encode_text(ingredient)
        ids.append(self.INSTRUCTIONS_ID)
        for step in steps:
            ids += [self.STEP_ID] + self.encode_text(step)
        return ids + [self.EOS_ID]

    @staticmethod
    def split_sequence(ids, sep):
        parts = [[]]
        for token in ids:
            if token == sep:
                parts.append([])
            else:
                parts[-1].append(token)
        if any(not part for part in parts):
            raise ValueError("Empty target segment")
        return parts

    def decode_target(self, ids):
        ids = list(ids)
        while ids and ids[-1] == self.PAD_ID:
            ids.pop()
        if len(ids) < 9 or ids[:2] != [self.BOS_ID, self.TITLE_ID] or ids[-1] != self.EOS_ID:
            raise ValueError("Invalid target boundaries")
        if ids.count(self.INSTRUCTIONS_ID) != 1:
            raise ValueError("Invalid instructions marker")
        boundary = ids.index(self.INSTRUCTIONS_ID)
        heading = self.split_sequence(ids[2:boundary], self.SEP_ID)
        if len(heading) < 2:
            raise ValueError("Missing generated ingredient list")
        if ids[boundary + 1] != self.STEP_ID:
            raise ValueError("Missing first cooking step")
        return {
            "title": self.decode_text(heading[0]),
            "ingredients": [self.decode_text(p) for p in heading[1:]],
            "steps": [self.decode_text(p) for p in self.split_sequence(ids[boundary + 2:-1], self.STEP_ID)],
        }
