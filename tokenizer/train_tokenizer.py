import json
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
from configs.config import DATA_DIR, MODEL_CONFIG, TOKENIZER_PATH
from tokenizer.recipe_tokenizer import normalize, RecipeTokenizer

def sentences():
    with (DATA_DIR / "train.jsonl").open(encoding="utf-8") as file:
        for line in file:
            if line.strip():
                row = json.loads(line)
                yield normalize(row["title"])
                for value in row["ingredients"] + row["steps"]:
                    yield normalize(value)

def main():
    if TOKENIZER_PATH.exists():
        raise FileExistsError("Tokenizer already exists; do not overwrite a trained model's tokenizer")
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=MODEL_CONFIG.vocab_size,
        min_frequency=2,
        special_tokens=list(RecipeTokenizer.SPECIAL_TOKENS),
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=True,
    )
    tok.train_from_iterator(sentences(), trainer=trainer)
    if tok.get_vocab_size() != MODEL_CONFIG.vocab_size:
        raise ValueError(f"Expected {MODEL_CONFIG.vocab_size}, got {tok.get_vocab_size()}")
    TOKENIZER_PATH.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(TOKENIZER_PATH))
    tok.model.save(str(TOKENIZER_PATH.parent))
    print(f"Vocabulary: {tok.get_vocab_size():,}; saved to {TOKENIZER_PATH}")

if __name__ == "__main__":
    main()
