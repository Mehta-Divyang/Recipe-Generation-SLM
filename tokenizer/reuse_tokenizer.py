import hashlib
import shutil
from configs.config import TOKENIZER_PATH, V2_TOKENIZER_PATH


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if not V2_TOKENIZER_PATH.is_file():
        raise FileNotFoundError(V2_TOKENIZER_PATH)
    TOKENIZER_PATH.parent.mkdir(parents=True, exist_ok=True)
    if TOKENIZER_PATH.exists():
        if digest(TOKENIZER_PATH) != digest(V2_TOKENIZER_PATH):
            raise ValueError("Existing V3 tokenizer differs from V2; will not overwrite")
    else:
        shutil.copy2(V2_TOKENIZER_PATH, TOKENIZER_PATH)
    from tokenizer.recipe_tokenizer import RecipeTokenizer
    from configs.config import MODEL_CONFIG
    if RecipeTokenizer().vocab_size != MODEL_CONFIG.vocab_size:
        raise ValueError("Unexpected vocabulary size")
    print(f"Tokenizer: {TOKENIZER_PATH}")
    print(f"SHA256: {digest(TOKENIZER_PATH)}")


if __name__ == "__main__":
    main()
