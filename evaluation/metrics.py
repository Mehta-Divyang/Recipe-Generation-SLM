import re
from collections import Counter
from functools import lru_cache
from nltk.stem import SnowballStemmer
from data_preprocessing.ingredient_text import ingredient_name

STEMMER = SnowballStemmer("english")
DESCRIPTORS = {"fresh", "chopped", "diced", "sliced", "minced", "crushed",
               "boneless", "skinless", "lean", "small", "medium", "large", "clove",
               "cloves", "fillet", "fillets", "extra", "virgin", "natural", "style",
               "all", "purpose", "cut"}

@lru_cache(maxsize=50000)
def stem(w):
    return STEMMER.stem(w)

def words(text):
    return re.findall(r"[a-z0-9]+", text.lower())

def normalized(text):
    return tuple(stem(w) for w in words(text))

DESCRIPTOR_STEMS = {stem(w) for w in DESCRIPTORS}

def forms(text):
    full = normalized(ingredient_name(text))
    short = tuple(w for w in full if w not in DESCRIPTOR_STEMS)
    return {x for x in (full, short) if x}

def equivalent(a, b):
    if forms(a) & forms(b):
        return True
    aa, bb = ingredient_name(a), ingredient_name(b)
    return ({aa, bb} <= {"salt", "salt and pepper"} or
            {aa, bb} <= {"pepper", "black pepper", "salt and pepper"} and "salt and pepper" in {aa, bb})

def contains(tokens, phrase):
    return bool(phrase) and any(tokens[i:i+len(phrase)] == phrase for i in range(len(tokens)-len(phrase)+1))

def ingredient_mentioned(ingredient, step_text):
    tokens = normalized(step_text)
    raw_tomato = any(p == (stem("tomato"),) for p in forms(ingredient))
    for phrase in forms(ingredient):
        for i in range(len(tokens)-len(phrase)+1):
            if tokens[i:i+len(phrase)] != phrase:
                continue
            if raw_tomato:
                before = tokens[i-1] if i else ""
                after = tokens[i+len(phrase)] if i+len(phrase) < len(tokens) else ""
                if before in {stem(x) for x in ("canned", "tinned", "dried", "stewed", "crushed")} or after in {stem(x) for x in ("sauce", "paste", "puree", "juice", "ketchup")}:
                    continue
            return True
    return False

def ingredient_matches(ingredient, listed):
    return any(equivalent(ingredient, item) for item in listed)

def added_ingredients(supplied, generated):
    return [item for item in generated if not ingredient_matches(item, supplied)]

def assess(supplied, reference_ingredients, recipe):
    if not recipe.get("completed") or not recipe.get("ingredients") or not recipe.get("steps"):
        return {"input_list_coverage": 0.0, "ingredient_coverage": 0.0, "list_instruction_coverage": 0.0,
                "potential_extra_ingredient_rate": 0.0, "unexpected_extra_ingredient_rate": 1.0,
                "repeated_step_rate": 0.0, "completed": 0.0, "generated_tokens": recipe.get("generated_tokens", 0),
                "generated_steps": len(recipe.get("steps", []))}
    steps = [normalized(step) for step in recipe["steps"]]
    generated = recipe["ingredients"]
    def coverage(ingredients):
        return sum(any(ingredient_mentioned(ing, step) for step in recipe["steps"])
                   for ing in ingredients) / max(1, len(ingredients))
    return {
        "input_list_coverage": sum(ingredient_matches(i, generated) for i in supplied) / max(1, len(supplied)),
        "ingredient_coverage": coverage(supplied),
        "list_instruction_coverage": coverage(generated),
        # Additional ingredients are deliberate when the prompt is a subset.
        "potential_extra_ingredient_rate": float(bool(added_ingredients(supplied, generated))),
        # Reference-relative proxy, not proof of hallucination.
        "unexpected_extra_ingredient_rate": float(bool(added_ingredients(reference_ingredients, generated))),
        "repeated_step_rate": (len(steps) - len(set(steps))) / max(1, len(steps)),
        "completed": 1.0,
        "generated_tokens": recipe.get("generated_tokens", 0),
        "generated_steps": len(steps),
    }

def aggregate(rows):
    if not rows:
        raise ValueError("No evaluation rows")
    return {key: sum(float(r[key]) for r in rows) / len(rows) for key in rows[0]}

def selection_score(metrics):
    return (
        0.50 * metrics["ingredient_coverage"]
        + 0.30 * metrics["input_list_coverage"]
        + 0.20 * metrics["list_instruction_coverage"]
        - 0.20 * metrics["unexpected_extra_ingredient_rate"]
        - 0.15 * (1 - metrics["completed"])
    )
