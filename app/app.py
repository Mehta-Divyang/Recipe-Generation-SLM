import re
import sys
import threading
import time
from pathlib import Path

import streamlit as st
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.config import TOKENIZER_PATH, RUN_DIR
from data_preprocessing.ingredient_text import quantity_present
from evaluation.metrics import added_ingredients, ingredient_matches, ingredient_mentioned
from inference.generate import RecipeGenerator

CHECKPOINT = RUN_DIR / "best.pt"
METHODS = {
    "quality": "Quality-aware (slower)",
    "auto": "Automatic (quality for short inputs, otherwise beam)",
    "beam": "Beam search",
    "greedy": "Greedy (fastest)",
    "sample": "Sampling",
}
CAUTION = (
    "AI-generated recipe. Ingredient quantities, cooking correctness and "
    "food safety are not verified. Review before cooking."
)


def parse_ingredients(text):
    return list(dict.fromkeys(
        re.sub(r"\s+", " ", item.strip()).lower()
        for item in re.split(r"[,;\n]", text) if item.strip()
    ))


def amount_present(line):
    return quantity_present(line) or bool(re.search(
        r"\b(?:to taste|as needed|as required)\b", line, flags=re.I
    ))


def recipe_checks(supplied, recipe):
    listed = recipe.get("ingredients", [])
    steps = recipe.get("steps", [])
    unlisted_staples = []
    # Conservative hints: water used for equipment or boiling may not need
    # a measured ingredient entry. Never silently insert ingredients.
    names = ("water", "oil", "salt", "pepper", "butter")
    for name in names:
        listed_match = ingredient_matches(name, listed)
        if name == "oil":
            listed_match |= any(re.search(r"\boil\b", line, re.I) for line in listed)
        if name in ("salt", "pepper"):
            listed_match |= any(re.search(rf"\b{name}\b", line, re.I) for line in listed)
        if not listed_match and any(ingredient_mentioned(name, step) for step in steps):
            unlisted_staples.append(name)
    return {
        "additional": added_ingredients(supplied, listed),
        "unmatched": [x for x in supplied if not ingredient_matches(x, listed)],
        "missing_amount": [x for x in listed if not amount_present(x)],
        "unlisted_staples": unlisted_staples,
    }


def export_recipe(recipe, supplied, checks):
    lines = [recipe["title"].title(), "", "Supplied ingredients:",
             *("- " + x for x in supplied), "", "Generated ingredients:",
             *("- " + x for x in recipe["ingredients"])]
    for key, heading in (
        ("additional", "Additional ingredients to obtain"),
        ("unmatched", "Supplied ingredients not matched"),
        ("missing_amount", "Quantities to confirm"),
        ("unlisted_staples", "Possible unlisted staples mentioned in instructions"),
    ):
        if checks[key]:
            lines.extend(["", heading + ":", *("- " + x for x in checks[key])])
    if not recipe.get("completed"):
        lines.extend(["", "Warning: generation was incomplete."])
    lines.extend(["", "Instructions:", *(
        f"{i}. {step}" for i, step in enumerate(recipe["steps"], 1)
    ), "", CAUTION])
    return "\n".join(lines)


def plain(value):
    # Display model text without allowing it to create Markdown links, HTML
    # or unintended headings. The export keeps the original model text.
    return re.sub(r"([\\`*_{}\[\]()#+.!|<>$~])", r"\\\1", str(value))


def sentence(value):
    value = str(value)
    return value[:1].upper() + value[1:]


@st.cache_resource(show_spinner=False)
def load_generator(checkpoint, device, checkpoint_mtime, tokenizer_mtime):
    # mtimes are part of the cache key, so replacing artifacts reloads them.
    return RecipeGenerator(checkpoint_path=Path(checkpoint), device=device), threading.Lock()


def main():
    st.set_page_config(page_title="Recipe Generator | SLM V3", page_icon="🍲", layout="wide")
    st.title("Recipe Generator")
    st.caption("Custom 50.28M-parameter Transformer · V3 fine-tuned model · Local inference")
    if not CHECKPOINT.is_file():
        st.error("V3 checkpoint not found.")
        st.code(str(CHECKPOINT), language=None)
        st.stop()
    if not TOKENIZER_PATH.is_file():
        st.error("The original V2-compatible tokenizer is missing.")
        st.code(str(TOKENIZER_PATH), language=None)
        st.stop()

    if "v3_recipe_result" not in st.session_state:
        st.session_state.v3_recipe_result = None

    with st.sidebar:
        st.header("Generation settings")
        device = st.selectbox(
            "Inference device",
            ["cuda", "cpu"] if torch.cuda.is_available() else ["cpu"],
            format_func=lambda x: "GPU (CUDA)" if x == "cuda" else "CPU",
        )
        method = st.selectbox("Decoding method", list(METHODS), format_func=METHODS.get,
                              help="Quality-aware ranks several candidates and may take tens of seconds.")
        with st.expander("Advanced options"):
            seed = int(st.number_input("Random seed", min_value=0, max_value=2147483647, value=42, step=1))
            temperature = st.slider("Sampling temperature", 0.3, 1.5, 0.8, 0.05)
            max_tokens = st.slider("Maximum generated tokens", 128, 639, 639, 1)
        st.caption("Checkpoint: V3 best.pt (selected by validation generation score).")

    controls, output = st.columns([1, 2], gap="large")
    with controls:
        with st.form("recipe_input"):
            text = st.text_area("Available ingredients", height=230,
                                placeholder="Chicken\nGarlic\nTomato\nOnion",
                                help="Enter ingredient names separated by commas or new lines. Distinguish fresh ingredients from prepared products.")
            submitted = st.form_submit_button("Generate recipe", type="primary", use_container_width=True)
        st.caption("The model may suggest additional ingredients. Check the generated list before cooking.")

    if submitted:
        st.session_state.v3_recipe_result = None
        supplied = parse_ingredients(text)
        if not supplied:
            controls.warning("Enter at least one ingredient.")
        else:
            try:
                with output:
                    with st.spinner("Generating your recipe..."):
                        generator, lock = load_generator(str(CHECKPOINT), device,
                                                         CHECKPOINT.stat().st_mtime_ns,
                                                         TOKENIZER_PATH.stat().st_mtime_ns)
                        resolved_method = ("quality" if len(supplied) <= 4 else "beam") if method == "auto" else method
                        with lock:
                            torch.manual_seed(seed)
                            if device == "cuda":
                                torch.cuda.synchronize()
                            start = time.perf_counter()
                            recipe = generator.generate(
                                supplied, method=resolved_method, max_new_tokens=max_tokens,
                                temperature=temperature,
                            )
                            if device == "cuda":
                                torch.cuda.synchronize()
                            elapsed = time.perf_counter() - start
                    st.session_state.v3_recipe_result = {
                        "supplied": supplied, "recipe": recipe, "elapsed": elapsed,
                        "device": device, "method": resolved_method, "seed": seed,
                    }
            except Exception as exc:
                output.error(f"Unable to generate recipe: {exc}")

    with output:
        record = st.session_state.v3_recipe_result
        if record is None:
            st.info("Enter available ingredients to get a recipe.")
            return
        supplied, recipe = record["supplied"], record["recipe"]
        if not recipe.get("title") or not recipe.get("ingredients") or not recipe.get("steps"):
            st.warning("The model did not produce a structured recipe. Try another seed or decoding method.")
            return

        st.header(plain(recipe["title"].title()))
        st.caption(f"{METHODS[record['method']]} · {record['device'].upper()} · Seed {record['seed']}")
        a, b, c = st.columns(3)
        a.metric("Steps", len(recipe["steps"]))
        b.metric("Generation time", f"{record['elapsed']:.1f} s")
        c.metric("Generated tokens", recipe.get("generated_tokens", 0))
        checks = recipe_checks(supplied, recipe)

        if not recipe.get("completed"):
            st.warning("Generation is incomplete. Do not rely on this recipe.")
        st.subheader("Ingredients")
        for item in recipe["ingredients"]:
            st.markdown("- " + plain(sentence(item)))
        if checks["additional"]:
            st.subheader("Additional ingredients to obtain")
            for item in checks["additional"]:
                st.markdown("- " + plain(sentence(item)))
        if checks["unmatched"]:
            st.warning("Supplied ingredients not matched: " + ", ".join(checks["unmatched"]))
        if checks["missing_amount"]:
            st.warning("Confirm missing quantities: " + "; ".join(checks["missing_amount"]))
        if checks["unlisted_staples"]:
            st.info("Possible unlisted staples in instructions: " + ", ".join(checks["unlisted_staples"])
                    + ". Check whether they are needed.")
        st.subheader("Cooking instructions")
        for i, step in enumerate(recipe["steps"], 1):
            with st.container(border=True):
                st.markdown(f"**Step {i}**")
                st.markdown(plain(sentence(step)))

        st.download_button(
            "Download recipe (.txt)", export_recipe(recipe, supplied, checks),
            file_name="generated_recipe.txt", mime="text/plain",
            use_container_width=True,
        )
        st.caption(CAUTION + " Ingredient checks are approximate, not a safety or quality certification.")


if __name__ == "__main__":
    main()
