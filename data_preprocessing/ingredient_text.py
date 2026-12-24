"""Conservative quantity removal for encoder input; measured target stays intact."""
import re
import unicodedata

FRACTIONS = str.maketrans({"½":" 1/2 ", "¼":" 1/4 ", "¾":" 3/4 ", "⅓":" 1/3 ", "⅔":" 2/3 ", "⅛":" 1/8 ", "⅜":" 3/8 ", "⅝":" 5/8 ", "⅞":" 7/8 "})
NUMBER = r"(?:\d+\s*/\s*\d+|\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|half|quarter)"
AMOUNT = rf"{NUMBER}(?:\s+(?:and\s+)?\d+\s*/\s*\d+)?(?:\s*(?:-|–|to)\s*{NUMBER})?"
UNIT = r"(?:fluid\s+ounces?|fl\.?\s*oz\.?|tablespoons?|tbsp\.?|tbs\.?|teaspoons?|tsp\.?|cups?|ounces?|oz\.?|pounds?|lbs?\.?|kilograms?|kg\.?|grams?|g\.?|millilit(?:er|re)s?|ml\.?|lit(?:er|re)s?|l\.?|quarts?|qt\.?|pints?|pt\.?|gallons?|gal\.?|c\.|packages?|pkgs?\.?|cans?|jars?|bottles?|boxes|bags?|sticks?|heads?|cloves?|sprigs?|pinch(?:es)?|dash(?:es)?|bunch(?:es)?|slices?|pieces?|handfuls?)"
SIZE = r"(?:very\s+)?(?:large|small|medium|extra-large|jumbo|whole)"
CUT = r"(?:finely\s+|coarsely\s+|thinly\s+|roughly\s+)?(?:chopped|diced|sliced|minced|peeled|trimmed|halved|quartered|cubed|grated)"
PREP_LEAD = re.compile(rf"^{CUT}\s+", re.I)
TAIL = re.compile(r"\s*,\s*(?=(?:finely |coarsely |thinly |roughly )?(?:chopped|diced|sliced|minced|peeled|trimmed|halved|quartered|cubed|grated|divided|at room temperature|softened|for garnish|for serving|to taste|plus more|cut into|cut in|seeded|drained)\b).*$", re.I)
AMBIG_FRACTION = re.compile(r"^\s*(?:\d+\s+)?(?:12|14|34|13|23|18|38|58|78)\s+(?:cups?|c\.|tablespoons?|tbsp\.?|teaspoons?|tsp\.?)\b", re.I)
HEADER = re.compile(r"^(?:for\s+)?(?:the\s+)?(?:sauce|dressing|marinade|filling|topping|garnish|batter|dough|crust|cake|frosting|coating|brine|salad|vinaigrette|glaze|pesto|salsa|syrup|assembly|equipment|ingredients|optional ingredients|special equipment)\s*:?$", re.I)
EQUIPMENT = re.compile(r"^(?:special equipment|equipment|a |an )?.*\b(?:inch|inches|cm|quart)\b.*\b(?:pan|dish|skillet|mold|tin|pot|rack|cutter|skewers?)\s*$", re.I)

def clean(text):
    text = unicodedata.normalize("NFKC", str(text).translate(FRACTIONS))
    return re.sub(r"\s+", " ", text).strip()

def header(text):
    return bool(HEADER.fullmatch(text.strip()) and (text.strip().endswith(":") or text.lower().startswith(("for ", "equipment", "special equipment", "ingredients"))))

def quantity_present(text):
    return bool(re.match(rf"^(?:about\s+|approximately\s+)?(?:{NUMBER}|a\s+(?:pinch|dash|handful))\b", clean(text), re.I))

def ingredient_name(text):
    s = clean(text).lower()
    s = re.sub(r"^(?:about|approximately|optional|extra)\s+", "", s)
    package = re.search(r"\b(?:cans?|jars?|bottles?)\b", s)
    prefix = re.match(rf"^{AMOUNT}\s*", s)
    if prefix:
        s = s[prefix.end():]
        # Package weight and equivalent metric measures are not ingredient names.
        s = re.sub(r"^\([^)]*\)\s*", "", s)
        s = re.sub(rf"^{SIZE}\s+", "", s)
        m = re.match(rf"^{UNIT}(?=\s|,|$)\s*,?\s*(?:of\s+)?", s, re.I)
        if m:
            s = s[m.end():]
            s = re.sub(r"^\([^)]*\)\s*", "", s)
            s = re.sub(rf"^(?:plus|and)\s+{AMOUNT}\s*{UNIT}\s+", "", s)
            s = re.sub(rf"^{SIZE}\s+", "", s)
    s = re.sub(r"^(?:a|an)\s+(?:pinch|dash|handful)\s+of\s+", "", s)
    s = TAIL.sub("", s)
    s = re.sub(r"\s*\([^)]*\)\s*$", "", s)
    s = re.sub(r"\s+(?:to taste|for garnish|for serving|as needed|divided|plus more)\s*$", "", s)
    s = PREP_LEAD.sub("", s)
    s = re.sub(r"\bgarlic cloves?\b", "garlic", s)
    s = re.sub(r"\bcloves? of garlic\b", "garlic", s)
    s = re.sub(r"\b(tomatoes|potatoes|onions|carrots|eggs|cloves)\b", lambda m: {"tomatoes":"tomato","potatoes":"potato","onions":"onion","carrots":"carrot","eggs":"egg","cloves":"clove"}[m[0]], s)
    # Preserve packaged tomato states even when the can itself was the unit.
    if package and re.search(r"\btomato\b", s) and not re.search(r"\b(?:sauce|paste|puree|purée|juice|ketchup|canned|tinned|sun-dried|dried|fire-roasted|stewed)\b", s):
        s = "canned " + s
    return s.strip(" ,;:-.")

def is_ambiguous(text):
    return bool(AMBIG_FRACTION.search(clean(text)) or re.search(r"\b(?:none|null|nan)\b|\b(?:13|12|14|23|34)\s*/\s*0\b", text, re.I))
