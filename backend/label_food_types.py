"""
Give every product that can appear in a basket a short food type ("tuna", "peas", "beef mince")
and save it to food_types.json. The solver allows at most one product per food type within a
category, so a basket can't fill up with near-identical products (two brands of mushy peas,
tuna in brine + tuna in spring water).

Run once, and again whenever foodtiers.json changes:
    cd backend
    python label_food_types.py
"""
import contextlib
import io
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.output_parsers import JsonOutputParser

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)  # main.py loads foodtiers.json from the working directory
sys.path.insert(0, HERE)
with contextlib.redirect_stdout(io.StringIO()):
    import main  # reuse the app's own product filters, categories and LLM

OUT_PATH = os.path.join(HERE, "food_types.json")
MAX_PER_REQUEST = 220  # a whole category per request where possible, so labels stay consistent

LABEL_PROMPT = """You label UK supermarket products with the food they are, written the way it would be on a shopping list.
All products in the list come from the same aisle, so make sure the same food always gets the same label.

Rules:
- 1 to 3 words, lowercase.
- Ignore brand, size, weight, pack count, range (Finest, Organic, Value), origin (British, Scottish) and fat %.
- Ignore how it is stored or packed: fresh, frozen, tinned, chilled, in brine, in spring water, in oil, in juice.
- Ignore preparation that doesn't change the food: chopped, sliced, diced, mushy, florets, chunks, fillets, mini.
- Keep what makes it a different food: the animal and the cut (chicken breast, chicken thighs, chicken drumsticks,
  whole chicken, beef mince, pork mince, pork chops), the fish (tuna, salmon, basa, cod), the vegetable
  (broccoli, cauliflower, spinach), the bean (baked beans, kidney beans, chickpeas, lentils).
- A mix is its own type: "mixed vegetables", "stir fry vegetables".
- A flavoured or marinated product keeps its main food: "Sweet Chilli Basa Fillets" -> "basa".
- A ready meal is labelled by its dish: "chicken curry", "lasagne".

Examples:
Tesco Tuna Chunks In Brine 4 X 145G -> tuna
John West No Drain Fridge Pot Tuna Steak with a Little Spring Water 110g -> tuna
Tesco British Mushy Peas 300G -> peas
Grower's Harvest Garden Peas 900G -> peas
Tesco Very Fine Whole Green Beans 900G -> green beans
Tesco Lean Beef Steak Mince 5% Fat 500g -> beef mince
Tesco Finest 5% Pork Mince 500g -> pork mince
Tesco Chicken Breast Mini Fillets 650g -> chicken breast
Tesco Large Chicken Fillet Pack 1.6Kg -> chicken breast
Tesco Whole Roast Chicken (1.16kg - 1.47kg) -> whole chicken
Tesco Italian Chopped Tomatoes 400G -> tomatoes
Tesco Leaf Spinach 900G -> spinach
Tesco 0% Fat Greek Style Yogurt 500G -> greek yogurt
H.W. Nevill's Medium Sliced White Bread 800g -> white bread
Grower's Harvest Porridge Oats 1Kg -> oats

You get a numbered list. Reply with JSON only, one label per number: {"1": "label", "2": "label", ...}"""

normalise = main.normalise_label  # same spelling rules the solver uses


def eligible_products() -> dict[str, list[str]]:
    """Every product the solver could ever see (tier 1/2, reliable nutrition), grouped by category."""
    sources = main.all_foods_flat + (main.indexed_items if main.USE_FAISS else [])
    names = {
        item["name"] for item in sources
        if item.get("tier") in (1, 2) and main._has_reliable_nutrition(item)
    }
    by_cat: dict[str, list[str]] = defaultdict(list)
    for name in sorted(names, key=str.lower):
        by_cat[main._get_category(name)].append(name)
    return by_cat


def label_chunk(names: list[str], used: list[str]) -> dict[str, str]:
    numbered = "\n".join(f"{i}. {name}" for i, name in enumerate(names, 1))
    if used:
        numbered = ("Labels already used for this aisle (reuse one whenever the product is the same food):\n"
                    + ", ".join(sorted(set(used))) + "\n\nProducts:\n" + numbered)
    reply = main.llm.invoke([SystemMessage(content=LABEL_PROMPT), HumanMessage(content=numbered)]).content
    try:
        result = JsonOutputParser().parse(reply)
    except Exception as e:
        print(f"  could not read a reply ({e}), those products will be retried")
        return {}
    if not isinstance(result, dict):
        return {}
    labels = {}
    for i, name in enumerate(names, 1):
        label = result.get(str(i))
        if isinstance(label, str) and label.strip():
            labels[name] = " ".join(label.lower().split())
    return labels


def label_category(cat: str, names: list[str]) -> dict[str, str]:
    """Label one category; later chunks see the labels already used, so they reuse them."""
    labels: dict[str, str] = {}
    for start in range(0, len(names), MAX_PER_REQUEST):
        labels.update(label_chunk(names[start:start + MAX_PER_REQUEST], list(labels.values())))
    missing = [n for n in names if n not in labels]
    if missing:
        labels.update(label_chunk(missing, list(labels.values())))
    print(f"  {cat}: {len(labels)}/{len(names)} labelled")
    return labels


def main_run():
    by_cat = eligible_products()
    total = sum(len(v) for v in by_cat.values())
    print(f"Labelling {total} products across {len(by_cat)} categories...")
    raw: dict[str, str] = {}
    with ThreadPoolExecutor(max_workers=5) as pool:
        for result in pool.map(lambda kv: label_category(*kv), sorted(by_cat.items())):
            raw.update(result)

    # Same normalised key -> one shared label (the most common spelling the model used)
    spellings: dict[str, Counter] = defaultdict(Counter)
    for label in raw.values():
        spellings[normalise(label)][label] += 1
    shared = {key: counts.most_common(1)[0][0] for key, counts in spellings.items()}
    labels = {name: shared[normalise(label)] for name, label in raw.items()}

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(dict(sorted(labels.items())), f, indent=1, ensure_ascii=False)

    unlabelled = total - len(labels)
    counts = Counter(labels.values())
    print(f"\nSaved {len(labels)} products, {len(counts)} food types -> {OUT_PATH}")
    if unlabelled:
        print(f"{unlabelled} products got no label; each counts as its own type")
    print("Most common food types:", ", ".join(f"{t} ({c})" for t, c in counts.most_common(15)))


if __name__ == "__main__":
    main_run()
