from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Dict, Any, Optional
import json
import os
import re
import numpy as np
import faiss
from pulp import LpProblem, LpVariable, LpMinimize, lpSum, value, PULP_CBC_CMD, LpStatus
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.output_parsers import JsonOutputParser
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Food data ---
try:
    with open("foodtiers.json", "r", encoding="utf-8") as f:
        food_data = json.load(f)
except FileNotFoundError:
    food_data = {"tier1": [], "tier2": [], "tier3": []}

all_foods_flat = [item for tier_items in food_data.values() for item in tier_items]

# --- FAISS ---
INDEX_PATH = os.path.join(os.path.dirname(__file__), "food_index.faiss")
ITEMS_PATH = os.path.join(os.path.dirname(__file__), "food_index_items.json")

try:
    faiss_index = faiss.read_index(INDEX_PATH)
    with open(ITEMS_PATH, "r", encoding="utf-8") as f:
        indexed_items = json.load(f)
    embeddings_model = OpenAIEmbeddings(model="text-embedding-3-small", openai_api_key=OPENAI_API_KEY)
    USE_FAISS = True
    print(f"FAISS index loaded — {faiss_index.ntotal} items available")
except Exception as e:
    USE_FAISS = False
    print(f"FAISS index not found, using default selection ({e})")

# --- Food types (built by label_food_types.py) ---
# Maps product name -> what the food is ("tuna", "peas"), so the solver can block near-identical products
FOOD_TYPES_PATH = os.path.join(os.path.dirname(__file__), "food_types.json")
try:
    with open(FOOD_TYPES_PATH, "r", encoding="utf-8") as f:
        FOOD_TYPES: dict[str, str] = json.load(f)
    print(f"Food types loaded — {len(FOOD_TYPES)} products, {len(set(FOOD_TYPES.values()))} types")
except (FileNotFoundError, json.JSONDecodeError) as e:
    FOOD_TYPES = {}
    print(f"Food types not loaded, near-duplicate products won't be blocked ({e})")


def _food_type(name: str) -> str:
    """Unlabelled products count as their own type, so they're never grouped with anything."""
    return FOOD_TYPES.get(name) or name.lower()


# Words that describe how a food is cut or prepared, not what it is
_FILLER_WORDS = {"fillet", "mini", "sliced", "slice", "diced", "chunk", "floret", "cooked", "portion", "piece"}


def _singular(word: str) -> str:
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"        # berries -> berry
    if len(word) > 4 and word.endswith("oes"):
        return word[:-2]              # tomatoes -> tomato
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]              # peas -> pea, breasts -> breast
    return word


def normalise_label(label: str) -> str:
    """Spelling-proof form of a label, so 'Chicken Breasts' and 'chicken breast fillets' match."""
    words = re.sub(r"[^a-z ]", " ", label.lower().replace("&", " and ").replace("yoghurt", "yogurt")).split()
    words = [_singular(w) for w in words]
    kept = [w for w in words if w not in _FILLER_WORDS]
    return " ".join(kept or words)


def _label_words(name: str) -> frozenset[str]:
    return frozenset(normalise_label(_food_type(name)).split())


# Safety net for labelling slips: same-category products whose embeddings are this similar are
# variants of one product (pink vs red tinned salmon, breast fillets vs mini fillets). The closest
# genuinely different foods (broccoli vs cauliflower) score about 0.88.
NEAR_IDENTICAL = 0.95
_INDEX_POS = {item["name"]: i for i, item in enumerate(indexed_items)} if USE_FAISS else {}


def _same_food_pairs(names: list[str], cats: list[str]) -> list[tuple[int, int]]:
    """
    Index pairs in the same category that count as the same food: one label covers the other
    ('peas' covers 'mushy peas', 'salmon' covers 'smoked salmon'), or the products are near-identical.
    """
    pairs = set()
    words = [_label_words(name) for name in names]
    for a in range(len(names)):
        for b in range(a + 1, len(names)):
            if cats[a] == cats[b] and (words[a] <= words[b] or words[b] <= words[a]):
                pairs.add((a, b))

    in_index = [i for i, name in enumerate(names) if name in _INDEX_POS]
    if len(in_index) > 1:
        vectors = np.array([faiss_index.reconstruct(_INDEX_POS[names[i]]) for i in in_index], dtype=np.float32)
        faiss.normalize_L2(vectors)
        similarity = vectors @ vectors.T
        for x, a in enumerate(in_index):
            for y in range(x + 1, len(in_index)):
                b = in_index[y]
                if cats[a] == cats[b] and similarity[x, y] >= NEAR_IDENTICAL:
                    pairs.add((a, b))
    return sorted(pairs)

# --- LLM ---
llm = ChatOpenAI(model="gpt-5.4-mini-2026-03-17", openai_api_key=OPENAI_API_KEY)

# --- Category system ---
# First match wins: turkey and fish come before beef_pork so "turkey mince" and "tuna steak" land correctly
CATEGORY_PATTERNS = {
    'chicken':      r'chicken',
    'turkey':       r'turkey',
    'fish':         r'tuna|salmon|mackerel|cod|fish|sardine|haddock|prawn|\bbasa\b|crab|scampi|\bhake\b|pollock'
                    r'|plaice|trout|sea ?bass|\bsquid\b|mussel|\banchov|kipper',
    'beef_pork':    r'beef|pork|mince|steak|lamb',
    'eggs':         r'\beggs?\b',
    'peas_beans':   r'peas|bean|lentil|chickpea',
    'vegetables':   r'broccoli|carrot|spinach|tomato|cucumber|pepper|onion|courgette|cabbage|kale'
                    r'|sweet potato|mixed veg|vegetables|sweetcorn|mushroom|lettuce|celery|cauliflower',
    'oats':         r'\boats?\b|porridge',
    'rice':         r'rice',
    'pasta':        r'pasta|penne|spaghetti|macaroni|noodle',
    'bread':        r'\bbreads?\b|flatbread|wrap|tortilla',
    'dairy_yogurt': r'yogurt|yoghurt',
    'dairy_cheese': r'cheese|cottage',
    'dairy_milk':   r'milk',
    'fruit':        r'apple|banana|berr|orange|mango|pineapple',
}
_CATEGORY_RE = {cat: re.compile(pattern, re.IGNORECASE) for cat, pattern in CATEGORY_PATTERNS.items()}

PROTEIN_CATS = {'chicken', 'beef_pork', 'turkey', 'fish', 'eggs'}
VEG_CATS = {'vegetables', 'peas_beans', 'fruit'}
STAPLE_CATS = {'oats', 'rice', 'pasta', 'bread'}
DAIRY_CATS = {'dairy_yogurt', 'dairy_cheese', 'dairy_milk'}
STAPLE_KEYWORDS = ['oat', 'porridge', 'bread', 'wrap', 'tortilla', 'pitta', 'bagel']

# Maps LP internal categories → frontend category strings
_LP_TO_FRONTEND = {
    'chicken': 'meat_poultry', 'beef_pork': 'meat_poultry',
    'turkey': 'meat_poultry', 'fish': 'meat_poultry', 'eggs': 'meat_poultry',
    'vegetables': 'fruits_veg', 'peas_beans': 'fruits_veg', 'fruit': 'fruits_veg',
    'oats': 'staples', 'rice': 'staples', 'pasta': 'staples', 'bread': 'staples',
    'dairy_yogurt': 'dairy', 'dairy_cheese': 'dairy', 'dairy_milk': 'dairy',
    'other': 'staples',
}


def _get_category(name: str) -> str:
    for cat, pattern in _CATEGORY_RE.items():
        if pattern.search(name):
            return cat
    return 'other'


def _has_reliable_nutrition(item: dict) -> bool:
    if item.get("caloriesTotal", 0) < 50:
        return False
    if item.get("caloriesTotal", 0) > 5000:
        return False
    if item.get("weight", 0) != 100:
        return True
    name_lower = item.get("name", "").lower()
    return "100g" in name_lower or "100 g" in name_lower


def _build_base_pool(items: list) -> list:
    """Build a category-balanced base pool from tier-1 items."""
    LIMITS = {
        'chicken': 15, 'beef_pork': 12, 'turkey': 5, 'fish': 12,
        'eggs': 5, 'peas_beans': 8, 'vegetables': 15, 'oats': 3,
        'rice': 8, 'pasta': 8, 'bread': 6, 'dairy_yogurt': 5,
        'dairy_cheese': 5, 'dairy_milk': 4, 'fruit': 6, 'other': 10,
    }

    counts = {cat: 0 for cat in LIMITS}
    selected = []
    seen = set()

    for item in items:
        if item['name'] in seen:
            continue
        cat = _get_category(item['name'])
        if counts.get(cat, 0) < LIMITS.get(cat, 5):
            selected.append(item)
            seen.add(item['name'])
            counts[cat] = counts.get(cat, 0) + 1

    return selected


# Category-balanced base pool — tier 1 + tier 2 bread/wraps
_tier1_reliable = [
    item for item in all_foods_flat
    if item.get("tier") == 1 and _has_reliable_nutrition(item)
]
_tier2_bread = [
    item for item in all_foods_flat
    if item.get("tier") == 2 and _has_reliable_nutrition(item)
    and any(kw in item["name"].lower() for kw in ["bread", "wrap", "tortilla", "pitta", "bagel"])
]
_base_pool = _build_base_pool(_tier1_reliable + _tier2_bread)


def get_candidate_foods(preferences: str) -> list:
    """Return a balanced pool: base pool + FAISS preference-matched items."""
    if not USE_FAISS:
        print("[FAISS] NOT active — using first 100 items from foodtiers.json")
        return all_foods_flat[:100]

    if not preferences.strip():
        print(f"[FAISS] No preferences — using base pool only ({len(_base_pool)} items)")
        return _base_pool

    query = preferences.strip()
    print(f"[FAISS] Searching with query: '{query}'")

    query_vector = np.array([embeddings_model.embed_query(query)], dtype=np.float32)
    faiss.normalize_L2(query_vector)
    _, indices = faiss_index.search(query_vector, 150)

    FAISS_CAT_LIMITS = {
        "vegetables": 5, "peas_beans": 3, "fruit": 3,
        "oats": 2, "rice": 2, "pasta": 2, "bread": 2,
    }

    faiss_counts = {}
    faiss_results = []
    for i in indices[0]:
        if len(faiss_results) >= 40:
            break
        if i >= len(indexed_items):
            continue
        item = indexed_items[i]
        if item.get("tier", 3) not in (1, 2) or not _has_reliable_nutrition(item):
            continue
        cat = _get_category(item["name"])
        limit = FAISS_CAT_LIMITS.get(cat, 40)
        if faiss_counts.get(cat, 0) < limit:
            faiss_results.append(item)
            faiss_counts[cat] = faiss_counts.get(cat, 0) + 1

    print(f"[FAISS] Returned {len(faiss_results)} preference-matched items")
    for item in faiss_results:
        print(f"  - {item['name']} (tier {item['tier']})")

    seen = {item["name"] for item in _base_pool}
    combined = list(_base_pool)
    for item in faiss_results:
        if item["name"] not in seen:
            seen.add(item["name"])
            combined.append(item)

    print(f"[FAISS] Final pool: {len(combined)} items ({len(_base_pool)} base + {len(combined) - len(_base_pool)} FAISS unique)")
    return combined


# Condiments and sauces — low calorie, low protein, waste of budget
EXCLUDE_KEYWORDS = ['mustard', 'ketchup', 'sauce', 'seasoning', 'dressing',
                    'vinegar', 'mayo', 'syrup', 'jam', 'pickle', 'relish']

# Max total quantities per LP category (prevents buying 10 chicken packs)
CATEGORY_MAX_QTY = {
    'chicken': 8, 'beef_pork': 6, 'turkey': 4, 'fish': 6,
    'eggs': 4, 'peas_beans': 4, 'vegetables': 10, 'oats': 2,
    'rice': 4, 'pasta': 4, 'bread': 3, 'dairy_yogurt': 4,
    'dairy_cheese': 4, 'dairy_milk': 4, 'fruit': 6, 'other': 2,
}

MIN_DIFFERENT_VEGETABLES = 2  # real vegetables, not counting peas/beans or fruit

# Tried in order until one gives a basket; protein and the budget ceiling are never loosened
RELAX_LADDER = [
    {"label": "strict", "spend_floor": 0.85, "cal_band": (0.97, 1.03), "staple_products": 1},
    {"label": "no minimum spend", "spend_floor": 0.0, "cal_band": (0.97, 1.03), "staple_products": 1},
    {"label": "two products per staple", "spend_floor": 0.0, "cal_band": (0.97, 1.03), "staple_products": 2},
    {"label": "calories within 7%", "spend_floor": 0.0, "cal_band": (0.93, 1.07), "staple_products": 2},
]


def _max_products(cat: str, rules: dict) -> int | None:
    """How many different products a basket may hold in this category (None = no limit)."""
    if cat in STAPLE_CATS:
        return rules["staple_products"]
    if cat in ('dairy_milk', 'dairy_yogurt'):
        return 1
    if cat in PROTEIN_CATS:
        return 2
    return None


def _prepare_pool(candidate_pool: list) -> list:
    """Drop duplicates, unreliable nutrition, condiments and raw flour from the candidate pool."""
    seen_names: set[str] = set()
    items = []
    for item in candidate_pool:
        if item['name'] in seen_names or not _has_reliable_nutrition(item):
            continue
        seen_names.add(item['name'])
        name = item['name'].lower()
        if any(kw in name for kw in EXCLUDE_KEYWORDS):
            continue
        # Raw flour and baking mixes are the cheapest calorie source, so the solver over-picks them; flour wraps are fine
        if re.search(r'flour|bread mix|dough mix|baking mix|batter mix', name) and not any(kw in name for kw in ('tortilla', 'wrap')):
            continue
        items.append(item)
    return items


def _solve_basket(items: list, cats: list, weekly_calories: int, weekly_protein: int,
                  budget: float, rules: dict) -> list | None:
    """Min-cost integer program under `rules`; returns None unless the solver proves an optimal basket."""
    n = len(items)
    prob = LpProblem("basket_select", LpMinimize)

    qty = [LpVariable(f"q{i}", lowBound=0, upBound=2, cat="Integer") for i in range(n)]
    picked = [LpVariable(f"p{i}", cat="Binary") for i in range(n)]

    spend = lpSum(items[i]["price"] * qty[i] for i in range(n))
    calories = lpSum(items[i]["caloriesTotal"] * qty[i] for i in range(n))
    protein = lpSum(items[i]["proteinTotal"] * qty[i] for i in range(n))

    prob += spend

    for i in range(n):
        prob += qty[i] <= 2 * picked[i]
        prob += qty[i] >= picked[i]

    cal_lo, cal_hi = rules["cal_band"]
    prob += calories >= weekly_calories * cal_lo
    prob += calories <= weekly_calories * cal_hi
    prob += protein >= weekly_protein
    prob += spend <= budget
    if rules["spend_floor"]:
        # Forces variety — can't hit the floor with one cheap item
        prob += spend >= budget * rules["spend_floor"]

    # Animal protein: at least 50% of protein target from meat/fish/eggs
    animal_idx = [i for i in range(n) if cats[i] in PROTEIN_CATS]
    if animal_idx:
        prob += lpSum(items[i]["proteinTotal"] * qty[i] for i in animal_idx) >= weekly_protein * 0.5

    veg_idx    = [i for i in range(n) if cats[i] in VEG_CATS]
    staple_idx = [i for i in range(n) if cats[i] in STAPLE_CATS]
    dairy_idx  = [i for i in range(n) if cats[i] in DAIRY_CATS]
    if animal_idx: prob += lpSum(qty[i] for i in animal_idx) >= 3
    if veg_idx:    prob += lpSum(qty[i] for i in veg_idx) >= 4
    if staple_idx: prob += lpSum(qty[i] for i in staple_idx) >= 1
    if dairy_idx:  prob += lpSum(qty[i] for i in dairy_idx) >= 1

    # Peas and beans are the cheapest way to meet the veg minimum, so require real vegetables too
    real_veg_idx = [i for i in range(n) if cats[i] == 'vegetables']
    prob += lpSum(picked[i] for i in real_veg_idx) >= MIN_DIFFERENT_VEGETABLES

    # At most one product per food: no two brands of mushy peas, no tuna in brine + in spring water
    for a, b in _same_food_pairs([item["name"] for item in items], cats):
        prob += picked[a] + picked[b] <= 1

    # Sorted so constraint order (and the solver's tie-breaking) doesn't change between server restarts
    for cat in sorted(set(cats)):
        cat_idx = [i for i in range(n) if cats[i] == cat]
        if cat in CATEGORY_MAX_QTY:
            prob += lpSum(qty[i] for i in cat_idx) <= CATEGORY_MAX_QTY[cat]
        max_products = _max_products(cat, rules)
        if max_products is not None:
            prob += lpSum(picked[i] for i in cat_idx) <= max_products

    prob.solve(PULP_CBC_CMD(msg=0))
    if LpStatus[prob.status] != "Optimal":
        return None

    basket = []
    for i, item in enumerate(items):
        q = int(round(value(qty[i])))
        if q > 0:
            basket.append({**item, "quantity": q, "lp_category": cats[i]})
    return basket


def lp_select_basket(candidate_pool: list, weekly_calories: int, weekly_protein: int,
                     budget: float) -> tuple[list, dict] | tuple[None, None]:
    """
    Phase 1: pick items and quantities at minimum cost. Tries RELAX_LADDER in order
    and returns (basket, rules used), or (None, None) if no rule set can be met.
    """
    items = _prepare_pool(candidate_pool)
    cats = [_get_category(item['name']) for item in items]
    print(f"[LP] Running on pool of {len(items)} items | targets: {weekly_calories} cal, {weekly_protein}g protein, £{budget}")

    for rules in RELAX_LADDER:
        basket = _solve_basket(items, cats, weekly_calories, weekly_protein, budget, rules)
        if basket is not None:
            print(f"[LP] Optimal with rules '{rules['label']}' — {len(basket)} items")
            return basket, rules
        print(f"[LP] Infeasible with rules '{rules['label']}'")
    return None, None


def _basket_fits(basket: list, weekly_calories: int, weekly_protein: int, budget: float, rules: dict) -> bool:
    """Check a basket against the same guarantees the solver enforced under `rules`."""
    calories = sum(i["caloriesTotal"] * i["quantity"] for i in basket)
    protein = sum(i["proteinTotal"] * i["quantity"] for i in basket)
    spend = sum(i["price"] * i["quantity"] for i in basket)
    animal = sum(i["proteinTotal"] * i["quantity"] for i in basket if i["lp_category"] in PROTEIN_CATS)

    cal_lo, cal_hi = rules["cal_band"]
    if not weekly_calories * cal_lo <= calories <= weekly_calories * cal_hi:
        return False
    if protein < weekly_protein or animal < weekly_protein * 0.5:
        return False
    if spend > budget + 1e-6 or spend < budget * rules["spend_floor"] - 1e-6:
        return False
    if len({i["name"] for i in basket}) != len(basket):
        return False
    if _same_food_pairs([i["name"] for i in basket], [i["lp_category"] for i in basket]):
        return False
    if sum(1 for i in basket if i["lp_category"] == 'vegetables') < MIN_DIFFERENT_VEGETABLES:
        return False

    products_per_cat: dict[str, int] = {}
    qty_per_cat: dict[str, int] = {}
    for i in basket:
        cat = i["lp_category"]
        products_per_cat[cat] = products_per_cat.get(cat, 0) + 1
        qty_per_cat[cat] = qty_per_cat.get(cat, 0) + i["quantity"]
    for cat, count in products_per_cat.items():
        max_products = _max_products(cat, rules)
        if max_products is not None and count > max_products:
            return False
        if qty_per_cat[cat] > CATEGORY_MAX_QTY.get(cat, qty_per_cat[cat]):
            return False
    return True


def ai_curate_basket(lp_basket: list, candidate_pool: list, preferences: str, weekly_calories: int,
                     weekly_protein: int, budget: float, rules: dict) -> list:
    """
    Phase 2: AI swaps up to 30% of protein items to match user preferences.
    Quantities are fixed. A swap is only kept if the basket still meets every guarantee.
    """
    if not preferences or not preferences.strip():
        return lp_basket

    max_swaps = max(1, int(len(lp_basket) * 0.3))
    basket_names = {item["name"] for item in lp_basket}

    # Only protein items are swapped: staples vary too much in calories per pack
    swappable = [item for item in lp_basket if item["lp_category"] in PROTEIN_CATS]

    def replace(basket: list, old: dict, new: dict) -> list:
        swapped = {**new, "quantity": old["quantity"], "lp_category": old["lp_category"]}
        return [swapped if item is old else item for item in basket]

    # Offer only products that could replace at least one same-category item without breaking a guarantee
    alternatives: dict[str, list] = {}
    offered: dict[str, dict] = {}
    for item in _prepare_pool(candidate_pool):
        cat = _get_category(item["name"])
        if item["name"] in basket_names or cat not in PROTEIN_CATS or len(alternatives.get(cat, [])) >= 8:
            continue
        if any(old["lp_category"] == cat and _basket_fits(replace(lp_basket, old, item), weekly_calories,
                                                           weekly_protein, budget, rules)
               for old in swappable):
            alternatives.setdefault(cat, []).append({"name": item["name"], "price": round(item["price"], 2)})
            offered[item["name"]] = item

    if not alternatives:
        print("[AI] No swap would keep the basket within its targets — skipping")
        return lp_basket

    basket_summary = [
        {"name": item["name"], "quantity": item["quantity"], "category": item["lp_category"]}
        for item in swappable
    ]

    messages = [
        SystemMessage(content="You are a food curator. Make small preference-based swaps to a shopping basket. Never change quantities. Output valid JSON only."),
        HumanMessage(content=f"""Current basket (quantities fixed — do not change):
{json.dumps(basket_summary, indent=2)}

User preferences: {preferences.strip()}

Swap up to {max_swaps} items to better match preferences.
Rules:
- Same category only (chicken -> chicken, fish -> fish, etc.)
- Replacement must come from the alternatives list below
- Never change quantities

Available alternatives by category:
{json.dumps(alternatives, indent=2)}

Output JSON: {{"swaps": [{{"from": "exact item name", "to": "exact item name"}}]}}
If no swaps needed: {{"swaps": []}}"""),
    ]

    try:
        result = JsonOutputParser().parse(llm.invoke(messages).content)
        swaps = [
            s for s in result.get("swaps", [])
            if isinstance(s, dict) and isinstance(s.get("from"), str) and isinstance(s.get("to"), str)
        ][:max_swaps]
    except Exception as e:
        print(f"[AI] Curation failed, keeping solver basket: {e}")
        return lp_basket
    print(f"[AI] {len(swaps)} swap(s) proposed: {[(s.get('from'), '->', s.get('to')) for s in swaps]}")

    basket = lp_basket
    for s in swaps:
        old = next((item for item in basket if item["name"] == s.get("from")), None)
        new = offered.get(s.get("to"))
        if old is None or new is None:
            print(f"[AI] Rejected {s.get('from')} → {s.get('to')}: not in basket / not an offered alternative")
            continue
        if _get_category(new["name"]) != old["lp_category"] or new["name"] in {i["name"] for i in basket}:
            print(f"[AI] Rejected {old['name']} → {new['name']}: different category or already in basket")
            continue
        trial = replace(basket, old, new)
        if not _basket_fits(trial, weekly_calories, weekly_protein, budget, rules):
            print(f"[AI] Rejected {old['name']} → {new['name']}: would break calorie/protein/budget targets")
            continue
        basket = trial
        print(f"[AI] Swapped: {old['name']} → {new['name']}")

    return basket


@app.get("/generate-basket")
def generate_basket(
    calories: int = Query(..., description="Target calories per day"),
    protein: int = Query(..., description="Target protein per day (g)"),
    budget: float = Query(..., description="Budget in GBP"),
    preferences: Optional[str] = Query("", description="User dietary preferences"),
) -> Dict[str, Any]:

    weekly_calories = calories * 7
    weekly_protein = protein * 7

    candidate_pool = get_candidate_foods(preferences or "")

    basket, rules = lp_select_basket(candidate_pool, weekly_calories, weekly_protein, budget)
    if basket is None:
        raise HTTPException(
            status_code=422,
            detail=f"Couldn't build a basket with {calories} calories and {protein}g protein a day "
                   f"for £{budget:,.2f} a week. Try a higher budget or different calorie/protein targets.",
        )

    basket = ai_curate_basket(basket, candidate_pool, preferences or "", weekly_calories, weekly_protein, budget, rules)

    # Use the same price and nutrition the solver used, so totals match what was optimised
    for item in basket:
        qty = item["quantity"]
        item["category"] = _LP_TO_FRONTEND.get(item["lp_category"], "staples")
        item["subtotal_price"] = round(item["price"] * qty, 2)
        item["protein_g"] = round(item["proteinTotal"] * qty, 1)
        item["calories"] = round(item["caloriesTotal"] * qty)

    # Recalculate totals
    totals = {
        "total_calories": round(sum(i.get("calories") or 0 for i in basket)),
        "total_protein": round(sum(i.get("protein_g") or 0 for i in basket), 1),
        "total_spend": round(sum(i.get("subtotal_price") or 0 for i in basket), 2),
    }

    cal_diff = totals["total_calories"] - weekly_calories
    prot_diff = totals["total_protein"] - weekly_protein
    spend_left = round(budget - totals["total_spend"], 2)

    print(f"\n{'='*50}")
    print(f"[TARGETS]  Calories: {weekly_calories} kcal | Protein: {weekly_protein}g | Budget: £{budget}")
    print(f"[OUTPUT]   Calories: {totals['total_calories']} kcal | Protein: {totals['total_protein']}g | Spend: £{totals['total_spend']}")
    print(f"[DIFF]     Calories: {'+' if cal_diff >= 0 else ''}{cal_diff} kcal | Protein: {'+' if prot_diff >= 0 else ''}{prot_diff}g | Budget remaining: £{spend_left}")
    print(f"[BASKET]   {len(basket)} items selected")
    for item in basket:
        print(f"  {item.get('quantity', 1)}x {item['name']} [{_food_type(item['name'])}] — £{item.get('subtotal_price', '?')} | {item.get('protein_g', '?')}g protein | {item.get('calories', '?')} cal")
    print(f"{'='*50}\n")

    return {
        "user_targets": {
            "weekly_calories": weekly_calories,
            "weekly_protein": weekly_protein,
            "budget": budget,
        },
        "ai_selection": {
            "basket": basket,
            "totals": totals,
            "rules": rules["label"],
            "comparison": {
                "calories_diff": f"{'+' if cal_diff >= 0 else ''}{cal_diff} kcal",
                "protein_diff": f"{'+' if prot_diff >= 0 else ''}{prot_diff}g",
                "budget_remaining": spend_left,
            },
        },
    }


class SaveEvent(BaseModel):
    ok: bool
    name: str = Field("", max_length=80)
    items: int = Field(0, ge=0, le=500)
    total_spend: float = Field(0, ge=0, le=100000)
    error: str = Field("", max_length=300)


def _one_line(text: str) -> str:
    """Keep client text on a single log line."""
    return re.sub(r"[\r\n\t]+", " ", text).strip()


@app.post("/log/save")
def log_save(event: SaveEvent):
    """The app saves straight to Supabase, so it reports each save attempt here to show up in Railway logs."""
    if event.ok:
        print(f"[SAVE] ok | name: '{_one_line(event.name)}' | {event.items} items | £{event.total_spend:.2f}")
    else:
        print(f"[SAVE] FAILED | name: '{_one_line(event.name)}' | {event.items} items | error: {_one_line(event.error)}")
    return {"logged": True}


@app.get("/")
def root():
    return {"message": "FastAPI backend is running!"}
