"""
🌿 Skincare Advisor — Colombo
Evidence-based ingredient matching · No fake ML · 100% deterministic + explainable
Ingredient authority: JAAD Delphi Consensus 2025 (62 dermatologists, 43 centers)
"""

import streamlit as st
import pandas as pd
import numpy as np
import requests
import time
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="🌿 Skincare Advisor — Colombo",
    layout="wide",
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    [data-testid="stAppViewContainer"] { background: #0b0b14; }
    [data-testid="stSidebar"]          { background: #12121f; border-right: 1px solid #1e1e35; }
    h1, h2, h3, h4, p, label, div, span { color: #e2e8f0 !important; }

    .stButton > button {
        background: linear-gradient(135deg, #7c3aed, #4f46e5);
        color: white !important; border: none; border-radius: 10px;
        padding: 0.65rem 2rem; font-weight: 700; font-size: 1rem;
        width: 100%; margin-top: 1rem; transition: opacity 0.2s;
    }
    .stButton > button:hover { opacity: 0.88; }

    .card {
        background: #12121f; border: 1px solid #1e1e35;
        border-radius: 12px; padding: 1rem 1.2rem; margin-bottom: 0.65rem;
    }
    .card-title { font-size: 0.95rem; font-weight: 700; margin-bottom: 4px; }
    .card-meta  { font-size: 0.78rem; color: #94a3b8 !important; margin-bottom: 4px; }
    .card-why   { font-size: 0.8rem;  color: #c4b5fd !important; }

    /* Evidence tier badges */
    .tier-A { background:#1a2e1a; color:#4ade80; border-radius:5px; padding:1px 8px; font-size:0.72rem; font-weight:600; }
    .tier-B { background:#1e2a1e; color:#86efac; border-radius:5px; padding:1px 8px; font-size:0.72rem; font-weight:600; }
    .tier-C { background:#1c1c14; color:#fde68a; border-radius:5px; padding:1px 8px; font-size:0.72rem; font-weight:600; }
    .tier-D { background:#1c1614; color:#fdba74; border-radius:5px; padding:1px 8px; font-size:0.72rem; font-weight:600; }
    .tier-X { background:#1c1414; color:#f87171; border-radius:5px; padding:1px 8px; font-size:0.72rem; font-weight:600; }

    .score-chip {
        display:inline-block; background:#2e1065; color:#c4b5fd;
        border-radius:20px; padding:2px 10px; font-size:0.78rem; font-weight:700;
    }

    .product-card {
        background: #12121f; border: 1px solid #1e1e35;
        border-radius: 12px; padding: 1rem 1.2rem; margin-bottom: 0.7rem;
    }
    .score-bar-bg { background:#1e1e35; border-radius:6px; height:6px; width:100%; margin-top:6px; }
    .score-bar    { background:linear-gradient(90deg,#7c3aed,#06b6d4); border-radius:6px; height:6px; }

    .warn {
        background:#1c1400; border-left:3px solid #f59e0b;
        border-radius:6px; padding:0.7rem 1rem; font-size:0.85rem; color:#fcd34d !important;
    }
    .info-box {
        background:#0f172a; border-left:3px solid #38bdf8;
        border-radius:6px; padding:0.7rem 1rem; font-size:0.83rem; color:#7dd3fc !important;
        margin-bottom:0.6rem;
    }
    .section-title {
        font-size:1.1rem; font-weight:700; margin:1.2rem 0 0.6rem; color:#e2e8f0 !important;
    }
    .pill {
        display:inline-block; background:#1e1e35; color:#94a3b8;
        border-radius:20px; padding:1px 9px; font-size:0.73rem; margin:2px;
    }
    .pill-green {
        display:inline-block; background:#1a2e1a; color:#4ade80;
        border-radius:20px; padding:1px 9px; font-size:0.73rem; margin:2px;
    }
    .pill-red {
        display:inline-block; background:#2c1111; color:#f87171;
        border-radius:20px; padding:1px 9px; font-size:0.73rem; margin:2px;
    }
    .explain-row {
        font-size:0.8rem; color:#94a3b8 !important; margin-top:3px;
    }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# ════════════════════════════════════════════════════════════════════════════
#  LAYER 1 — INGREDIENT KNOWLEDGE BASE
#  Source: JAAD Delphi Consensus 2025 (Alvarez et al.) + NW Medicine summary
#  Evidence tiers:
#    A  = JAAD 2025 Delphi consensus (level 1b / 2b RCT support)
#    B  = Well-established clinical use, broad dermatologist agreement
#    C  = Moderate evidence, widely used
#    D  = Limited / emerging evidence, some dermatologist support
# ════════════════════════════════════════════════════════════════════════════
# ─────────────────────────────────────────────────────────────────────────────

INGREDIENT_KB = {
    # ── ACNE & OILY ──────────────────────────────────────────────────────────
    "salicylic acid": {
        "label":       "Salicylic Acid",
        "tier":        "A",                    # JAAD 2025 consensus
        "tier_note":   "JAAD 2025 Delphi consensus",
        "concerns":    ["acne", "oily", "large_pores"],
        "skin_types":  ["oily", "combination", "normal"],
        "avoid_types": ["dry"],
        "avoid_flags": [],                     # never avoid for sensitivity alone
        "mechanism":   "Beta-hydroxy acid; keratolytic, comedolytic, anti-inflammatory",
        "caution":     None,
    },
    "benzoyl peroxide": {
        "label":       "Benzoyl Peroxide",
        "tier":        "A",
        "tier_note":   "JAAD 2025 Delphi consensus",
        "concerns":    ["acne", "oily"],
        "skin_types":  ["oily", "combination"],
        "avoid_types": [],
        "avoid_flags": ["sensitive"],
        "mechanism":   "Bactericidal against C. acnes; reduces comedones",
        "caution":     "May bleach fabric; start low (2.5 %)",
    },
    "azelaic acid": {
        "label":       "Azelaic Acid",
        "tier":        "A",
        "tier_note":   "JAAD 2025 Delphi consensus",
        "concerns":    ["acne", "redness", "dark_spots"],
        "skin_types":  ["all"],
        "avoid_types": [],
        "avoid_flags": [],
        "mechanism":   "Anti-bacterial, anti-inflammatory, tyrosinase inhibitor",
        "caution":     "Safe in pregnancy (FDA Cat. B)",
    },
    "glycolic acid": {
        "label":       "Glycolic Acid",
        "tier":        "A",
        "tier_note":   "JAAD 2025 Delphi consensus",
        "concerns":    ["acne", "dark_spots", "anti_aging", "large_pores"],
        "skin_types":  ["normal", "oily", "combination"],
        "avoid_types": [],
        "avoid_flags": ["sensitive"],
        "mechanism":   "Alpha-hydroxy acid; exfoliates, boosts collagen, fades PIH",
        "caution":     "Increases photosensitivity — always use SPF",
    },
    "niacinamide": {
        "label":       "Niacinamide (Vitamin B3)",
        "tier":        "A",
        "tier_note":   "JAAD 2025 Delphi consensus",
        "concerns":    ["acne", "redness", "dark_spots", "oily", "large_pores"],
        "skin_types":  ["all"],
        "avoid_types": [],
        "avoid_flags": [],
        "mechanism":   "Sebum regulation, anti-inflammatory, melanin transfer inhibitor, barrier repair",
        "caution":     None,
    },
    "retinoids": {
        "label":       "Retinoids (Vitamin A derivatives)",
        "tier":        "A",
        "tier_note":   "JAAD 2025 Delphi consensus — top performer",
        "concerns":    ["acne", "anti_aging", "dark_spots", "large_pores", "oily"],
        "skin_types":  ["normal", "oily", "combination"],
        "avoid_types": [],
        "avoid_flags": ["sensitive", "pregnant"],
        "mechanism":   "Retinoic acid receptor agonist; accelerates cell turnover, boosts collagen",
        "caution":     "NOT safe in pregnancy. Start 0.025 %, use at night, apply SPF daily",
    },
    "sulfur": {
        "label":       "Sulfur",
        "tier":        "B",
        "tier_note":   "Established OTC; anti-microbial & sebostatic",
        "concerns":    ["acne", "oily"],
        "skin_types":  ["oily", "combination"],
        "avoid_types": [],
        "avoid_flags": [],
        "mechanism":   "Keratolytic, mild anti-bacterial; reduces excess sebum",
        "caution":     "Distinct odour — often formulated with other actives",
    },
    "tea tree oil": {
        "label":       "Tea Tree Oil",
        "tier":        "C",
        "tier_note":   "Moderate evidence; well-tolerated in trials",
        "concerns":    ["acne", "redness"],
        "skin_types":  ["oily", "combination", "normal"],
        "avoid_types": [],
        "avoid_flags": ["sensitive"],
        "mechanism":   "Terpinen-4-ol disrupts bacterial membranes; anti-inflammatory",
        "caution":     "Use diluted (5 %); patch test if sensitive",
    },
    "lactic acid": {
        "label":       "Lactic Acid",
        "tier":        "B",
        "tier_note":   "Well-established AHA; gentler than glycolic",
        "concerns":    ["acne", "dark_spots", "dry"],
        "skin_types":  ["dry", "normal", "combination"],
        "avoid_types": [],
        "avoid_flags": [],
        "mechanism":   "AHA exfoliant + humectant; gentler than glycolic",
        "caution":     "Increases photosensitivity — use SPF",
    },
    "mandelic acid": {
        "label":       "Mandelic Acid",
        "tier":        "C",
        "tier_note":   "Growing clinical evidence, especially for darker skin tones",
        "concerns":    ["acne", "dark_spots"],
        "skin_types":  ["all"],
        "avoid_types": [],
        "avoid_flags": [],
        "mechanism":   "Larger AHA molecule — slower penetration, lower irritation risk",
        "caution":     None,
    },

    # ── HYDRATION & DRY SKIN ─────────────────────────────────────────────────
    "hyaluronic acid": {
        "label":       "Hyaluronic Acid",
        "tier":        "B",
        "tier_note":   "Broad clinical evidence; dermatologist staple",
        "concerns":    ["dry", "anti_aging"],
        "skin_types":  ["all"],
        "avoid_types": [],
        "avoid_flags": [],
        "mechanism":   "Humectant — binds 1000× its weight in water; plumps skin",
        "caution":     "Apply to damp skin; seal with moisturiser in dry climates",
    },
    "ceramides": {
        "label":       "Ceramides",
        "tier":        "B",
        "tier_note":   "Strong barrier-repair evidence",
        "concerns":    ["dry", "sensitive", "redness"],
        "skin_types":  ["all"],
        "avoid_types": [],
        "avoid_flags": [],
        "mechanism":   "Structural lipids that restore skin-barrier integrity",
        "caution":     None,
    },
    "glycerin": {
        "label":       "Glycerin",
        "tier":        "B",
        "tier_note":   "Gold-standard humectant, decades of safety data",
        "concerns":    ["dry"],
        "skin_types":  ["all"],
        "avoid_types": [],
        "avoid_flags": [],
        "mechanism":   "Humectant; draws water into stratum corneum",
        "caution":     None,
    },
    "squalane": {
        "label":       "Squalane",
        "tier":        "C",
        "tier_note":   "Plant-derived; broad tolerability",
        "concerns":    ["dry", "anti_aging"],
        "skin_types":  ["all"],
        "avoid_types": [],
        "avoid_flags": [],
        "mechanism":   "Non-comedogenic emollient; mimics skin's natural lipids",
        "caution":     None,
    },
    "colloidal oatmeal": {
        "label":       "Colloidal Oatmeal",
        "tier":        "B",
        "tier_note":   "FDA-approved skin protectant; dermatologist favourite for sensitive/dry",
        "concerns":    ["dry", "sensitive", "redness"],
        "skin_types":  ["all"],
        "avoid_types": [],
        "avoid_flags": [],
        "mechanism":   "Humectant, anti-inflammatory (avenanthramides), barrier protectant",
        "caution":     None,
    },

    # ── ANTI-AGING ────────────────────────────────────────────────────────────
    "vitamin c": {
        "label":       "Vitamin C (L-ascorbic acid)",
        "tier":        "A",
        "tier_note":   "JAAD 2025 Delphi consensus",
        "concerns":    ["anti_aging", "dark_spots"],
        "skin_types":  ["all"],
        "avoid_types": [],
        "avoid_flags": [],
        "mechanism":   "Antioxidant; inhibits melanin synthesis; stimulates collagen",
        "caution":     "Unstable in air/light — store in opaque packaging",
    },
    "peptides": {
        "label":       "Peptides",
        "tier":        "C",
        "tier_note":   "Promising but mixed RCT evidence",
        "concerns":    ["anti_aging"],
        "skin_types":  ["all"],
        "avoid_types": [],
        "avoid_flags": [],
        "mechanism":   "Signal peptides stimulate collagen/elastin synthesis",
        "caution":     None,
    },
    "ferulic acid": {
        "label":       "Ferulic Acid",
        "tier":        "C",
        "tier_note":   "Synergistic antioxidant; pairs well with vitamin C",
        "concerns":    ["anti_aging", "dark_spots"],
        "skin_types":  ["all"],
        "avoid_types": [],
        "avoid_flags": [],
        "mechanism":   "Polyphenol antioxidant; stabilises and potentiates Vitamin C/E",
        "caution":     None,
    },

    # ── DARK SPOTS / HYPERPIGMENTATION ────────────────────────────────────────
    "kojic acid": {
        "label":       "Kojic Acid",
        "tier":        "C",
        "tier_note":   "Established tyrosinase inhibitor; moderate evidence",
        "concerns":    ["dark_spots"],
        "skin_types":  ["all"],
        "avoid_types": [],
        "avoid_flags": ["sensitive"],
        "mechanism":   "Chelates copper; inhibits tyrosinase activity",
        "caution":     "May cause contact dermatitis at high concentrations",
    },
    "tranexamic acid": {
        "label":       "Tranexamic Acid",
        "tier":        "C",
        "tier_note":   "Emerging; growing evidence for melasma",
        "concerns":    ["dark_spots"],
        "skin_types":  ["all"],
        "avoid_types": [],
        "avoid_flags": [],
        "mechanism":   "Inhibits plasminogen → keratinocyte–melanocyte interaction",
        "caution":     None,
    },
    "hydroquinone": {
        "label":       "Hydroquinone",
        "tier":        "B",
        "tier_note":   "Gold standard for hyperpigmentation; Rx in some regions",
        "concerns":    ["dark_spots"],
        "skin_types":  ["all"],
        "avoid_types": [],
        "avoid_flags": [],
        "mechanism":   "Tyrosinase inhibitor; reduces melanin synthesis",
        "caution":     "Prescription-strength (4 %+) requires dermatologist supervision; limit cycles",
    },

    # ── SUN PROTECTION ────────────────────────────────────────────────────────
    "zinc oxide": {
        "label":       "Zinc Oxide (Mineral SPF)",
        "tier":        "A",
        "tier_note":   "JAAD 2025 — top performer across multiple concerns",
        "concerns":    ["sun_protection", "redness", "anti_aging"],
        "skin_types":  ["all"],
        "avoid_types": [],
        "avoid_flags": [],
        "mechanism":   "Broad-spectrum UV scatter; also anti-inflammatory",
        "caution":     "White cast possible — look for micronised or tinted formulas",
    },
    "titanium dioxide": {
        "label":       "Titanium Dioxide (Mineral SPF)",
        "tier":        "A",
        "tier_note":   "JAAD 2025 Delphi consensus — mineral sunscreen co-winner",
        "concerns":    ["sun_protection"],
        "skin_types":  ["all"],
        "avoid_types": [],
        "avoid_flags": [],
        "mechanism":   "Inorganic UV filter; reflects and scatters UVA/UVB",
        "caution":     None,
    },

    # ── SPECIAL / SCALP ───────────────────────────────────────────────────────
    "ketoconazole": {
        "label":       "Ketoconazole",
        "tier":        "A",
        "tier_note":   "FDA-approved antifungal for dandruff/seborrhoeic dermatitis",
        "concerns":    ["dandruff"],
        "skin_types":  ["all"],
        "avoid_types": [],
        "avoid_flags": [],
        "mechanism":   "Imidazole antifungal; inhibits Malassezia ergosterol synthesis",
        "caution":     "Rx in some countries; typically 1–2 % shampoo OTC",
    },
    "zinc pyrithione": {
        "label":       "Zinc Pyrithione",
        "tier":        "B",
        "tier_note":   "Classic OTC anti-dandruff active; well-proven",
        "concerns":    ["dandruff"],
        "skin_types":  ["all"],
        "avoid_types": [],
        "avoid_flags": [],
        "mechanism":   "Anti-fungal; disrupts Malassezia membrane function",
        "caution":     None,
    },
    "selenium sulfide": {
        "label":       "Selenium Sulfide",
        "tier":        "B",
        "tier_note":   "Well-established anti-dandruff + seborrhoeic dermatitis",
        "concerns":    ["dandruff"],
        "skin_types":  ["all"],
        "avoid_types": [],
        "avoid_flags": [],
        "mechanism":   "Anti-fungal; cytostatic effect on scalp cells",
        "caution":     "Avoid contact with eyes and broken skin",
    },
}

TIER_META = {
    "A": {"icon": "🟢", "label": "Tier A — JAAD Delphi Consensus 2025",    "badge": "tier-A"},
    "B": {"icon": "🔵", "label": "Tier B — Established Clinical Evidence",  "badge": "tier-B"},
    "C": {"icon": "🟡", "label": "Tier C — Moderate / Growing Evidence",    "badge": "tier-C"},
    "D": {"icon": "🟠", "label": "Tier D — Limited / Emerging Evidence",    "badge": "tier-D"},
}

ALL_INGREDIENTS = list(INGREDIENT_KB.keys())


# ─────────────────────────────────────────────────────────────────────────────
# ════════════════════════════════════════════════════════════════════════════
#  LAYER 2 — USER PROFILE → FEATURE BUILDER
#  Returns a structured, typed profile dict — no ML encoding needed.
#  Each field has human-readable labels for explainability.
# ════════════════════════════════════════════════════════════════════════════
# ─────────────────────────────────────────────────────────────────────────────

def build_profile(
    acne_level: int,   # 0=None, 1=Mild, 2=Moderate, 3=Severe
    age_group: int,    # 1=Teen, 2=Adult
    skin_type: int,    # 1=Normal, 2=Oily, 3=Dry, 4=Combination
    sensitivity: int,  # 0=No, 1=Yes
    acne_location: int,# 1=Face,2=Forehead,3=Chest,4=Shoulders,5=None
    causes: list,      # subset of [1=PCOS,2=Dandruff,3=Stress,4=Period,5=None]
) -> dict:
    skin_labels = {1: "normal", 2: "oily", 3: "dry", 4: "combination"}
    return {
        "acne_level":    acne_level,
        "age_group":     age_group,
        "skin_type":     skin_type,
        "skin_label":    skin_labels[skin_type],
        "sensitive":     sensitivity == 1,
        "acne_location": acne_location,
        "has_pcos":      1 in causes,
        "has_dandruff":  2 in causes,
        "stressed":      3 in causes,
        "hormonal":      4 in causes or 1 in causes,
        "is_teen":       age_group == 1,
        "is_adult":      age_group == 2,
        # Derived active concerns (for scoring)
        "needs_acne":         acne_level > 0,
        "needs_anti_aging":   age_group == 2,
        "needs_hydration":    skin_type == 3,
        "needs_oil_control":  skin_type in [2, 4],
        "needs_sun_protect":  True,             # always — Colombo is tropical
        "needs_dark_spots":   age_group == 2 or 1 in causes,
        "needs_dandruff_rx":  2 in causes,
    }


# ─────────────────────────────────────────────────────────────────────────────
# ════════════════════════════════════════════════════════════════════════════
#  LAYER 3 — INGREDIENT RANKING ENGINE  (deterministic, explainable)
#  Each ingredient gets a score built from named, additive sub-scores.
#  Output: ranked list of (ingredient_key, total_score, reason_list)
# ════════════════════════════════════════════════════════════════════════════
# ─────────────────────────────────────────────────────────────────────────────

# Concern → profile flag mapping
CONCERN_FLAGS = {
    "acne":          "needs_acne",
    "oily":          "needs_oil_control",
    "dry":           "needs_hydration",
    "anti_aging":    "needs_anti_aging",
    "dark_spots":    "needs_dark_spots",
    "sun_protection":"needs_sun_protect",
    "redness":       "sensitive",
    "sensitive":     "sensitive",
    "large_pores":   "needs_oil_control",
    "dandruff":      "needs_dandruff_rx",
    "hormonal_acne": "hormonal",
}

# Tier base scores (evidence weight)
TIER_SCORE = {"A": 3.0, "B": 2.0, "C": 1.0, "D": 0.5}

# How much each concern-match adds
CONCERN_WEIGHT = {
    "acne":          2.0,
    "oily":          1.5,
    "dry":           1.5,
    "anti_aging":    1.5,
    "dark_spots":    1.5,
    "sun_protection":2.5,
    "redness":       1.0,
    "sensitive":     1.0,
    "large_pores":   1.0,
    "dandruff":      2.5,
    "hormonal_acne": 1.5,
}

# Acne severity multipliers
ACNE_MULT = {0: 0.0, 1: 1.0, 2: 1.5, 3: 2.0}


def rank_ingredients(profile: dict) -> list:
    """
    Returns list of dicts sorted by score descending:
      { key, label, tier, score, matched_concerns, reasons, caution, mechanism }
    """
    results = []

    for key, kb in INGREDIENT_KB.items():
        score = 0.0
        matched_concerns = []
        reasons = []

        # ── 1. Evidence tier base ────────────────────────────────────────────
        tier_base = TIER_SCORE[kb["tier"]]
        # Only add tier base if at least one concern will match — checked below

        # ── 2. Skin-type compatibility ───────────────────────────────────────
        skin = profile["skin_label"]
        compatible = (skin in kb["skin_types"]) or ("all" in kb["skin_types"])
        if not compatible:
            continue  # skip entirely — not for this skin type

        # ── 3. Concern matching ──────────────────────────────────────────────
        for concern in kb["concerns"]:
            flag = CONCERN_FLAGS.get(concern)
            if flag and profile.get(flag):
                w = CONCERN_WEIGHT.get(concern, 1.0)
                # Acne-related concerns get severity multiplier
                if concern in ["acne", "large_pores", "oily"] and profile["needs_acne"]:
                    w *= ACNE_MULT[profile["acne_level"]]
                score += w
                matched_concerns.append(concern)

        if score == 0:
            continue  # nothing relevant matched

        # ── 4. Add evidence tier weight ──────────────────────────────────────
        score += tier_base

        # ── 5. Sensitivity penalties ─────────────────────────────────────────
        if profile["sensitive"] and "sensitive" in kb["avoid_flags"]:
            score -= 2.0
            reasons.append("⚠️ May irritate sensitive skin — patch test first")

        # ── 6. Skin-type avoid penalties ─────────────────────────────────────
        if skin in kb["avoid_types"]:
            score -= 2.5
            reasons.append(f"⚠️ Generally not recommended for {skin} skin")

        # ── 7. Sun protection bonus for tropical climate ──────────────────────
        if "sun_protection" in kb["concerns"]:
            score += 1.0  # Colombo UV index typically 10–12

        # ── 8. Build human-readable reason strings ──────────────────────────
        if matched_concerns:
            reason_str = f"Matches your concerns: {', '.join(matched_concerns)}"
            reasons.insert(0, reason_str)
        if kb["mechanism"]:
            reasons.append(f"How it works: {kb['mechanism']}")

        results.append({
            "key":              key,
            "label":            kb["label"],
            "tier":             kb["tier"],
            "tier_note":        kb["tier_note"],
            "score":            round(max(score, 0), 2),
            "matched_concerns": matched_concerns,
            "reasons":          reasons,
            "mechanism":        kb["mechanism"],
            "caution":          kb["caution"],
            "avoid_flags":      kb["avoid_flags"],
        })

    results.sort(key=lambda x: x["score"], reverse=True)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# ════════════════════════════════════════════════════════════════════════════
#  LAYER 4 — PRODUCT INTELLIGENCE ENGINE
#  Fetches cosmetics.lk, extracts ingredient signals, scores products.
# ════════════════════════════════════════════════════════════════════════════
# ─────────────────────────────────────────────────────────────────────────────

SHOP_URL = "https://cosmetics.lk"
HEADERS  = {"User-Agent": "Mozilla/5.0 (compatible; SkincareAdvisor/1.0)"}

FACE_TYPES = [
    "face", "serum", "moisturizer", "cleanser", "toner", "sunscreen",
    "spf", "cream", "lotion", "wash", "essence", "exfoliant", "mask",
    "skin", "treatment", "gel", "mist", "oil",
]

# Keyword → ingredient key: used to bridge product text → INGREDIENT_KB
PRODUCT_KEYWORD_MAP = {
    "niacinamide":      "niacinamide",
    "salicylic":        "salicylic acid",
    "retinol":          "retinoids",
    "retinoid":         "retinoids",
    "tretinoin":        "retinoids",
    "vitamin c":        "vitamin c",
    "ascorbic":         "vitamin c",
    "hyaluronic":       "hyaluronic acid",
    "ceramide":         "ceramides",
    "glycolic":         "glycolic acid",
    "azelaic":          "azelaic acid",
    "lactic acid":      "lactic acid",
    "zinc oxide":       "zinc oxide",
    "titanium dioxide": "titanium dioxide",
    "spf":              "zinc oxide",
    "sunscreen":        "zinc oxide",
    "tea tree":         "tea tree oil",
    "kojic":            "kojic acid",
    "glycerin":         "glycerin",
    "squalane":         "squalane",
    "peptide":          "peptides",
    "ferulic":          "ferulic acid",
    "benzoyl":          "benzoyl peroxide",
    "sulfur":           "sulfur",
    "tranexamic":       "tranexamic acid",
    "mandelic":         "mandelic acid",
    "oatmeal":          "colloidal oatmeal",
    "colloidal oat":    "colloidal oatmeal",
    "ketoconazole":     "ketoconazole",
    "zinc pyrithione":  "zinc pyrithione",
    "selenium":         "selenium sulfide",
    "hydroquinone":     "hydroquinone",
    "vitamin e":        "ferulic acid",   # proxy: often co-formulated antioxidant
}


def fetch_cosmetics_lk(max_pages: int = 6) -> list:
    products = []
    for page in range(1, max_pages + 1):
        try:
            r = requests.get(
                f"{SHOP_URL}/products.json",
                params={"limit": 250, "page": page},
                headers=HEADERS,
                timeout=15,
            )
            if r.status_code != 200:
                break
            batch = r.json().get("products", [])
            if not batch:
                break

            for p in batch:
                title = p.get("title", "").lower()
                tags  = " ".join(p.get("tags", [])).lower()
                ptype = p.get("product_type", "").lower()
                body  = p.get("body_html", "").lower()
                combined = f"{title} {tags} {ptype} {body}"

                if not any(ft in combined for ft in FACE_TYPES):
                    continue

                variants  = p.get("variants", [{}])
                price_raw = variants[0].get("price", "0") if variants else "0"
                try:
                    price_lkr = float(price_raw)
                except ValueError:
                    price_lkr = 0.0

                images = p.get("images", [])
                img    = images[0].get("src", "") if images else ""

                # Pre-extract matched ingredient keys from product text
                detected_ingredients = []
                for kw, ing_key in PRODUCT_KEYWORD_MAP.items():
                    if kw in combined:
                        detected_ingredients.append(ing_key)
                detected_ingredients = list(set(detected_ingredients))

                products.append({
                    "title":                p.get("title", ""),
                    "handle":               p.get("handle", ""),
                    "url":                  f"{SHOP_URL}/products/{p.get('handle', '')}",
                    "price_lkr":            price_lkr,
                    "price_str":            f"LKR {price_lkr:,.0f}" if price_lkr > 0 else "N/A",
                    "image":                img,
                    "body":                 body[:600],
                    "tags":                 tags,
                    "type":                 ptype,
                    "detected_ingredients": detected_ingredients,
                })
            time.sleep(0.25)
        except Exception as e:
            st.warning(f"Page {page} fetch error: {e}")
            break
    return products


def score_product(product: dict, ranked_ingredients: list, profile: dict) -> dict:
    """
    Transparent, additive scoring.
    Returns { total_score, ingredient_score, concern_score, penalty_score,
              matched_ingredient_labels, concern_hits, penalty_hits }
    """
    combined = f"{product['title'].lower()} {product['tags']} {product['body']}"
    detected = set(product["detected_ingredients"])

    # Build a lookup: ingredient_key → score from ranking engine
    ing_score_map = {r["key"]: r["score"] for r in ranked_ingredients}

    ingredient_score = 0.0
    matched_labels = []

    for ing_key in detected:
        if ing_key in ing_score_map:
            kb = INGREDIENT_KB.get(ing_key, {})
            contribution = ing_score_map[ing_key] * TIER_SCORE.get(kb.get("tier", "D"), 0.5) * 0.15
            ingredient_score += contribution
            matched_labels.append(kb.get("label", ing_key))

    # Concern-level text boosts (catch products that list concern keywords)
    concern_score = 0.0
    concern_hits  = []
    concern_kw = {
        "acne/oily":    (profile["needs_acne"] or profile["needs_oil_control"],
                         ["acne","pore","blemish","breakout","sebum","oil control","mattif"]),
        "hydration":    (profile["needs_hydration"],
                         ["hydrat","moistur","dry skin","moisture"]),
        "anti-aging":   (profile["needs_anti_aging"],
                         ["anti-ag","anti ag","wrinkle","firming","collagen","lifting"]),
        "brightening":  (profile["needs_dark_spots"],
                         ["bright","dark spot","pigment","even tone","glow","radianc"]),
        "sensitive":    (profile["sensitive"],
                         ["sensitive","gentle","calming","soothing","fragrance-free","fragrance free"]),
        "sun protect":  (profile["needs_sun_protect"],
                         ["spf","sunscreen","uv","broad spectrum"]),
        "dandruff":     (profile["needs_dandruff_rx"],
                         ["dandruff","scalp","seborrhoe","flak"]),
    }
    for concern_label, (active, keywords) in concern_kw.items():
        if active:
            for kw in keywords:
                if kw in combined:
                    concern_score += 0.3
                    concern_hits.append(concern_label)
                    break  # one hit per concern

    # Penalties
    penalty_score = 0.0
    penalty_hits  = []
    skin = profile["skin_label"]

    if profile["sensitive"]:
        for bad in ["fragrance", "alcohol denat", "essential oil", "parfum"]:
            if bad in combined:
                penalty_score -= 0.5
                penalty_hits.append(f"Contains {bad} (risky for sensitive skin)")

    if skin == "oily" and any(k in combined for k in ["petroleum","vaseline","mineral oil"]):
        penalty_score -= 0.4
        penalty_hits.append("Occlusives not ideal for oily skin")

    if skin == "dry" and any(k in combined for k in ["salicylic","glycolic","benzoyl"]) and not detected:
        # Only penalise if active not in detected (i.e. mentioned in generic context)
        penalty_score -= 0.2
        penalty_hits.append("Strong actives may over-strip dry skin")

    total = round(max(ingredient_score + concern_score + penalty_score, 0), 3)

    return {
        "total_score":              total,
        "ingredient_score":         round(ingredient_score, 3),
        "concern_score":            round(concern_score, 3),
        "penalty_score":            round(penalty_score, 3),
        "matched_ingredient_labels": matched_labels,
        "concern_hits":             list(set(concern_hits)),
        "penalty_hits":             penalty_hits,
    }


def get_top_products(ranked_ingredients: list, profile: dict, top_n: int = 5) -> list:
    all_products = fetch_cosmetics_lk(max_pages=6)
    if not all_products:
        return []
    for p in all_products:
        scoring = score_product(p, ranked_ingredients, profile)
        p.update(scoring)
        p["score"] = scoring["total_score"]  # keep backward-compat alias
    ranked = sorted(all_products, key=lambda x: x["score"], reverse=True)
    ranked = [p for p in ranked if p["score"] > 0]
    return ranked[:top_n]


# ─────────────────────────────────────────────────────────────────────────────
# ════════════════════════════════════════════════════════════════════════════
#  LAYER 5 — VISUALISATION
# ════════════════════════════════════════════════════════════════════════════
# ─────────────────────────────────────────────────────────────────────────────

BG, PANEL, TEXT = "#0b0b14", "#12121f", "#e2e8f0"
PALETTE = ["#7c3aed", "#06b6d4", "#f59e0b", "#10b981", "#f43f5e"]
TIER_COLORS = {"A": "#4ade80", "B": "#60a5fa", "C": "#fde68a", "D": "#fdba74"}


def chart_ingredient_scores(ranked: list, top_n: int = 8):
    """Horizontal bar chart of ingredient scores, colour-coded by tier."""
    top = ranked[:top_n]
    names  = [r["label"] for r in top][::-1]
    scores = [r["score"] for r in top][::-1]
    colors = [TIER_COLORS.get(r["tier"], "#9ca3af") for r in top][::-1]

    fig, ax = plt.subplots(figsize=(9, 4))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)
    bars = ax.barh(names, scores, color=colors, edgecolor=BG, height=0.55)
    for bar, s in zip(bars, scores):
        ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
                f"{s:.1f}", va="center", color=TEXT, fontsize=8.5, fontweight="bold")
    ax.set_xlabel("Ingredient Relevance Score", color=TEXT, fontsize=9)
    ax.set_title("🧴 Ingredient Ranking (evidence × concern match)", color=TEXT,
                 fontsize=11, fontweight="bold", pad=10)
    ax.tick_params(colors=TEXT, labelsize=8)
    for sp in ax.spines.values(): sp.set_edgecolor("#1e1e35")
    # Legend
    patches = [mpatches.Patch(color=c, label=f"Tier {t}") for t, c in TIER_COLORS.items()]
    ax.legend(handles=patches, fontsize=7.5, framealpha=0,
              labelcolor=TEXT, loc="lower right")
    plt.tight_layout()
    return fig


def chart_product_scores(products: list):
    """Stacked bar: ingredient_score + concern_score per product."""
    names   = [p["title"][:32] + "…" if len(p["title"]) > 32 else p["title"] for p in products]
    ing_s   = [p["ingredient_score"] for p in products]
    conc_s  = [p["concern_score"]    for p in products]
    pen_s   = [abs(p["penalty_score"]) for p in products]

    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(9, 4))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)
    ax.bar(x, ing_s,  color="#7c3aed", label="Ingredient match", width=0.5)
    ax.bar(x, conc_s, bottom=ing_s, color="#06b6d4", label="Concern match", width=0.5)
    ax.bar(x, [-p for p in pen_s], color="#f43f5e", label="Penalties", width=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=22, ha="right", color=TEXT, fontsize=7.5)
    ax.set_ylabel("Score components", color=TEXT, fontsize=9)
    ax.set_title("📊 Product Score Breakdown", color=TEXT, fontsize=11, fontweight="bold", pad=10)
    ax.tick_params(colors=TEXT, labelsize=8)
    ax.legend(fontsize=8, framealpha=0, labelcolor=TEXT)
    for sp in ax.spines.values(): sp.set_edgecolor("#1e1e35")
    plt.tight_layout()
    return fig


def chart_heatmap(products: list):
    concern_kw = {
        "Acne":       ["acne", "salicylic", "niacinamide", "blemish", "pore"],
        "Dry/Hydra":  ["hydrat", "moistur", "hyaluronic", "ceramide", "dry"],
        "Oily":       ["oil control", "mattif", "matte", "sebum", "oily"],
        "Anti-Age":   ["anti-ag", "wrinkle", "retinol", "peptide", "collagen"],
        "Sensitive":  ["sensitive", "gentle", "calm", "sooth"],
        "Sun / UV":   ["spf", "sunscreen", "zinc oxide", "uv", "broad spectrum"],
    }
    rows, row_labels = [], []
    for p in products:
        combined = f"{p['title'].lower()} {p['tags']} {p['body']}"
        row = {
            c: round(min(1.0, sum(1 for kw in kws if kw in combined) / len(kws)), 2)
            for c, kws in concern_kw.items()
        }
        rows.append(row)
        row_labels.append(p["title"][:24])

    df = pd.DataFrame(rows, index=row_labels)
    fig, ax = plt.subplots(figsize=(8, 4))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)
    sns.heatmap(df, ax=ax, cmap="RdPu", vmin=0, vmax=1,
                annot=True, fmt=".2f", linewidths=0.5, linecolor=BG,
                annot_kws={"size": 8.5, "color": "white", "weight": "bold"},
                cbar_kws={"shrink": 0.75})
    ax.set_title("🔥 Concern Coverage Heatmap", color=TEXT, fontsize=11, fontweight="bold", pad=10)
    ax.tick_params(colors=TEXT, labelsize=8)
    ax.set_xticklabels(df.columns, color=TEXT, rotation=28, ha="right")
    ax.set_yticklabels(ax.get_yticklabels(), color=TEXT)
    ax.figure.axes[-1].tick_params(colors=TEXT)
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# ════════════════════════════════════════════════════════════════════════════
#  STREAMLIT UI
# ════════════════════════════════════════════════════════════════════════════
# ─────────────────────────────────────────────────────────────────────────────

st.title("🌿 Skincare Recommendation System")
st.caption(
    "Deterministic, evidence-based ingredient matching · "
    "JAAD 2025 Delphi consensus · Live products from cosmetics.lk"
)
st.markdown("---")

# ── Profile form ─────────────────────────────────────────────────────────────
st.markdown('<div class="section-title">👤 Your Skin Profile</div>', unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    acne_level = st.selectbox(
        "📊 Acne level", [0, 1, 2, 3],
        format_func=lambda x: {0:"0 – None", 1:"1 – Mild", 2:"2 – Moderate", 3:"3 – Severe"}[x],
    )
    age_group = st.radio(
        "🎂 Age group", [1, 2],
        format_func=lambda x: "Teen (13–19)" if x == 1 else "Adult (20+)",
        horizontal=True,
    )
    skin_type = st.selectbox(
        "💧 Skin type", [1, 2, 3, 4],
        format_func=lambda x: {1:"Normal", 2:"Oily", 3:"Dry", 4:"Combination"}[x],
    )

with col2:
    sensitivity = st.radio(
        "⚠️ Sensitive skin?", [0, 1],
        format_func=lambda x: "No" if x == 0 else "Yes",
        horizontal=True,
    )
    acne_location = st.selectbox(
        "📍 Acne location", [1, 2, 3, 4, 5],
        format_func=lambda x: {1:"Face", 2:"Forehead", 3:"Chest", 4:"Shoulders", 5:"None"}[x],
    )
    causes_sel = st.multiselect(
        "🔍 Contributing causes",
        [1, 2, 3, 4, 5], default=[5],
        format_func=lambda x: {1:"PCOS/Hormonal", 2:"Dandruff", 3:"Stress", 4:"Period", 5:"None"}[x],
    )
    causes = causes_sel if causes_sel else [5]

run = st.button("🔍 Analyse Skin & Find Products on cosmetics.lk")

# ── Results ───────────────────────────────────────────────────────────────────
if run:
    profile = build_profile(acne_level, age_group, skin_type, sensitivity, acne_location, causes)

    # ── Step 1: Ingredient ranking ────────────────────────────────────────────
    with st.spinner("Ranking ingredients…"):
        ranked = rank_ingredients(profile)

    st.markdown("---")
    st.markdown('<div class="section-title">🧴 Ingredient Recommendations</div>', unsafe_allow_html=True)

    st.markdown(
        '<div class="info-box">Ranked by: evidence tier (JAAD 2025 Delphi) × '
        'concern-match weight × skin-type compatibility. '
        'Every score component is shown below each ingredient.</div>',
        unsafe_allow_html=True,
    )

    top_ing = ranked[:9]
    ing_cols = st.columns(3)

    for idx, r in enumerate(top_ing):
        kb = INGREDIENT_KB[r["key"]]
        tier_info = TIER_META[r["tier"]]
        badge_cls = tier_info["badge"]
        badge_lbl = f"{tier_info['icon']} {r['tier']} — {r['tier_note']}"

        concern_pills = "".join(
            f'<span class="pill-green">{c}</span>'
            for c in r["matched_concerns"]
        )
        avoid_pills = "".join(
            f'<span class="pill-red">avoid: {a}</span>'
            for a in r["avoid_flags"] if profile.get(a) or profile.get("sensitive")
        )
        caution_html = (
            f'<div class="warn" style="margin-top:6px;">⚠️ {kb["caution"]}</div>'
            if kb["caution"] else ""
        )

        with ing_cols[idx % 3]:
            st.markdown(
                f'<div class="card">'
                f'  <div class="card-title">{r["label"]}</div>'
                f'  <span class="{badge_cls}">{r["tier"]}</span> '
                f'  <span class="score-chip">Score {r["score"]}</span><br>'
                f'  <div style="margin-top:5px;">{concern_pills}{avoid_pills}</div>'
                f'  <div class="card-meta" style="margin-top:5px;">{kb["mechanism"]}</div>'
                f'  <div class="explain-row" style="color:#6b7280!important;">{r["tier_note"]}</div>'
                f'{caution_html}'
                f'</div>',
                unsafe_allow_html=True,
            )

    # Score chart
    with st.expander("📊 View full ingredient score chart"):
        fig_ing = chart_ingredient_scores(ranked, top_n=10)
        st.pyplot(fig_ing, use_container_width=True)
        plt.close(fig_ing)

    # ── Step 2: Products ──────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown('<div class="section-title">🛒 Top Products from cosmetics.lk</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="info-box">Products scored by: detected ingredient match × evidence tier weight '
        '(ingredient sub-score) + concern keyword coverage (concern sub-score) − penalty factors. '
        'All three components are shown per product.</div>',
        unsafe_allow_html=True,
    )

    with st.spinner("Scanning cosmetics.lk — please wait (~15 sec)…"):
        top_products = get_top_products(ranked, profile, top_n=5)

    if not top_products:
        st.error(
            "⚠️ Could not fetch products from cosmetics.lk. "
            "The site may be temporarily unavailable. Please try again shortly."
        )
    else:
        rank_colors = ["#7c3aed", "#06b6d4", "#f59e0b", "#10b981", "#f43f5e"]
        max_score   = max(p["score"] for p in top_products) or 1

        for i, p in enumerate(top_products):
            pct   = int((p["score"] / max_score) * 100)
            color = rank_colors[i % len(rank_colors)]

            img_html = (
                f'<img src="{p["image"]}" style="width:76px;height:76px;'
                f'object-fit:cover;border-radius:8px;border:1px solid #1e1e35;" />'
                if p["image"] else
                '<div style="width:76px;height:76px;background:#1e1e35;border-radius:8px;'
                'display:flex;align-items:center;justify-content:center;font-size:1.6rem;">🧴</div>'
            )

            # Detected ingredient pills
            det_pills = "".join(
                f'<span class="pill">{lbl}</span>'
                for lbl in p["matched_ingredient_labels"]
            ) or '<span class="pill" style="color:#6b7280!important;">no direct ingredient match</span>'

            # Concern hits
            concern_hits_html = "".join(
                f'<span class="pill-green">{c}</span>'
                for c in p["concern_hits"]
            )

            # Penalty hits
            penalty_html = "".join(
                f'<span class="pill-red">{ph}</span>'
                for ph in p["penalty_hits"]
            )

            score_breakdown = (
                f'🧪 Ing: <b>{p["ingredient_score"]:.2f}</b> &nbsp;'
                f'🎯 Concern: <b>{p["concern_score"]:.2f}</b> &nbsp;'
                f'⚠️ Penalty: <b>{p["penalty_score"]:.2f}</b>'
            )

            st.markdown(
                f'<div class="product-card">'
                f'<div style="display:flex;gap:1rem;align-items:flex-start;">'
                f'  {img_html}'
                f'  <div style="flex:1;">'
                f'    <b style="font-size:0.97rem;">#{i+1} {p["title"]}</b><br>'
                f'    <span style="color:#94a3b8;font-size:0.8rem;">'
                f'      {p["price_str"]} &nbsp;|&nbsp; '
                f'      Total match: <b style="color:{color};">{p["score"]:.3f}</b>'
                f'    </span>'
                f'    <div class="score-bar-bg">'
                f'      <div class="score-bar" style="width:{pct}%;background:linear-gradient(90deg,{color},#06b6d4);"></div>'
                f'    </div>'
                f'    <div style="margin-top:6px;font-size:0.78rem;color:#94a3b8!important;">'
                f'      {score_breakdown}</div>'
                f'    <div style="margin-top:5px;">'
                f'      <span style="font-size:0.75rem;color:#6b7280!important;">Ingredients detected: </span>'
                f'      {det_pills}</div>'
                f'    <div style="margin-top:3px;">'
                f'      <span style="font-size:0.75rem;color:#6b7280!important;">Concern signals: </span>'
                f'      {concern_hits_html if concern_hits_html else "<span class=\'pill\' style=\'color:#6b7280!important;\'>none</span>"}</div>'
                f'    {"<div style=\'margin-top:3px;\'>" + penalty_html + "</div>" if penalty_html else ""}'
                f'    <a href="{p["url"]}" target="_blank" style="color:#7c3aed;font-size:0.8rem;'
                f'    text-decoration:none;margin-top:5px;display:inline-block;">🔗 View on cosmetics.lk →</a>'
                f'  </div>'
                f'</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

        # ── Charts ────────────────────────────────────────────────────────────
        st.markdown("---")
        st.markdown('<div class="section-title">📊 Analysis Charts</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            fig_prod = chart_product_scores(top_products)
            st.pyplot(fig_prod, use_container_width=True)
            plt.close(fig_prod)
        with c2:
            fig_heat = chart_heatmap(top_products)
            st.pyplot(fig_heat, use_container_width=True)
            plt.close(fig_heat)


    # ───────────────── FOOTER ─────────────────
    st.markdown("---")

    st.markdown("## ️ Data Source Notice")

    st.markdown(
        '<div class="warn" style="margin-top:1.2rem;">'
        """             
            Product information is retrieved from publicly accessible endpoints of the cosmetics.lk website.  
            This application is developed for educational and demonstration purposes only and is not affiliated with, endorsed by, or associated with cosmetics.lk.
        """
        '</div>',
        unsafe_allow_html=True,
    )

    # Prescription warning
    st.markdown(
        '<div class="warn" style="margin-top:1.2rem;">'
        '⚠️ <b>Prescription-only ingredients</b> (Retinoids at Rx strength, Spironolactone, '
        'Hydroquinone 4%+) require a dermatologist\'s prescription. '
        'Always consult a board-certified dermatologist for severe or persistent conditions. '
        '<b>This tool is informational only.</b>'
        '</div>',
        unsafe_allow_html=True,
    )

    # Research credibility
    st.markdown(
        '<div class="info-box" style="margin-top:0.8rem;">'
        '📖 <b>Ingredient authority:</b> Alvarez GV et al. "Skincare ingredients recommended by '
        'cosmetic dermatologists: A Delphi consensus study." '
        '<i>J Am Acad Dermatol.</i> 2025;93:1509–1525. '
        '62 dermatologists · 43 centers · 23 consensus ingredients.'
        '</div>',
        unsafe_allow_html=True,
    )