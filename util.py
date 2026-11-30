"""
Tanglish NLP Utilities: Normalization, Negation-Aware Feature Engineering,
Context Detection, and Conveyed Intent Analysis for Tamil-English code-mixed text.
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

# Canonical spelling variants common in Tanglish transliteration
TANGLISH_VARIANTS: Dict[str, str] = {
    "sema": "semma",
    "semmaa": "semma",
    "semmaiya": "semma",
    "semaa": "semma",
    "nala": "nalla",
    "nallaa": "nalla",
    "nallave": "nalla",
    "iruku": "irukku",
    "irukuthu": "irukku",
    "irukkuthu": "irukku",
    "irukke": "irukku",
    "irundhuchi": "irundhuchu",
    "irundhichi": "irundhuchu",
    "irunchu": "irundhuchu",
    "irunthuchu": "irundhuchu",
    "pidichirukku": "pidichiruku",
    "pudichiruku": "pidichiruku",
    "pudichirukku": "pidichiruku",
    "pidichiduchu": "pidichiruku",
    "ille": "illa",
    "illai": "illa",
    "illala": "illa",
    "illey": "illa",
    "mokkai": "mokka",
    "mokkaiya": "mokka",
    "mokkaya": "mokka",
    "kuppai": "kuppa",
    "kuppa": "kuppa",
    "kevalam": "kevalamana",
    "kevalama": "kevalamana",
    "mosama": "mosam",
    "mosamaa": "mosam",
    "adikkuthu": "adikuthu",
    "adikidhu": "adikuthu",
    "sothappal": "sothappal",
    "sothappitanga": "sothappal",
    "sothappuchu": "sothappal",
    "sothappita": "sothappal",
    "vendam": "vendaam",
    "venam": "vendaam",
    "kedaikala": "kedaikala",
    "kidaikala": "kedaikala",
    "puriyala": "puriyala",
    "puriyuthu": "puriyuthu",
    "aaguthu": "aaguthu",
    "aachu": "aachu",
    "aayiruchu": "aayiruchu",
    "aaiduchu": "aaiduchu",
    "thalaiva": "thalaivar",
    "thalaivare": "thalaivar",
    "machan": "machi",
    "machaa": "machi",
    "nanba": "nanba",
    "nanbaa": "nanba",
    "bror": "bro",
    "bhro": "bro",
    "verithanam": "verithanam",
    "verithanama": "verithanam",
    "tharamaana": "tharam",
    "tharama": "tharam",
    "kalakkal": "kalakkal",
    "kalakitinga": "kalakkal",
    "kalakita": "kalakkal",
    "kalakitta": "kalakkal",
    "kashtama": "kashtam",
    "kashdam": "kashtam",
    "erichal": "erichal",
    "erichala": "erichal",
    "veruppu": "veruppu",
    "veruppa": "veruppu",
    "tholla": "tholla",
    "thollaiya": "tholla",
    "santhosham": "santhosham",
    "santhoshama": "santhosham",
    "paisa": "paisa",
    "kaasu": "paisa",
    "bayangarama": "bayangaram",
    "bayangaram": "bayangaram",
    "sudaa": "suda",
    "sudaa": "suda",
    "panna": "panna",
    "pannanga": "pannanga",
    "pannathinga": "pannathinga",
    "pidikala": "pidikala",
    "pudikala": "pidikala",
}

POSITIVE_LEXICON = {
    "mass", "semma", "super", "vera", "level", "nalla", "pidichiruku",
    "hit", "goosebumps", "fun", "rocks", "rock", "marana", "vasool",
    "vibes", "vibe", "entertainment", "fire", "tharam", "neat", "banger",
    "kalakkal", "adipoli", "unexpected", "touch", "touching", "tight",
    "sirippu", "top", "class", "maari", "worth", "good", "feel", "mind",
    "blowing", "verithanam", "fast", "polite", "clean", "fresh", "suda",
    "safe", "clarity", "bright", "solid", "best", "smooth", "easy",
    "useful", "puriyuthu", "helpful", "interesting", "enjoy", "pleasant",
    "azhaga", "azhagu", "chill", "jolly", "thriller", "santhosham",
    "niraiva", "lucky", "correct", "creative", "congrats", "talent",
    "sweet", "crisp", "crystal", "clear", "punchy", "comfort", "comfortable",
    "exact", "classy", "deal", "value", "happy", "convenient", "rocket",
    "engaging", "treat", "bayangaram", "satisfactory", "satisfying",
    "satisfied", "must", "perfect", "genuine", "sharp", "whistle", "jackpot",
    "proud", "thanks", "effective", "boost", "awesome", "amazing", "love",
    "loved", "nice", "great", "fantastic", "brilliant", "excellent", "lit",
    "favourite", "favorite", "superb", "cool", "win", "winner",
}

NEGATIVE_LEXICON = {
    "waste", "mokka", "bore", "boring", "worst", "kevalamana", "sothappal",
    "irritating", "flop", "utter", "lag", "overacting", "thaangala", "cringe",
    "headache", "kuppa", "sleeping", "torture", "weak", "mosam", "confuse",
    "confusing", "over", "hype", "yemathitanga", "yemanthuten", "skip",
    "vendam", "salty", "cold", "kammi", "slow", "dirty", "upset", "late",
    "damaged", "wrong", "duplicate", "broken", "blur", "drain", "heat",
    "hang", "kaduppu", "crash", "bug", "bugs", "problem", "ads", "tholla",
    "veruppu", "incomplete", "traffic", "hot", "hard", "disappointment",
    "kashtam", "cheating", "fake", "zero", "fade", "mismatch", "pirinju",
    "loose", "dabba", "erichal", "artificial", "scam", "disaster", "dull",
    "spoiled", "spoil", "pochu", "kadi", "sagikala", "bad", "smell", "noise",
    "pathetic", "terrible", "horrible", "awful", "annoying", "trash", "rubbish",
    "useless", "hate", "hated", "poor", "sucks", "disappointing", "pain",
}

INTENSIFIERS = {
    "romba", "semma", "vera", "level", "full", "marana", "bayangaram",
    "athigam", "suthama", "mothama", "too", "very", "ultra", "super",
    "konjam", "kooda", "ever", "total", "utter", "sariyana", "extreme",
}

POST_NEGATORS = {"illa", "kidayathu", "vendaam"}
PRE_NEGATORS = {"not", "no", "never", "dont", "don't", "didnt", "didn't", "cant", "can't", "without", "zero"}
ALL_NEGATORS = POST_NEGATORS | PRE_NEGATORS

# Tamil/Tanglish negative verbal suffixes (e.g. adikala = didn't bore, pidikala = didn't like)
TAMIL_NEG_SUFFIX_WORDS = {
    "adikala", "pidikala", "puriyala", "aagala", "varala", "kedaikala",
    "mudiyala", "thoongala", "theriyala", "kekala", "set", "pannala",
}

DISCOURSE_PARTICLES = {
    "da", "di", "bro", "machi", "nanba", "thala", "thalaivar", "ah", "eh",
    "uh", "la", "nu", "na", "ku", "oda", "oru", "ithu", "intha", "apram",
    "ellam", "ellame", "maari", "enna", "ipdi", "inga", "unga", "enaku",
}

CONTRAST_MARKERS = {"but", "aana", "ana", "irundhalum", "however", "though", "aanalum"}

CONTEXT_KEYWORDS: Dict[str, Tuple[str, set]] = {
    "Movie & Entertainment": (
        "🎬",
        {
            "padam", "movie", "cinema", "bgm", "climax", "interval", "hero",
            "heroine", "villian", "villain", "director", "direction", "theatre",
            "theater", "trailer", "song", "songs", "screenplay", "acting",
            "actor", "actors", "story", "storyline", "editing", "stunt",
            "flashback", "cinematography", "visuals", "dialogue", "dialogues",
            "ticket", "comedy", "scene", "scenes", "first", "second", "half",
            "flop", "blockbuster", "whistle", "goosebumps", "thalaivar",
        },
    ),
    "Food & Dining": (
        "🍽️",
        {
            "biryani", "hotel", "restaurant", "food", "taste", "parotta", "salna",
            "coffee", "tea", "salty", "spicy", "sweet", "serve", "waiter",
            "saptu", "sapadu", "stomach", "suda", "aroma", "ingredients",
            "quantity", "thanni", "fresh", "cold", "bill",
        },
    ),
    "Product & Shopping": (
        "🛍️",
        {
            "product", "quality", "price", "packing", "delivery", "order",
            "item", "duplicate", "broken", "buy", "seller", "refund", "discount",
            "deal", "value", "money", "paisa", "headset", "mic", "shoe", "shirt",
            "fitting", "colour", "color", "wash", "size", "stitching", "cable",
            "gift", "genuine", "seal", "damaged", "wrong", "worth",
        },
    ),
    "Tech, Gadgets & Apps": (
        "📱",
        {
            "app", "phone", "mobile", "camera", "battery", "backup", "display",
            "build", "speed", "ui", "interface", "update", "network", "signal",
            "software", "crash", "charging", "game", "graphics", "bug", "bugs",
            "login", "ads", "loading", "hang", "heat", "audio", "sound", "bass",
            "lag", "features", "server",
        },
    ),
    "Service & Hospitality": (
        "🤝",
        {
            "service", "staff", "support", "customer", "care", "response",
            "polite", "room", "bed", "hotel", "stay", "handle", "manager",
            "delivery", "boy", "waiter",
        },
    ),
    "Learning & Sessions": (
        "📚",
        {
            "course", "class", "explanation", "notes", "session", "webinar",
            "teaching", "concept", "kaththukalam", "study", "exam", "sir",
            "mam", "tutorial", "lecture",
        },
    ),
    "Travel, Match & Lifestyle": (
        "✨",
        {
            "trip", "weather", "place", "vibe", "vibes", "friends", "match",
            "team", "captain", "bowling", "batting", "umpire", "traffic",
            "sunset", "view", "night", "day", "naal", "mood", "manasu", "work",
            "idea", "plan", "congrats", "talent", "dance", "voice",
        },
    ),
}


def normalize_tanglish_text(text: str) -> str:
    """Clean and phonetically normalize Tanglish text while preserving meaningful cues."""
    if not isinstance(text, str):
        return ""
    cleaned = text.lower().strip()
    cleaned = re.sub(r"https?://\S+|www\.\S+", " ", cleaned)
    cleaned = re.sub(r"[@#]\w+", " ", cleaned)
    # Keep letters, digits, apostrophes, and basic whitespace
    cleaned = re.sub(r"[^a-z0-9'\s]", " ", cleaned)
    # Collapse 3+ repeated characters (e.g. semmaaaa -> semmaa, masss -> mass)
    cleaned = re.sub(r"(.)\1{2,}", r"\1\1", cleaned)
    tokens = cleaned.split()
    normalized_tokens: List[str] = []
    for tok in tokens:
        # Collapse double trailing characters if canonical variant exists
        mapped = TANGLISH_VARIANTS.get(tok)
        if mapped is None and len(tok) > 3 and tok.endswith(("aa", "ee", "oo", "uu")):
            trimmed = tok[:-1]
            mapped = TANGLISH_VARIANTS.get(trimmed, tok)
        normalized_tokens.append(mapped if mapped is not None else tok)
    return " ".join(normalized_tokens)


def apply_tanglish_negation(text: str) -> str:
    """
    Create a negation-tagged token string handling both:
    - Post-positional Tamil/Tanglish negation ('nalla illa', 'story illa')
    - Pre-positional English negation ('not good', 'no story')
    """
    norm = normalize_tanglish_text(text)
    tokens = norm.split()
    if not tokens:
        return ""

    tagged = list(tokens)
    n = len(tokens)
    for idx, tok in enumerate(tokens):
        if tok in POST_NEGATORS:
            # Tag up to 2 previous non-particle tokens
            flipped = 0
            j = idx - 1
            while j >= 0 and flipped < 2:
                prev_tok = tokens[j]
                if prev_tok in CONTRAST_MARKERS:
                    break
                if prev_tok not in DISCOURSE_PARTICLES and prev_tok not in ALL_NEGATORS:
                    if not tagged[j].startswith("NEG_"):
                        tagged[j] = f"NEG_{prev_tok}"
                    flipped += 1
                j -= 1
        elif tok in PRE_NEGATORS:
            # Tag up to 2 following non-particle tokens
            flipped = 0
            j = idx + 1
            while j < n and flipped < 2:
                next_tok = tokens[j]
                if next_tok in CONTRAST_MARKERS:
                    break
                if next_tok not in DISCOURSE_PARTICLES and next_tok not in ALL_NEGATORS:
                    if not tagged[j].startswith("NEG_"):
                        tagged[j] = f"NEG_{next_tok}"
                    flipped += 1
                j += 1

    return " ".join(tagged)


class TanglishLexiconTransformer(BaseEstimator, TransformerMixin):
    """
    Extracts engineered Tanglish linguistic & polarity features:
    negation-aware positive/negative counts, intensifiers, Tamil negative suffixes,
    contrastive markers, and punctuation emphasis.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        for raw_text in X:
            raw_str = str(raw_text) if raw_text is not None else ""
            exclamations = raw_str.count("!")
            questions = raw_str.count("?")
            neg_tagged = apply_tanglish_negation(raw_str).split()
            norm_tokens = normalize_tanglish_text(raw_str).split()

            pos_count = 0
            neg_count = 0
            negated_pos = 0
            negated_neg = 0
            intensifier_count = 0
            negator_count = 0
            contrast_count = 0
            tamil_neg_suffix = 0

            for tok in neg_tagged:
                if tok.startswith("NEG_"):
                    base = tok[4:]
                    if base in POSITIVE_LEXICON:
                        negated_pos += 1
                    elif base in NEGATIVE_LEXICON:
                        negated_neg += 1
                else:
                    if tok in POSITIVE_LEXICON:
                        pos_count += 1
                    if tok in NEGATIVE_LEXICON:
                        neg_count += 1

            for tok in norm_tokens:
                if tok in INTENSIFIERS:
                    intensifier_count += 1
                if tok in ALL_NEGATORS:
                    negator_count += 1
                if tok in CONTRAST_MARKERS:
                    contrast_count += 1
                if tok in {"adikala", "pidikala", "puriyala", "aagala", "varala", "kedaikala", "mudiyala", "pannala"}:
                    tamil_neg_suffix += 1

            # Special Tanglish phrase: "bore adikala" -> positive!
            norm_joined = " ".join(norm_tokens)
            bore_negated_bonus = 1 if ("bore eh adikala" in norm_joined or "bore adikala" in norm_joined or "lag illama" in norm_joined or "kurai solla onnum illa" in norm_joined) else 0

            polarity_balance = (pos_count + negated_neg + bore_negated_bonus) - (neg_count + negated_pos)
            rows.append([
                float(pos_count),
                float(neg_count),
                float(negated_pos),
                float(negated_neg),
                float(intensifier_count),
                float(negator_count),
                float(contrast_count),
                float(tamil_neg_suffix),
                float(bore_negated_bonus),
                float(polarity_balance),
                float(len(norm_tokens)),
                float(min(exclamations, 5)),
                float(min(questions, 5)),
            ])
        return np.array(rows, dtype=np.float64)


def detect_context_domain(tokens: List[str]) -> Tuple[str, str, List[str]]:
    """Identify the likely context/domain of the Tanglish sentence."""
    best_domain = "General / Casual Expression"
    best_icon = "💬"
    best_hits: List[str] = []

    token_set = set(tokens)
    for domain, (icon, keywords) in CONTEXT_KEYWORDS.items():
        hits = [t for t in tokens if t in keywords]
        # Preserve order without duplicates
        unique_hits = list(dict.fromkeys(hits))
        if len(unique_hits) > len(best_hits):
            best_domain = domain
            best_icon = icon
            best_hits = unique_hits

    # Disambiguate if both hotel/food and service match
    if best_domain == "General / Casual Expression" and token_set:
        pass
    return best_domain, best_icon, best_hits


def inspect_tokens(raw_text: str) -> List[Dict[str, str]]:
    """Break down each word into its linguistic role for interactive UI explanation."""
    norm_tokens = normalize_tanglish_text(raw_text).split()
    neg_tokens = apply_tanglish_negation(raw_text).split()
    _, _, context_hits = detect_context_domain(norm_tokens)
    context_set = set(context_hits)

    breakdown: List[Dict[str, str]] = []
    for raw_tok, neg_tok in zip(norm_tokens, neg_tokens):
        is_negated = neg_tok.startswith("NEG_")
        base = neg_tok[4:] if is_negated else raw_tok

        if raw_tok in ALL_NEGATORS:
            role = "negation"
            note = "Negation marker (flips nearby sentiment)"
        elif is_negated and base in POSITIVE_LEXICON:
            role = "negated_positive"
            note = f"Negated positive cue ('{base}' flipped to negative)"
        elif is_negated and base in NEGATIVE_LEXICON:
            role = "negated_negative"
            note = f"Negated negative cue ('{base}' neutralized/flipped)"
        elif raw_tok in POSITIVE_LEXICON:
            role = "positive"
            note = "Positive Tanglish/English cue"
        elif raw_tok in NEGATIVE_LEXICON:
            role = "negative"
            note = "Negative Tanglish/English cue"
        elif raw_tok in INTENSIFIERS:
            role = "intensifier"
            note = "Intensity booster / emphasis"
        elif raw_tok in CONTRAST_MARKERS:
            role = "contrast"
            note = "Contrastive marker (shifts tone)"
        elif raw_tok in DISCOURSE_PARTICLES:
            role = "particle"
            note = "Tamil/Tanglish social particle or filler"
        elif raw_tok in context_set:
            role = "context"
            note = "Topic / context keyword"
        else:
            role = "neutral"
            note = "Neutral / supporting word"

        breakdown.append({
            "token": raw_tok,
            "tagged": neg_tok,
            "role": role,
            "note": note,
        })
    return breakdown


def infer_user_intent(
    label: str,
    confidence: float,
    tokens: List[str],
    token_analysis: List[Dict[str, str]],
    context_domain: str,
) -> Tuple[str, str, str]:
    """
    Determine sentiment strength, user intent, and a natural-language explanation
    of what the user is trying to convey.
    """
    roles = [item["role"] for item in token_analysis]
    pos_cues = [item["token"] for item in token_analysis if item["role"] == "positive"]
    neg_cues = [item["token"] for item in token_analysis if item["role"] == "negative"]
    neg_pos_cues = [item["token"] for item in token_analysis if item["role"] == "negated_positive"]
    neg_neg_cues = [item["token"] for item in token_analysis if item["role"] == "negated_negative"]
    intensifiers = [item["token"] for item in token_analysis if item["role"] == "intensifier"]
    has_contrast = "contrast" in roles
    token_set = set(tokens)

    # Sentiment strength label
    if confidence >= 80:
        strength = f"Strong {label.capitalize()}"
    elif confidence >= 62:
        strength = f"Moderate {label.capitalize()}"
    else:
        strength = f"Mild / Borderline {label.capitalize()}"

    # Detect nuanced intent & conveyed meaning
    if has_contrast and (pos_cues or neg_cues):
        intent = "Mixed / Contrastive Feedback"
        if label == "positive":
            summary = (
                f"The speaker acknowledges a drawback or prior doubt, yet ultimately leans positive "
                f"about {context_domain.lower()}."
            )
        else:
            summary = (
                f"The speaker starts with some expectation or partial praise, but the contrastive shift "
                f"highlights disappointment in {context_domain.lower()}."
            )
        return strength, intent, summary

    if label == "positive":
        if neg_neg_cues or "adikala" in token_set or "illama" in token_set:
            intent = "Reassuring Praise (Negated Flaw)"
            summary = (
                f"Even though negative words appear ({', '.join(neg_neg_cues) or 'bore/lag'}), "
                f"the Tamil negation reverses them—conveying that the {context_domain.lower()} experience "
                f"avoided common flaws and turned out genuinely good."
            )
        elif token_set & {"mass", "marana", "goosebumps", "fire", "verithanam", "rocks", "thalaivar", "whistle", "banger"}:
            intent = "High Hype & Fan Excitement"
            summary = (
                f"The user is expressing peak excitement and adrenaline—using strong Tanglish hype slang "
                f"({', '.join(pos_cues[:4]) or 'mass/super'}) to celebrate and endorse this {context_domain.lower()} experience."
            )
        elif token_set & {"worth", "vasool", "jackpot", "deal", "value", "budget"}:
            intent = "Value-for-Money Endorsement"
            summary = (
                f"The user is conveying strong satisfaction with what they got for the price/time spent—"
                f"signaling it is worth recommending."
            )
        elif intensifiers:
            intent = "Strong Praise & Recommendation"
            summary = (
                f"Amplified by intensifiers ({', '.join(dict.fromkeys(intensifiers))}), the user is warmly "
                f"praising the quality and recommending this {context_domain.lower()} experience."
            )
        else:
            intent = "Positive Satisfaction & Approval"
            summary = (
                f"The user is sharing a pleasant, approving impression—conveying genuine satisfaction "
                f"with {context_domain.lower()}."
            )
    else:
        if neg_pos_cues:
            intent = "Unmet Expectation / Missing Quality"
            summary = (
                f"Although positive words appear ({', '.join(neg_pos_cues)}), Tamil/English negation flips "
                f"the meaning—the user is conveying that expected quality or key elements were missing."
            )
        elif token_set & {"paisa", "worth", "scam", "cheating", "fake", "duplicate", "refund", "over", "hype"}:
            intent = "Value-for-Money Warning / Regret"
            summary = (
                f"The user feels their money or trust was wasted and is warning others against "
                f"falling for hype or poor quality."
            )
        elif token_set & {"bore", "lag", "slow", "sleeping", "thoongiten", "dull", "length"}:
            intent = "Boredom & Disengagement"
            summary = (
                f"The user felt unengaged and bored—conveying that pacing or energy failed to hold their attention."
            )
        elif token_set & {"irritating", "kaduppu", "erichal", "veruppu", "tholla", "torture", "headache", "cringe", "hang", "crash", "bug"}:
            intent = "Frustration & Annoyance"
            summary = (
                f"The user is visibly frustrated or annoyed—expressing discomfort and dissatisfaction "
                f"with the {context_domain.lower()} experience."
            )
        else:
            intent = "Criticism & Disapproval"
            summary = (
                f"The user is expressing clear disapproval and disappointment—conveying that this "
                f"{context_domain.lower()} experience fell well below expectations."
            )

    return strength, intent, summary


def load_model_bundle(model_path: str = "models/tanglish_model.joblib") -> Dict[str, Any]:
    """Load the trained model artifact bundle from disk."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Trained model not found at '{model_path}'. Run 'python train.py' first."
        )
    return joblib.load(model_path)


def analyze_tanglish(text: str, model_bundle: Dict[str, Any]) -> Dict[str, Any]:
    """
    Predict Tanglish sentiment and explain context, intent, and token-level cues.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        raise ValueError("Input text cannot be empty.")

    pipeline = model_bundle["pipeline"]
    classes = list(pipeline.classes_)
    probs = pipeline.predict_proba([cleaned])[0]
    prob_map = {cls: float(p) for cls, p in zip(classes, probs)}

    prob_pos = prob_map.get("positive", 0.0)
    prob_neg = prob_map.get("negative", 0.0)
    label = "positive" if prob_pos >= prob_neg else "negative"
    confidence = max(prob_pos, prob_neg) * 100.0

    norm_text = normalize_tanglish_text(cleaned)
    norm_tokens = norm_text.split()
    context_domain, context_icon, context_hits = detect_context_domain(norm_tokens)
    token_analysis = inspect_tokens(cleaned)
    strength, intent, summary = infer_user_intent(
        label=label,
        confidence=confidence,
        tokens=norm_tokens,
        token_analysis=token_analysis,
        context_domain=context_domain,
    )

    return {
        "text": cleaned,
        "normalized_text": norm_text,
        "negation_tagged_text": apply_tanglish_negation(cleaned),
        "label": label,
        "confidence": round(confidence, 2),
        "prob_positive": round(prob_pos * 100.0, 2),
        "prob_negative": round(prob_neg * 100.0, 2),
        "sentiment_strength": strength,
        "context_domain": context_domain,
        "context_icon": context_icon,
        "context_keywords": context_hits,
        "user_intent": intent,
        "conveyed_summary": summary,
        "token_analysis": token_analysis,
    }
