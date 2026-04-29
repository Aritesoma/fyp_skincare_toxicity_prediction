"""
ToxiScan AI — Flask Backend
============================
Pipeline:
  POST /predict      (multipart image) -> EasyOCR -> fuzzy match -> ML -> JSON
  POST /predict-text (JSON)            -> fuzzy match -> ML -> JSON
  GET  /health                         -> status check
  GET  /test                           -> quick pipeline test
"""

import os
import re
import logging
import traceback

import cv2
import easyocr
import joblib
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
from PIL import Image
from rapidfuzz import process, fuzz
from synonyms import SYNONYMS

# ── Logging ───────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

# ── Flask ─────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)

# ── Paths ─────────────────────────────────────────────────────────────
_HERE      = os.path.dirname(os.path.abspath(__file__))
_MODEL_DIR = os.path.join(_HERE, "models")

# ── Load ML models ────────────────────────────────────────────────────
log.info("Loading ML models from: %s", _MODEL_DIR)
try:
    rfc_pipe = joblib.load(os.path.join(_MODEL_DIR, "rf_classifier.pkl"))
    rfr_pipe = joblib.load(os.path.join(_MODEL_DIR, "rf_regressor.pkl"))
    lr_pipe  = joblib.load(os.path.join(_MODEL_DIR, "lr_regressor.pkl"))
    meta     = joblib.load(os.path.join(_MODEL_DIR, "feature_metadata.pkl"))
except FileNotFoundError as exc:
    raise SystemExit(f"\n[FATAL] Missing model file: {exc}\n")

FEAT_CLF = meta["FEAT_CLF"]
FEAT_REG = meta["FEAT_REG"]
chem_df  = meta["chem"]

_name_map  = {
    str(r["chemical_name"]).lower(): str(r["chemical_name"])
    for _, r in chem_df.iterrows()
}
_all_names = list(_name_map.keys())

log.info("Models ready. %d chemicals | %d clf features | %d reg features",
         len(chem_df), len(FEAT_CLF), len(FEAT_REG))

# ── EasyOCR reader (loads once at startup — slow first time) ──────────
log.info("Initialising EasyOCR (this may take a moment on first run)...")
reader = easyocr.Reader(['en'], gpu=False)
log.info("EasyOCR ready.")

# ── Constants ─────────────────────────────────────────────────────────
_FUZZY_THRESHOLD  = 85
_MAX_IMAGE_PIXELS = 4_000 * 4_000

_FUZZY_BLACKLIST = {
    "dehydroacetic acid":   "dichloroacetic acid",
    "decyl glucoside":      "dichloroacetic acid",
    "glycerin":             "lithium hydroxide hydrate",
    "glycerol":             "lithium hydroxide hydrate",
    "water":                "benzenesulfonic acid, 2,4-dinitro-, sodium salt",
    "carbomer":             "benzenesulfonic acid, 2,4-dinitro-, sodium salt",
    "dimethicone":          "benzenesulfonic acid, 2,4-dinitro-, sodium salt",
}

_NOISE_RE = re.compile(
    r'^(?:www\.|http|©|®|™|\d{5,}|[^a-z]{6,}).*$',
    re.IGNORECASE,
)


# ─────────────────────────────────────────────────────────────────────
# SECTION 1 — OCR  (EasyOCR)
# ─────────────────────────────────────────────────────────────────────

def _run_easyocr(pil_img: Image.Image) -> list:
    """
    Convert PIL image to OpenCV format and run EasyOCR.
    Returns a list of raw text strings, one per detected text region.
    """
    # PIL -> numpy BGR array (what OpenCV / EasyOCR expects)
    img_np = cv2.cvtColor(np.array(pil_img.convert("RGB")), cv2.COLOR_RGB2BGR)

    # detail=0 returns plain strings, no bounding boxes needed
    raw_lines = reader.readtext(img_np, detail=0)

    log.info("EasyOCR detected %d text regions.", len(raw_lines))
    for i, line in enumerate(raw_lines):
        log.info("  [%d] '%s'", i, line)

    return raw_lines


# ─────────────────────────────────────────────────────────────────────
# SECTION 2 — TOKENISATION
# ─────────────────────────────────────────────────────────────────────
def _tokenise(block: str) -> list:
    """
    Split ingredient text into individual name candidates.
    """
    # Remove "Ingredients:" header if OCR picked it up
    block = re.sub(r'\b[Ii]ngredients?\s*:?\s*', '', block)

    # Remove parenthetical content
    block = re.sub(r'\([^)]*\)', '', block)

    # Handle slash-separated short words only
    block = re.sub(r'(\b\w{1,10})\s*/\s*(\w{1,10}\b)', r'\1, \2', block)

    # Split on commas, semicolons, newlines
    tokens = re.split(r'[,;\n]+', block)

    cleaned = []
    for tok in tokens:
        tok = tok.strip().strip(".*-•–—[]{}|\\/<>\"'").strip()
        tok = re.sub(r'\s+', ' ', tok).strip()

        # Strip trailing percentages
        tok = re.sub(r'\s*\d+\.?\d*\s*%\s*$', '', tok).strip()

        if not tok:
            continue
        if len(tok) < 4 or len(tok) > 60:  # raised min from 3 to 4
            continue                         # filters "Ure", "PEG", "Soy"
        if re.match(r'^\d+[\d.,\s%]*$', tok):
            continue
        if _NOISE_RE.match(tok):
            continue

        cleaned.append(tok)

    log.info("Tokenised %d candidates.", len(cleaned))
    return cleaned

def _extract_ingredients_from_image(pil_img: Image.Image) -> list:
    """
    Full OCR pipeline: EasyOCR -> join lines -> tokenise -> deduplicate
    """
    raw_lines = _run_easyocr(pil_img)

    # Join all lines into one block with comma separation
    # This lets _tokenise handle splitting cleanly
    full_text = ', '.join(raw_lines)

    log.info("Joined OCR text: %s", full_text[:300])

    candidates = _tokenise(full_text)

    # Deduplicate while preserving order
    seen   = set()
    unique = []
    for c in candidates:
        if c.lower() not in seen:
            seen.add(c.lower())
            unique.append(c)

    log.info("Total unique candidates: %d", len(unique))
    return unique


# ─────────────────────────────────────────────────────────────────────
# SECTION 3 — FUZZY MATCHING
# ─────────────────────────────────────────────────────────────────────

def _fuzzy_match(candidates: list) -> tuple:
    """
    Match candidates to ICE dataset names.
    Priority: synonym map -> exact match -> fuzzy match.
    """
    found   = []
    unknown = []
    seen    = set()

    for candidate in candidates:
        key = candidate.lower().strip()

        # 1) Synonym map
        key = SYNONYMS.get(key, key)

        # 2) Exact match
        if key in _name_map:
            original = _name_map[key]
            if original not in seen:
                found.append(original)
                seen.add(original)
            continue

        # 3) Fuzzy match
        result = process.extractOne(
            key,
            _all_names,
            scorer=fuzz.token_set_ratio,
            score_cutoff=_FUZZY_THRESHOLD,
        )

        if result:
            match_key, score, _ = result
            original = _name_map[match_key]

            # Block known bad fuzzy matches
            blacklisted = _FUZZY_BLACKLIST.get(key)
            if blacklisted and original.lower() == blacklisted:
                log.info("Blocked bad match: '%s' -> '%s'", key, original)
                unknown.append(candidate)
                continue

            if original not in seen:
                found.append(original)
                seen.add(original)
                log.debug("Fuzzy: '%s' -> '%s' (score %d)", candidate, original, score)
        else:
            unknown.append(candidate)

    log.info("Matched %d / %d candidates.", len(found), len(found) + len(unknown))
    return found, unknown


# ─────────────────────────────────────────────────────────────────────
# SECTION 4 — ML PREDICTION
# ─────────────────────────────────────────────────────────────────────

def _risk_label(prob: float) -> str:
    if prob >= 0.80: return "Very High"
    if prob >= 0.60: return "High"
    if prob >= 0.30: return "Moderate"
    return "Low"


def _empty_response(message: str, found: list = None) -> dict:
    return {
        "score":             0.0,
        "category":          "Low",
        "summary":           message,
        "detected_toxins":   [],
        "ingredients_found": found or [],
    }


def _predict(found_names: list) -> dict:
    """Run ML pipelines and return a product-level toxicity report."""

    if not found_names:
        return _empty_response(
            "No recognisable ingredients were found in the ICE dataset. "
            "The image may not show an ingredient list, or the listed "
            "ingredients may not appear in the toxicology database."
        )

    subset = chem_df[chem_df["chemical_name"].isin(found_names)].copy()

    if subset.empty:
        return _empty_response(
            "Ingredients were detected but could not be cross-referenced "
            "against the ICE toxicology database.",
            found=found_names,
        )

    X_c = subset[FEAT_CLF].values
    X_r = subset[FEAT_REG].values

    probs      = rfc_pipe.predict_proba(X_c)[:, 1]
    clf_labels = rfc_pipe.predict(X_c)
    rf_resp    = rfr_pipe.predict(X_r)
    lr_resp    = lr_pipe.predict(X_r)

    per_ingredient = []
    for i, name in enumerate(subset["chemical_name"].values):
        per_ingredient.append({
            "name":                  str(name),
            "toxicity_probability":  float(round(probs[i], 4)),
            "classification":        "ACTIVE" if clf_labels[i] == 1 else "INACTIVE",
            "rf_response_predicted": float(round(rf_resp[i], 2)),
            "lr_response_predicted": float(round(lr_resp[i], 2)),
            "risk_level":            _risk_label(float(probs[i])),
        })

    per_ingredient.sort(key=lambda d: d["toxicity_probability"], reverse=True)

    max_prob     = float(np.max(probs))
    mean_prob    = float(np.mean(probs))
    blended_prob = 0.70 * max_prob + 0.30 * mean_prob
    score_10     = round(blended_prob * 10, 1)

    overall_category = _risk_label(max_prob)

    detected_toxins = [
        d["name"] for d in per_ingredient
        if d["classification"] == "ACTIVE" and d["toxicity_probability"] >= 0.30
    ]

    n_total   = len(per_ingredient)
    n_concern = len(detected_toxins)

    if overall_category == "Very High":
        summary = (
            f"Critical: {n_concern} of {n_total} recognised ingredient(s) show "
            f"very high toxicity signals in the ICE in-vitro database. This product "
            f"carries serious skin sensitisation and irritation risk. Avoid use — "
            f"especially on sensitive, broken, or reactive skin."
        )
    elif overall_category == "High":
        summary = (
            f"{n_concern} of {n_total} recognised ingredient(s) were flagged with "
            f"high toxicity probability. This product poses a notable risk of skin "
            f"irritation or sensitisation based on in-vitro assay data. "
            f"Caution is strongly advised, particularly for sensitive skin types."
        )
    elif overall_category == "Moderate":
        summary = (
            f"{n_concern} of {n_total} recognised ingredient(s) showed moderate "
            f"toxicity signals. The product may cause reactions in sensitive individuals. "
            f"Patch-testing before regular use is recommended."
        )
    else:
        summary = (
            f"All {n_total} recognised ingredient(s) scored in the low-risk range. "
            f"No significant skin irritation or sensitisation concerns were identified "
            f"in the ICE in-vitro database."
        )

    ml_mapping_lines = [
        f"{d['name']} — {d['classification']} "
        f"(Toxicity Prob: {d['toxicity_probability']:.2%}, "
        f"Risk: {d['risk_level']}, "
        f"RF Response: {d['rf_response_predicted']}, "
        f"LR Response: {d['lr_response_predicted']})"
        for d in per_ingredient
    ]

    return {
        "score":             score_10,
        "category":          overall_category,
        "summary":           summary,
        "detected_toxins":   detected_toxins,
        "ingredients_found": ml_mapping_lines,
        "_per_ingredient":   per_ingredient,
    }


# ─────────────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────────────

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No 'image' field in the request."}), 400

    file = request.files["image"]
    if not file or file.filename == "":
        return jsonify({"error": "Empty or missing image."}), 400

    try:
        Image.MAX_IMAGE_PIXELS = _MAX_IMAGE_PIXELS
        pil_img = Image.open(file.stream)
        pil_img.load()
    except Exception as exc:
        return jsonify({"error": "Could not open the image."}), 400

    try:
        candidates = _extract_ingredients_from_image(pil_img)
    except Exception as exc:
        log.error("OCR error:\n%s", traceback.format_exc())
        return jsonify({"error": f"OCR failed: {exc}"}), 500

    if not candidates:
        return jsonify(_empty_response(
            "No readable text was extracted from the image. "
            "Please upload a well-lit, in-focus photo of the ingredient label, "
            "or use the manual text input instead."
        ))

    found, unknown = _fuzzy_match(candidates)
    result         = _predict(found)
    result["ingredients_unknown"] = unknown
    return jsonify(result), 200


@app.route("/predict-text", methods=["POST"])
def predict_text():
    data = request.get_json(silent=True)
    if not data or "ingredients" not in data:
        return jsonify({"error": "JSON body must contain an 'ingredients' field."}), 400

    raw = data["ingredients"]
    if isinstance(raw, str):
        candidates = _tokenise(raw)
    elif isinstance(raw, list):
        candidates = [str(x).strip() for x in raw if str(x).strip()]
    else:
        return jsonify({"error": "'ingredients' must be a string or list."}), 400

    if not candidates:
        return jsonify({"error": "No ingredient names provided."}), 400

    found, unknown = _fuzzy_match(candidates)
    result         = _predict(found)
    result["ingredients_unknown"] = unknown
    return jsonify(result), 200


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status":          "ok",
        "chemicals":       int(len(chem_df)),
        "features_clf":    int(len(FEAT_CLF)),
        "features_reg":    int(len(FEAT_REG)),
        "fuzzy_threshold": _FUZZY_THRESHOLD,
    }), 200


@app.route("/debug-ocr", methods=["POST"])
def debug_ocr():
    """Returns raw EasyOCR output for debugging."""
    if "image" not in request.files:
        return jsonify({"error": "No image"}), 400
    file    = request.files["image"]
    pil_img = Image.open(file.stream)
    pil_img.load()
    raw_lines  = _run_easyocr(pil_img)
    candidates = _extract_ingredients_from_image(pil_img)
    found, unknown = _fuzzy_match(candidates)
    return jsonify({
        "raw_lines":  raw_lines,
        "candidates": candidates,
        "found":      found,
        "unknown":    unknown,
    })


@app.route("/test", methods=["GET"])
def test():
    """Quick test — bypasses OCR, runs known ingredients through the pipeline."""
    test_ingredients = [
        "Water", "Glycerin", "Dimethicone", "Petrolatum",
        "Cetyl Alcohol", "Methylparaben", "Propylparaben",
        "Ethylparaben", "Sodium Hydroxide", "Carbomer",
        "Cyclopentasiloxane", "Cyclohexasiloxane",
        "Diazolidinyl Urea", "Tetrasodium EDTA",
    ]
    candidates     = _tokenise(", ".join(test_ingredients))
    found, unknown = _fuzzy_match(candidates)
    result         = _predict(found)
    result["ingredients_unknown"] = unknown
    return jsonify(result)


# ─────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True)
