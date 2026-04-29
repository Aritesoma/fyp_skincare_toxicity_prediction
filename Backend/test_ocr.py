"""
Run this in your VSCode terminal to debug OCR without any extra tools.
Make sure app.py (Flask server) is running first in a separate terminal.
"""
import requests

# ── Test 1: OCR debug ─────────────────────────────────────────────────
print("=" * 60)
print("TEST 1 — OCR DEBUG")
print("=" * 60)

with open("ingredients.jpeg", "rb") as f:
    response = requests.post(
        "http://127.0.0.1:5000/debug-ocr",
        files={"image": ("ingredients.jpeg", f, "image/jpeg")},
    )

data = response.json()

print("\n--- RAW OCR OUTPUT ---")
print(data.get("raw_ocr", "EMPTY"))

print("\n--- PREPROCESSED OCR OUTPUT ---")
print(data.get("preprocessed_ocr", "EMPTY"))

print("\n--- TOKENISED CANDIDATES ---")
for i, c in enumerate(data.get("candidates", [])):
    print(f"  [{i}] '{c}'")

print("\n--- FUZZY MATCHED (FOUND) ---")
for name in data.get("found", []):
    print(f"  + {name}")

print("\n--- NOT MATCHED (UNKNOWN) ---")
for name in data.get("unknown", []):
    print(f"  - {name}")


# ── Test 2: Text prediction (bypasses OCR) ────────────────────────────
print("\n" + "=" * 60)
print("TEST 2 — PREDICT-TEXT (no OCR)")
print("=" * 60)

response2 = requests.post(
    "http://127.0.0.1:5000/predict-text",
    json={
        "ingredients": (
            "Water, Glycerin, Dimethicone, Petrolatum, Cetyl Alcohol, "
            "Methylparaben, Ethylparaben, Propylparaben, Sodium Hydroxide, "
            "Carbomer, Cyclopentasiloxane, Cyclohexasiloxane, "
            "Diazolidinyl Urea, Tetrasodium EDTA, Ethylhexyl Palmitate, "
            "Glyceryl Stearate, Isopropyl Isostearate"
        )
    },
)

data2 = response2.json()
print(f"\n  Score    : {data2.get('score')}")
print(f"  Category : {data2.get('category')}")
print(f"  Summary  : {data2.get('summary')}")
print(f"\n  Matched  : {data2.get('ingredients_found')}")
print(f"  Toxins   : {data2.get('detected_toxins')}")
print(f"  Unknown  : {data2.get('ingredients_unknown')}")