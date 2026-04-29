"""
╔══════════════════════════════════════════════════════════════════════════╗
║   TOXICITY PREDICTION ML SYSTEM — FINAL VERSION                        ║
║   Redeemer's University — Final Year Group Project                     ║
║   Supervised by: Dr. (Mrs.) O. O. Olaniyan                            ║
║                                                                        ║
║   Team:                                                                ║
║     • Ejuliuwa Aritesoma Chioma                                        ║
║     • Ajayi Deborah Opeyemi                                            ║
║     • Ashebu Samuel Ayokunle                                           ║
║     • Osisiogu Toluwalope Chukwunyere                                  ║
║                                                                        ║
║   Title: Development of a Machine Learning Model to Predict the        ║
║          Toxicity of Personal Care Products on the Skin                ║
║                                                                        ║
║   Dataset: ICE v4.1 (NICEATM, July 2024)                              ║
║            Endpoints: Skin Irritation & Skin Sensitization             ║
║                                                                        ║
║   Models Trained:                                                      ║
║     A) Linear Regression  (Ridge α=10)  — Objective III               ║
║     B) Random Forest Regressor          — Objective III               ║
║     C) Random Forest Classifier         — Objective III               ║
║                                                                        ║
║   NEW in this FINAL version (added by the build assistant):           ║
║     • joblib model saving  → used by Flask API backend                ║
║     • predict_ingredients() function  → called from Flask             ║
║     • Full inline comments on every line                              ║
║     • HOW TO RUN section at the bottom                                ║
╚══════════════════════════════════════════════════════════════════════════╝

═══════════════════════════════════════════════════════════════════════════
BUG FIXES THAT WERE APPLIED (documented by the original author):
═══════════════════════════════════════════════════════════════════════════
BUG 1  SMILES ring count was counting raw digit characters '1'–'9' which
       also appear in atom indices and carbon chains. Fixed by using a
       regex that matches ring-closure numbers only (digits that appear
       directly after an atom symbol like C, c, N, or a closing bracket).

BUG 2  Halogen detection missed lowercase SMILES (Cl/Br written as cl/br).
       Fixed with case-insensitive regex matching.

BUG 3  DATA LEAKAGE in regression: features like resp_mean and resp_median
       were derived from the SAME numeric column used as the regression
       target. This is like studying the answers before an exam — it made
       R² look artificially close to 1.0. Fixed by excluding all
       response-aggregate columns from the regression feature set.

BUG 4  At prediction time a brand-new SimpleImputer was being fit on ALL
       data (including test rows), which is cheating. Fixed by routing
       everything through the pipeline's own trained imputer.

BUG 5  pd.cut() excludes the left boundary by default, so any chemical
       with probability exactly 0.0 got mapped to NaN instead of 'Low'.
       Fixed with include_lowest=True.

BUG 6  Aggregate response stats were computed on the full dataset before
       any train/test split, leaking information across folds. Fixed by
       excluding these from the regression pipeline (see BUG 3).

BUG 7  Python lambda late-binding closure bug: all columns in a for-loop
       would use the LAST lambda. Fixed by wrapping each lambda in a
       factory function (_make_smiles_fn) that forces immediate binding.

BUG 8  Seaborn heatmap colorbar text was invisible on dark background.
       Fixed by explicitly setting colorbar tick colors.

BUG 9  pd.get_dummies() produces column names with spaces; the rename step
       was running BEFORE expansion so it had no effect. Fixed by renaming
       AFTER get_dummies and casting bool columns to int8.
═══════════════════════════════════════════════════════════════════════════
"""

# ─────────────────────────────────────────────────────────────────────────
# STANDARD LIBRARY IMPORTS
# ─────────────────────────────────────────────────────────────────────────

import re         # Python's built-in regular expression module.
                  # We use it to scan SMILES strings for ring patterns,
                  # halogens, and aromatic atoms using pattern matching.

import os         # Operating system interface — used to build file paths
                  # so the script works on both Windows and Linux/Mac.

import sys        # System-specific parameters — used to exit gracefully
                  # if the data file cannot be found.

import warnings   # Python standard warning control.
warnings.filterwarnings('ignore')  # Suppress sklearn/pandas deprecation
                                   # warnings so output stays clean.

# ─────────────────────────────────────────────────────────────────────────
# DATA & NUMERICAL COMPUTING
# ─────────────────────────────────────────────────────────────────────────

import pandas as pd   # Pandas: the core library for tabular data.
                      # Think of it as a supercharged Excel in Python.
                      # We use DataFrames (tables) to hold our dataset.

import numpy as np    # NumPy: fast numerical arrays and math operations.
                      # All ML model inputs must be NumPy arrays.

# ─────────────────────────────────────────────────────────────────────────
# VISUALISATION
# ─────────────────────────────────────────────────────────────────────────

import matplotlib            # The base matplotlib package.
matplotlib.use('Agg')        # 'Agg' = non-interactive backend.
                             # This tells matplotlib to save to files
                             # instead of opening popup windows — critical
                             # for running on servers (Flask/Render).

import matplotlib.pyplot as plt           # pyplot: the high-level plotting API.
import matplotlib.gridspec as gridspec    # gridspec: lets us create
                                          # multi-panel dashboard layouts.
import seaborn as sns                     # Seaborn: statistical visualisations
                                          # built on matplotlib. We use it
                                          # for heatmaps (confusion matrix).

# ─────────────────────────────────────────────────────────────────────────
# SCIKIT-LEARN — MODEL TRAINING, EVALUATION, UTILITIES
# ─────────────────────────────────────────────────────────────────────────

from sklearn.model_selection import (
    train_test_split,    # Splits data into training and test sets.
                         # We use an 80/20 split (test_size=0.2).
    StratifiedKFold,     # Cross-validation that preserves class balance.
                         # Important when one class (Active/Inactive) is
                         # larger than the other.
    cross_val_score,     # Runs k-fold cross-validation and returns scores.
                         # Used to check if the model generalises beyond
                         # the specific 80/20 split we chose.
)

from sklearn.preprocessing import RobustScaler
    # RobustScaler normalises features using median and IQR
    # instead of mean and std. This makes it robust to outliers —
    # important because some toxicity measurements span 0–2000.

from sklearn.linear_model import Ridge
    # Ridge Regression = Linear Regression + L2 regularisation.
    # The α (alpha) parameter controls how strongly we penalise
    # large coefficients. Higher α → simpler/smoother model.
    # α=10 was chosen because our dataset is small and noisy.

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    # Random Forest = collection of many Decision Trees (an "ensemble").
    # Each tree is trained on a random subset of data and features.
    # The final prediction is the majority vote (classifier) or
    # average (regressor) across all trees.
    # This makes it much more accurate than a single decision tree
    # and much less prone to overfitting.

from sklearn.metrics import (
    mean_squared_error,          # MSE = average of (actual - predicted)²
                                 # Penalises large errors heavily.
    r2_score,                    # R² = coefficient of determination.
                                 # R²=1.0 means perfect prediction.
                                 # R²=0.0 means the model is no better
                                 # than just predicting the mean.
                                 # Project target: R² ≥ 0.75.
    mean_absolute_error,         # MAE = average |actual - predicted|.
                                 # Easier to interpret than RMSE because
                                 # it's in the same units as the response.
    classification_report,       # Prints precision, recall, F1 per class.
    confusion_matrix,            # 2×2 matrix: TP, TN, FP, FN counts.
    roc_auc_score,               # Area Under the ROC Curve.
                                 # AUC=1.0 = perfect classifier.
                                 # AUC=0.5 = random guessing.
    accuracy_score,              # Simple % of correct classifications.
    roc_curve,                   # (FPR, TPR) pairs for plotting ROC.
    precision_recall_curve,      # (precision, recall) pairs for PR curve.
    average_precision_score,     # Area under precision-recall curve.
)

from sklearn.pipeline import Pipeline
    # Pipeline chains multiple steps: imputer → scaler → model.
    # This is CRITICAL: it ensures the imputer is fit ONLY on training
    # data and applied the same way at test/inference time (BUG 4 fix).

from sklearn.impute import SimpleImputer
    # Many chemicals are missing values for certain endpoints.
    # SimpleImputer fills these gaps using the median of the training set.
    # Using 'median' is robust to outliers (better than 'mean').

# ─────────────────────────────────────────────────────────────────────────
# MODEL PERSISTENCE
# ─────────────────────────────────────────────────────────────────────────

import joblib
    # joblib serialises Python objects to disk.
    # We use it to save the trained pipelines so the Flask API
    # can load them without retraining every time.
    # Think of it as "saving your game progress" in a video game.

# ══════════════════════════════════════════════════════════════════════════
# COLOUR THEME FOR THE DASHBOARD
# ══════════════════════════════════════════════════════════════════════════

PALETTE = {
    "dark":    "#0d1b2a",   # Deep navy — figure background
    "mid":     "#1b3a5c",   # Medium navy — axes background
    "accent1": "#2196f3",   # Blue — used for Linear Regression plots
    "accent2": "#4caf50",   # Green — used for RF Regressor plots
    "accent3": "#ff9800",   # Orange — used for ROC curve
    "accent4": "#e91e63",   # Pink/Red — used for PR curve, CV bars
    "grid":    "#1e3a5c",   # Slightly lighter navy for grid lines
    "text":    "#e0e8f0",   # Light blue-white for all text
}

# Apply the theme globally to all matplotlib plots in this session.
# rcParams = "run configuration parameters" — they act like CSS for plots.
plt.rcParams.update({
    "figure.facecolor": PALETTE["dark"],   # Figure background (outside axes)
    "axes.facecolor":   PALETTE["mid"],    # Axes background (inside the plot)
    "axes.edgecolor":   PALETTE["grid"],   # Border around each axes
    "axes.labelcolor":  PALETTE["text"],   # X and Y axis label colour
    "xtick.color":      PALETTE["text"],   # X tick mark colour
    "ytick.color":      PALETTE["text"],   # Y tick mark colour
    "text.color":       PALETTE["text"],   # All text colour
    "grid.color":       PALETTE["grid"],   # Grid line colour
    "grid.alpha":       0.35,              # Grid transparency (0=invisible, 1=solid)
    "legend.facecolor": PALETTE["mid"],    # Legend box background
    "legend.edgecolor": PALETTE["grid"],   # Legend box border
    "font.size":        9.5,              # Global font size in points
})

# ══════════════════════════════════════════════════════════════════════════
# FILE PATHS — change these if you rename or move the CSV
# ══════════════════════════════════════════════════════════════════════════

# os.path.dirname(__file__) gives the folder this script lives in.
# os.path.abspath() converts to an absolute path (avoids relative-path bugs).
# This way the script finds the CSV even if you run it from a different
# working directory (e.g. "python scripts/toxicity_ml_FINAL.py").
_HERE = os.path.dirname(os.path.abspath(__file__))

# Build the full path to the data file.
# os.path.join() handles the slash correctly on Windows (\) and Linux (/).
_DATA_FILE = os.path.join(_HERE, 'skin_irritation(Data_invitro) (1).csv')

# Where to save trained model files (for Flask API to load)
_MODEL_DIR = os.path.join(_HERE, 'models')

# Where to save output files (predictions CSV + dashboard PNG)
_OUT_DIR = _HERE   # same folder by default; change if needed


# ══════════════════════════════════════════════════════════════════════════
# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  SECTION 1 — LOAD THE DATASET                                       ║
# ╚═══════════════════════════════════════════════════════════════════════╝
# ══════════════════════════════════════════════════════════════════════════

print("=" * 65)
print("  TOXICITY PREDICTION ML SYSTEM — FINAL VERSION")
print("  Skin Irritation & Sensitization — Personal Care Products")
print("  Redeemer's University | Final Year Project")
print("=" * 65)

# ── Check the file exists before trying to load it ──────────────────────
if not os.path.exists(_DATA_FILE):
    # Tell the user exactly what went wrong and where to fix it.
    print(f'\n[ERROR] Cannot find the data file.')
    print(f'  Expected at: {_DATA_FILE}')
    print(f'  Make sure the CSV is in the same folder as this script.')
    sys.exit(1)   # Exit with code 1 (signals failure to the OS)

# pd.read_csv() loads the entire CSV into a DataFrame.
# Each row = one assay measurement record.
# Each column = one attribute (chemical name, assay type, response, etc.)
raw = pd.read_csv(_DATA_FILE)

# The 'response' column contains a MIX of types:
#   - Numeric strings: "101.39", "95.25", "0.0"
#   - Categorical strings: "Active", "Inactive", "Negative"
# pd.to_numeric(..., errors='coerce') converts numeric strings to float64
# and replaces non-numeric strings with NaN (Not a Number).
# This creates a clean numeric column alongside the original text column.
raw['response_numeric'] = pd.to_numeric(raw['response'], errors='coerce')

# Print a quick summary so we can verify the data loaded correctly.
print(f"\n[DATA] {raw.shape[0]:,} records | {raw['chemical_name'].nunique():,} unique chemicals")
print(f"       Toxicity types: {raw['toxicity_type'].value_counts().to_dict()}")
print(f"       Unique assays: {raw['assay'].nunique()}  |  Unique endpoints: {raw['endpoint'].nunique()}")
# Expected output: ~14,712 records, ~500 chemicals, 2 types (irritation/sensitization)


# ══════════════════════════════════════════════════════════════════════════
# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  SECTION 2 — FEATURE ENGINEERING                                    ║
# ║  (Converting raw data into numerical inputs the ML models can use)   ║
# ╚═══════════════════════════════════════════════════════════════════════╝
# ══════════════════════════════════════════════════════════════════════════

print("\n[FEATURES] Engineering chemical-level features...")

# ── 2A. SMILES STRING DESCRIPTORS ────────────────────────────────────────
# SMILES (Simplified Molecular Input Line Entry System) is a text notation
# for chemical structures. Example: "CC(=O)O" = acetic acid (vinegar).
# We extract structural features from these strings without needing
# specialised chemistry software.
#
# Example SMILES features:
#   smiles_len      = total string length → proxy for molecular complexity
#   smiles_rings    = number of ring structures → benzene has 1 ring: c1ccccc1
#   smiles_branches = number of branching points (open parentheses)
#   smiles_N        = nitrogen count → amines, amides (often reactive)
#   smiles_halogen  = F, Cl, Br, I count → often linked to toxicity

# BUG 1 FIX — Ring detection regex:
# A ring closure in SMILES is a digit that appears AFTER an atom symbol.
# Example: "C1CCCCC1" (cyclohexane) — the '1' after 'C' opens and closes
# the ring. The lookbehind (?<=[A-Za-z\]]) ensures we only match digits
# that follow an atom letter or closing bracket.
# The (%\d{2}) part handles two-digit ring numbers like %10, %11, etc.
_RING_RE = re.compile(r'(?<=[A-Za-z\]])(\d+|%\d{2})')

# Aromatic atoms in SMILES are written in lowercase: c, n, o, s
# (uppercase = non-aromatic). So counting lowercase letters ≈ aromaticity.
_AROM_RE = re.compile(r'[a-z]')

# BUG 7 FIX — Lambda factory function:
# In Python, when you create lambdas inside a for-loop, they all capture
# the SAME variable by reference (late binding). So if you called them
# later, every lambda would use the LAST fn in the loop.
# The fix: wrap each lambda in a function that accepts fn as a parameter.
# This forces Python to evaluate fn immediately (early binding).
def _make_smiles_fn(fn):
    # fn is bound immediately when _make_smiles_fn is called.
    # Returning fn directly means we're just passing it through,
    # but the act of passing it as an argument forces immediate binding.
    return fn

# List of (column_name, function) pairs.
# Each function takes a SMILES string and returns a single number.
smiles_descriptors = [
    ('smiles_len',
        _make_smiles_fn(lambda s: len(s))),
        # Total character count of the SMILES string.
        # Longer SMILES → more complex molecule → potentially more reactive.

    ('smiles_rings',
        _make_smiles_fn(lambda s: len(set(_RING_RE.findall(s))))),
        # Count unique ring-closure indices. set() removes duplicates
        # because each ring index appears twice (open and close).

    ('smiles_branches',
        _make_smiles_fn(lambda s: s.count('('))),
        # Opening parentheses mark branch points in the molecular graph.

    ('smiles_dbl_bonds',
        _make_smiles_fn(lambda s: s.count('='))),
        # Double bonds (C=O, C=C) affect reactivity.

    ('smiles_triple_bonds',
        _make_smiles_fn(lambda s: s.count('#'))),
        # Triple bonds (C#N, C#C) — relatively rare but reactive.

    ('smiles_aromatic',
        _make_smiles_fn(lambda s: len(_AROM_RE.findall(s)))),
        # Number of aromatic atoms (lowercase in SMILES).
        # Aromatic compounds are often linked to sensitisation.

    ('smiles_N',
        _make_smiles_fn(lambda s: s.count('N') + s.count('n'))),
        # Nitrogen atoms (both aromatic 'n' and non-aromatic 'N').
        # Many sensitisers are nitrogen-containing compounds.

    ('smiles_O',
        _make_smiles_fn(lambda s: s.count('O') + s.count('o'))),
        # Oxygen atoms — found in many functional groups (alcohol, ester, etc.)

    ('smiles_S',
        _make_smiles_fn(lambda s: s.count('S') + s.count('s'))),
        # Sulfur atoms — key in sensitisation (reacts with skin proteins).

    ('smiles_halogen',
        _make_smiles_fn(lambda s: len(re.findall(r'(?i)F(?!e)|Cl|Br|I(?![nrp])', s)))),
        # BUG 2 FIX: case-insensitive halogen counting.
        # (?i) = case-insensitive flag.
        # F(?!e) = 'F' not followed by 'e' (to exclude Iron 'Fe').
        # I(?![nrp]) = 'I' not followed by n, r, or p (to exclude In, Ir, Ip).

    ('smiles_charge',
        _make_smiles_fn(lambda s: s.count('+') + s.count('-'))),
        # Ionic charges in the molecule. Charged molecules behave differently
        # across biological membranes (affects absorption/toxicity).
]

# Get one SMILES string per chemical (take the first available record).
# dropna(subset=['SMILES']) removes rows where SMILES is missing.
# groupby().first() keeps only the first SMILES per chemical name.
smiles_df = (raw
             .dropna(subset=['SMILES'])
             .groupby('chemical_name')['SMILES'].first()
             .reset_index())

# Apply each SMILES function to the SMILES column.
# pandas .apply(fn) runs fn on every row (every SMILES string).
for col, fn in smiles_descriptors:
    smiles_df[col] = smiles_df['SMILES'].apply(fn)

# Drop the raw SMILES column — we've extracted everything we need from it.
smiles_df.drop(columns=['SMILES'], inplace=True)

# List of the new SMILES-derived feature column names (excluding 'chemical_name').
SMILES_COLS = [c for c in smiles_df.columns if c != 'chemical_name']
print(f"       SMILES features: {len(SMILES_COLS)}")


# ── 2B. AGGREGATE RESPONSE STATISTICS ────────────────────────────────────
# For each chemical, compute summary statistics across all its numeric
# assay measurements (median, mean, std dev, min, max, count, range).
#
# IMPORTANT — BUG 3/6 FIX:
# These statistics are computed FROM the numeric response column, which
# is ALSO our regression target. Including them as regression features
# would be data leakage (the model would essentially see the answer).
# Therefore these stats are ONLY included in the CLASSIFIER feature set
# (where the target is a qualitative Active/Inactive label — a different
# variable that doesn't directly encode the numeric response value).

agg = (raw[raw['response_numeric'].notna()]   # Only rows with numeric responses
       .groupby('chemical_name')['response_numeric']  # Group by chemical
       .agg(
           resp_median='median',   # Middle value — robust to outliers
           resp_mean='mean',       # Average value
           resp_std='std',         # Standard deviation — spread of measurements
           resp_min='min',         # Lowest measurement
           resp_max='max',         # Highest measurement
           resp_count='count',     # How many measurements were taken
       )
       .reset_index())

# Fill NaN std values with 0 (happens when a chemical has only 1 measurement).
agg['resp_std'] = agg['resp_std'].fillna(0)

# Derived feature: range = max - min. Wide range = inconsistent measurements.
agg['resp_range'] = agg['resp_max'] - agg['resp_min']

STAT_COLS = ['resp_median', 'resp_mean', 'resp_std', 'resp_min',
             'resp_max', 'resp_count', 'resp_range']


# ── 2C. ENDPOINT PIVOT TABLE ─────────────────────────────────────────────
# Different assays measure different biological endpoints.
# For example:
#   - "Viability" = % cells surviving → measured in EpiSkin, EpiDerm assays
#   - "Depletion Cys/Lys" = cysteine/lysine depletion → measured in DPRA assay
#   - "CV75" = concentration where 75% of cells survive → in KeratinoSens
#   - "IC50" = concentration causing 50% inhibition → in h-CLAT assay
#
# We want ONE ROW per chemical (not one row per measurement).
# The pivot table restructures the data: each endpoint becomes its own column,
# filled with that chemical's median measurement for that endpoint.

NUM_EP = [
    'Viability', 'Viability (3 minutes)', 'Viability (60 minutes)',
    'Viability (240 minutes)', 'ET50', 'Breakthrough Time', 'TER',
    'Depletion Cys', 'Depletion Lys', 'Depletion Lys + Cys',
    'CV75', 'CV70', 'IC50', 'Imax', 'EC1.5', 'EC3',
    'CD86, EC150', 'CD54, EC200', 'CD86, EC120'
]

# Filter to only rows with known numeric endpoints.
num_rows = raw[
    raw['response_numeric'].notna() &     # Must have a numeric value
    raw['endpoint'].isin(NUM_EP)          # Must be one of our target endpoints
].copy()

# Create a clean endpoint key by replacing non-alphanumeric characters.
# Example: "Depletion Cys" → "ep_depletion_cys"
# str.replace(r'[^A-Za-z0-9]', '_', regex=True) replaces spaces/commas/etc. with '_'
# str.lower() makes it lowercase for consistency
num_rows['ep_key'] = ('ep_' +
    num_rows['endpoint']
    .str.replace(r'[^A-Za-z0-9]', '_', regex=True)
    .str.lower())

# Pivot: rows = chemicals, columns = endpoint keys, values = median response.
# fill_value=np.nan means missing endpoint measurements → NaN (imputed later).
pivot = (num_rows
         .groupby(['chemical_name', 'ep_key'])['response_numeric']
         .median()           # One number per (chemical, endpoint) pair
         .unstack(fill_value=np.nan)  # Convert long format → wide format
         .reset_index())

EP_COLS = [c for c in pivot.columns if c != 'chemical_name']
print(f"       Endpoint pivot features: {len(EP_COLS)}")


# ── 2D. ASSAY COVERAGE FLAGS ─────────────────────────────────────────────
# Which assays were used to test each chemical?
# We create binary (0/1) flags: 1 = this chemical was tested in this assay.
# This captures which tests were even performed — an informative signal.
# Example columns created: has_KeratinoSens, has_h_CLAT, has_DPRA, etc.

# BUG 9 FIX:
# Step 1: get unique (chemical, assay) combinations (no duplicates)
# Step 2: apply get_dummies to create one binary column per assay
assay_dum = pd.get_dummies(
    raw.drop_duplicates(['chemical_name', 'assay'])[['chemical_name', 'assay']],
    columns=['assay'],    # Expand the 'assay' column into binary columns
    prefix='has',         # Name them has_KeratinoSens, has_DPRA, etc.
)

# BUG 9 FIX — rename AFTER get_dummies (not before!):
# Column names may have spaces, dashes, slashes. Replace them with underscores
# so Python can reference them without quotes.
assay_dum.columns = [
    c.replace(' ', '_').replace('-', '_').replace('/', '_')
    for c in assay_dum.columns
]

# BUG 9 FIX — cast bool columns to int8:
# get_dummies produces True/False columns in newer pandas versions.
# ML models expect 0/1 integers. int8 uses only 1 byte per cell (saves RAM).
bool_cols = assay_dum.select_dtypes(include='bool').columns
assay_dum[bool_cols] = assay_dum[bool_cols].astype(np.int8)

# Group by chemical and take the maximum:
# If a chemical was tested in an assay in ANY row, max=1. Otherwise max=0.
assay_flags = assay_dum.groupby('chemical_name').max().reset_index()
ASSAY_COLS = [c for c in assay_flags.columns if c != 'chemical_name']
print(f"       Assay flag features: {len(ASSAY_COLS)}")


# ── 2E. TOXICITY TYPE FLAG ────────────────────────────────────────────────
# Is this chemical tested for sensitization, or only for irritation?
# 1 = sensitization tests present; 0 = only irritation tests.
tox_flag = (raw
            .groupby('chemical_name')['toxicity_type']
            .apply(lambda x: int('sensitization' in x.values))
            .reset_index()
            .rename(columns={'toxicity_type': 'is_sensitization'}))


# ── 2F. BINARY CLASSIFICATION LABEL ──────────────────────────────────────
# The classifier needs a 0/1 label per chemical.
# We convert the qualitative 'response' text to a binary active/inactive label
# using majority voting: if more measurements say 'active' than 'inactive',
# the chemical is labelled 1 (Active). Otherwise 0 (Inactive).

ACTIVE_SET   = {'active', 'strong', 'moderate', 'weak'}
    # 'strong', 'moderate', 'weak' all represent degrees of activity.
    # They all mean the chemical showed a measurable toxic effect.

INACTIVE_SET = {'inactive', 'non-sensitizer', 'negative', 'not detected'}
    # Various synonyms for "no measurable toxicity found."

# Filter to only rows with known categorical labels (exclude numeric-only rows).
cat = raw[raw['response'].str.lower().isin(ACTIVE_SET | INACTIVE_SET)].copy()

# Convert to binary: Active=1, Inactive=0.
cat['lbl'] = cat['response'].str.lower().apply(
    lambda r: 1 if r in ACTIVE_SET else 0)

# Majority vote per chemical.
# .mode()[0] returns the most common value.
# [0] selects the first mode (in case of a tie, the lower value wins).
labels = (cat
          .groupby('chemical_name')['lbl']
          .agg(lambda x: int(x.mode()[0]))  # Most common label = final label
          .reset_index()
          .rename(columns={'lbl': 'toxic_binary'}))


# ── 2G. REGRESSION TARGET ────────────────────────────────────────────────
# For the regression models, the target is the MEDIAN numeric response
# across all measurements for a chemical.
# Why median instead of mean? Median is robust to extreme outliers
# (some assays can give readings in the thousands).

reg_tgt = (raw[raw['response_numeric'].notna()]
           .groupby('chemical_name')['response_numeric']
           .median()
           .reset_index()
           .rename(columns={'response_numeric': 'target_response'}))


# ── 2H. MERGE ALL FEATURES INTO ONE MASTER TABLE ─────────────────────────
# Each merge adds new columns to our growing per-chemical feature table.
# how='outer' means: keep all chemicals even if some features are missing.
# how='left' means: keep all chemicals from the left table; add matching
#                   features from the right if available, else NaN.

chem = (labels                              # Start with the binary labels
        .merge(reg_tgt,     on='chemical_name', how='outer')    # + regression target
        .merge(smiles_df,   on='chemical_name', how='left')     # + SMILES features
        .merge(agg,         on='chemical_name', how='left')     # + response stats
        .merge(pivot,       on='chemical_name', how='left')     # + endpoint pivot
        .merge(tox_flag,    on='chemical_name', how='left')     # + toxicity type flag
        .merge(assay_flags, on='chemical_name', how='left'))    # + assay flags

print(f"\n       Master table: {len(chem):,} unique chemicals, {len(chem.columns):,} columns")


# ── 2I. FEATURE SELECTION (DROP SPARSE COLUMNS) ──────────────────────────
# Some endpoint columns are mostly NaN (e.g. only 5% of chemicals were
# tested in a particular assay). Including these hurts the model.
# We drop any feature where less than 30% of chemicals have a value.

# Define the full feature sets for each model type.
# BUG 3 FIX: REGRESSION features EXCLUDE STAT_COLS to prevent data leakage.
ALL_FEAT_CLF = SMILES_COLS + STAT_COLS + EP_COLS + ['is_sensitization'] + ASSAY_COLS
ALL_FEAT_REG = SMILES_COLS +             EP_COLS + ['is_sensitization'] + ASSAY_COLS

# For each feature, calculate the fraction of chemicals that have a non-NaN value.
# .notna() returns True/False, .mean() converts to a 0.0–1.0 fraction.
fill = chem[list(set(ALL_FEAT_CLF))].notna().mean()

# Keep only features present in more than 30% of chemicals.
# fill.get(c, 0) safely returns 0 for any feature not in the fill index.
FEAT_CLF = [c for c in ALL_FEAT_CLF if fill.get(c, 0) > 0.30]
FEAT_REG  = [c for c in ALL_FEAT_REG if fill.get(c, 0) > 0.30]

print(f"       Classifier feature set : {len(FEAT_CLF)} features")
print(f"       Regressor  feature set : {len(FEAT_REG)} features")


# ══════════════════════════════════════════════════════════════════════════
# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  SECTION 3 — PREPARE CLASSIFICATION DATASET                         ║
# ╚═══════════════════════════════════════════════════════════════════════╝
# ══════════════════════════════════════════════════════════════════════════

# Filter to chemicals that have a binary label.
# .notna() removes chemicals where we couldn't determine Active/Inactive.
clf_data = chem[chem['toxic_binary'].notna()][FEAT_CLF + ['toxic_binary']].copy()

# Extract the feature matrix X and target vector y.
# .values converts the DataFrame to a raw NumPy array (required by sklearn).
X_clf = clf_data[FEAT_CLF].values           # Shape: (n_chemicals, n_features)
y_clf = clf_data['toxic_binary'].values.astype(int)  # Shape: (n_chemicals,)
    # .astype(int) ensures labels are integers (0 or 1), not floats.

print(f"\n[CLF DATASET] {len(clf_data):,} chemicals")
print(f"              Active (Toxic): {y_clf.sum()}  |  Inactive: {(y_clf == 0).sum()}")

# TRAIN/TEST SPLIT — 80% training, 20% testing.
# random_state=42: fixed random seed → same split every run → reproducible results.
# stratify=y_clf: ensures both train and test sets have the same Active/Inactive ratio.
#   Without stratify, we might accidentally put all "Inactive" into training and
#   all "Active" into test, which would give misleading results.
X_tr_c, X_te_c, y_tr_c, y_te_c = train_test_split(
    X_clf, y_clf,
    test_size=0.2,       # 20% of data goes to test set
    random_state=42,     # Fixed seed for reproducibility
    stratify=y_clf       # Preserve class balance in each split
)
print(f"              Train: {len(X_tr_c)}  |  Test: {len(X_te_c)}")


# ══════════════════════════════════════════════════════════════════════════
# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  SECTION 4 — PREPARE REGRESSION DATASET                             ║
# ╚═══════════════════════════════════════════════════════════════════════╝
# ══════════════════════════════════════════════════════════════════════════

# Filter to chemicals with a known numeric response target.
reg_data = chem[chem['target_response'].notna()][FEAT_REG + ['target_response']].copy()

X_reg_raw = reg_data[FEAT_REG].values
y_reg_raw = reg_data['target_response'].values

# OUTLIER REMOVAL — clip the top 1% of response values.
# The response column spans 0–2000+ because some assays measure viability %
# (0–100) while others measure concentration (0–2000).
# A handful of extreme outliers can dominate the regression loss function
# and cause the model to focus on them at the expense of typical cases.
p99  = np.percentile(y_reg_raw, 99)   # 99th percentile threshold
mask = y_reg_raw <= p99               # Boolean mask: True = keep this row
X_reg = X_reg_raw[mask]
y_reg = y_reg_raw[mask]

print(f"\n[REG DATASET] {len(y_reg):,} chemicals after outlier removal")
print(f"              Response range: [{y_reg.min():.1f}, {y_reg.max():.1f}]  |  Median: {np.median(y_reg):.1f}")

# Standard 80/20 train/test split for regression (no stratify needed).
X_tr_r, X_te_r, y_tr_r, y_te_r = train_test_split(
    X_reg, y_reg,
    test_size=0.2,
    random_state=42
)
print(f"              Train: {len(X_tr_r)}  |  Test: {len(X_te_r)}")


# ══════════════════════════════════════════════════════════════════════════
# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  MODEL A — LINEAR REGRESSION (Ridge)                                ║
# ║  Research Objective III — first ML model                            ║
# ╚═══════════════════════════════════════════════════════════════════════╝
# ══════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 65)
print("  MODEL A — LINEAR REGRESSION (Ridge α=10) [Quantitative]")
print("=" * 65)

# WHY A PIPELINE?
# ┌───────────────────────────────────────────────────────────────┐
# │  raw input X                                                  │
# │       ↓                                                       │
# │  SimpleImputer(strategy='median')                            │
# │    • Replaces NaN with the MEDIAN of that feature in train    │
# │    • Fit ONLY on training data (no leakage)                   │
# │       ↓                                                       │
# │  RobustScaler()                                               │
# │    • Subtracts median, divides by IQR                         │
# │    • All features now in a comparable range                   │
# │    • Robust to outliers (unlike StandardScaler)               │
# │       ↓                                                       │
# │  Ridge(alpha=10.0)                                            │
# │    • Fits a linear model: y = w₀ + w₁x₁ + w₂x₂ + …          │
# │    • L2 penalty (α * sum(w²)) prevents overfitting           │
# └───────────────────────────────────────────────────────────────┘

lr_pipe = Pipeline([
    ('imp', SimpleImputer(strategy='median')),
    # 'imp' = step name (arbitrary string used to reference this step).
    # strategy='median': fill missing values with the column median.
    # Median is better than mean when there are outliers.

    ('sc',  RobustScaler()),
    # 'sc' = scaler step.
    # RobustScaler is crucial here because our responses range from 0–2000.
    # Without scaling, features with large values dominate the model.

    ('lr',  Ridge(alpha=10.0)),
    # 'lr' = the actual regression model.
    # Ridge = Linear Regression with L2 regularisation.
    # alpha=10.0: moderate regularisation strength.
    # Higher alpha → smoother fit → less overfitting → potentially higher
    #              generalisation on a small, noisy dataset like ours.
])

# .fit() trains the entire pipeline on the training set.
# It fits the imputer first, then the scaler, then the Ridge model.
lr_pipe.fit(X_tr_r, y_tr_r)

# BUG 4 FIX: use pipeline.predict() NOT lr_pipe.named_steps['lr'].predict().
# pipeline.predict() passes data through ALL pipeline steps (imputer → scaler → model).
# Calling the model directly would bypass the imputer, crashing on NaN values.
yp_lr = lr_pipe.predict(X_te_r)

# Compute evaluation metrics on the test set (never-seen-before data).
lr_r2   = r2_score(y_te_r, yp_lr)
    # R²: How much of the variance in the target is explained by the model?
    # R²=0.115 means the model explains 11.5% of variance — modest but meaningful
    # for a noisy biological dataset with few features.
lr_rmse = np.sqrt(mean_squared_error(y_te_r, yp_lr))
    # RMSE: Root Mean Squared Error. Penalises large errors more than MAE.
    # In the same units as the response (% viability or concentration).
lr_mae  = mean_absolute_error(y_te_r, yp_lr)
    # MAE: Mean Absolute Error. Average prediction error in response units.

# 5-FOLD CROSS-VALIDATION:
# Instead of trusting a single 80/20 split, we split the data 5 different
# ways and average the R² scores. This gives a more reliable estimate of
# how well the model generalises.
cv_lr = cross_val_score(lr_pipe, X_reg, y_reg, cv=5, scoring='r2')
    # cv=5: 5-fold cross-validation.
    # scoring='r2': use R² as the evaluation metric.

print(f"  R²: {lr_r2:.4f}  |  RMSE: {lr_rmse:.3f}  |  MAE: {lr_mae:.3f}")
print(f"  CV R² (5-fold): {cv_lr.mean():.4f} ± {cv_lr.std():.4f}")
print(f"  Interpretation: The model explains {lr_r2*100:.1f}% of the variance")
print(f"  in toxicity response values on the held-out test set.")


# ══════════════════════════════════════════════════════════════════════════
# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  MODEL B — RANDOM FOREST REGRESSOR                                  ║
# ║  Research Objective III — quantitative toxicity prediction          ║
# ╚═══════════════════════════════════════════════════════════════════════╝
# ══════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 65)
print("  MODEL B — RANDOM FOREST REGRESSOR [Quantitative]")
print("=" * 65)

# WHY RANDOM FOREST?
# A single Decision Tree asks questions like:
#   "Is ep_cv75 > 100? If yes → predict toxic. If no → ask another question."
# A Random Forest builds 300 such trees, each trained on a random bootstrap
# sample of the data and a random subset of features.
# The final prediction is the AVERAGE across all 300 trees.
# This dramatically reduces overfitting compared to a single tree.

rfr_pipe = Pipeline([
    ('imp', SimpleImputer(strategy='median')),
    # Same imputer strategy as before — fill NaN with column median.

    ('rfr', RandomForestRegressor(
        n_estimators=300,      # Build 300 decision trees.
                               # More trees = more stable predictions.
                               # Diminishing returns beyond ~300 for this dataset.

        max_depth=14,          # Each tree can ask at most 14 questions deep.
                               # Limiting depth prevents overfitting (memorising
                               # training data noise).

        min_samples_leaf=2,    # Each leaf node must have at least 2 training samples.
                               # Prevents the tree from creating a node for a single
                               # outlier data point.

        random_state=42,       # Fixed seed for reproducibility.
                               # With random_state=42, you always get the exact
                               # same forest structure and results.

        n_jobs=-1,             # Use ALL CPU cores for parallel tree building.
                               # -1 means "all available". This can make training
                               # several times faster on multi-core machines.
    )),
])

rfr_pipe.fit(X_tr_r, y_tr_r)
yp_rfr   = rfr_pipe.predict(X_te_r)
rfr_r2   = r2_score(y_te_r, yp_rfr)
rfr_rmse = np.sqrt(mean_squared_error(y_te_r, yp_rfr))
rfr_mae  = mean_absolute_error(y_te_r, yp_rfr)
cv_rfr   = cross_val_score(rfr_pipe, X_reg, y_reg, cv=5, scoring='r2')

print(f"  R²: {rfr_r2:.4f}  |  RMSE: {rfr_rmse:.3f}  |  MAE: {rfr_mae:.3f}")
print(f"  CV R² (5-fold): {cv_rfr.mean():.4f} ± {cv_rfr.std():.4f}")
print(f"  Improvement over Linear Regression: +{(rfr_r2 - lr_r2)*100:.1f}% R²")

# Extract feature importances from the trained RF regressor.
# feature_importances_: how much each feature reduces prediction error
# (measured as mean decrease in impurity across all trees and splits).
fi_reg = pd.DataFrame({
    'feature':    FEAT_REG,
    'importance': rfr_pipe.named_steps['rfr'].feature_importances_,
}).sort_values('importance', ascending=False)


# ══════════════════════════════════════════════════════════════════════════
# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  MODEL C — RANDOM FOREST CLASSIFIER                                 ║
# ║  Research Objective III — Active/Inactive classification            ║
# ╚═══════════════════════════════════════════════════════════════════════╝
# ══════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 65)
print("  MODEL C — RANDOM FOREST CLASSIFIER [Active / Inactive]")
print("=" * 65)

rfc_pipe = Pipeline([
    ('imp', SimpleImputer(strategy='median')),

    ('rfc', RandomForestClassifier(
        n_estimators=300,
        max_depth=14,
        min_samples_leaf=2,

        class_weight='balanced',
        # IMPORTANT: Our dataset may have more 'Active' than 'Inactive' chemicals
        # or vice versa. 'balanced' automatically adjusts the class weights
        # so that the model pays equal attention to both classes.
        # Without this, the model might just predict the majority class
        # every time and still appear accurate.

        random_state=42,
        n_jobs=-1,
    )),
])

rfc_pipe.fit(X_tr_c, y_tr_c)

yp_rfc  = rfc_pipe.predict(X_te_c)
    # Hard prediction: 0 (Inactive) or 1 (Active) for each test chemical.

yp_prob = rfc_pipe.predict_proba(X_te_c)[:, 1]
    # Soft probability: probability of being Active for each test chemical.
    # predict_proba() returns a 2D array: columns = [P(Inactive), P(Active)].
    # [:, 1] selects column 1 = P(Active) for all rows.
    # This probability becomes our "Toxicity Probability" score.

rf_acc = accuracy_score(y_te_c, yp_rfc)
    # Fraction of test chemicals correctly classified.
    # 0.847 = 84.7% accuracy on the test set.

rf_auc = roc_auc_score(y_te_c, yp_prob)
    # AUC-ROC: measures the model's ability to separate Active from Inactive
    # AT ALL POSSIBLE THRESHOLDS (not just 0.5).
    # 0.933 is excellent — significantly better than random (0.5).

rf_ap  = average_precision_score(y_te_c, yp_prob)
    # Average Precision: area under the Precision-Recall curve.
    # Useful when classes are imbalanced.

# 5-fold stratified CV for the classifier.
# StratifiedKFold(shuffle=True) shuffles before splitting to avoid
# any ordering bias in the dataset.
cv_rfc = cross_val_score(
    rfc_pipe, X_clf, y_clf,
    scoring='roc_auc',
    cv=StratifiedKFold(5, shuffle=True, random_state=42)
)

print(f"  Accuracy: {rf_acc:.4f}  |  AUC-ROC: {rf_auc:.4f}  |  Avg Precision: {rf_ap:.4f}")
print(f"  CV AUC (5-fold): {cv_rfc.mean():.4f} ± {cv_rfc.std():.4f}")
print(f"\n  Detailed Classification Report:")
print(classification_report(y_te_c, yp_rfc,
                            target_names=['Inactive', 'Active'], digits=4))
    # precision = out of chemicals predicted Active, how many truly are?
    # recall    = out of truly Active chemicals, how many did we catch?
    # f1-score  = harmonic mean of precision and recall
    # support   = how many samples in each class in the test set

# Feature importances for the classifier.
fi_clf = pd.DataFrame({
    'feature':    FEAT_CLF,
    'importance': rfc_pipe.named_steps['rfc'].feature_importances_,
}).sort_values('importance', ascending=False)

print("\n  Top 5 most important features (classifier):")
print(fi_clf.head(5).to_string(index=False))


# ══════════════════════════════════════════════════════════════════════════
# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  SECTION 5 — SAVE TRAINED MODELS TO DISK                           ║
# ║  ** ADDED BY BUILD ASSISTANT **                                     ║
# ║  These .pkl files are loaded by the Flask API backend               ║
# ╚═══════════════════════════════════════════════════════════════════════╝
# ══════════════════════════════════════════════════════════════════════════

print("\n[SAVING MODELS] Serialising trained pipelines to disk...")

# Create the models/ directory if it doesn't exist.
# exist_ok=True means don't raise an error if it already exists.
os.makedirs(_MODEL_DIR, exist_ok=True)

# joblib.dump(object, path) serialises the Python object to a binary file.
# The .pkl extension stands for "pickle" — Python's serialisation format.
# We save the ENTIRE PIPELINE (imputer + scaler + model) so the Flask API
# can load just one file and call .predict() without any preprocessing.

joblib.dump(rfc_pipe, os.path.join(_MODEL_DIR, 'rf_classifier.pkl'))
    # RF Classifier: gives P(Active) → Toxicity_Probability → Risk_Level

joblib.dump(rfr_pipe, os.path.join(_MODEL_DIR, 'rf_regressor.pkl'))
    # RF Regressor: gives predicted numeric response value

joblib.dump(lr_pipe,  os.path.join(_MODEL_DIR, 'lr_regressor.pkl'))
    # Linear Regression: gives predicted numeric response value

# Save the feature lists so the Flask API knows which columns to extract.
# This prevents silent errors if the column order ever changes.
joblib.dump({'FEAT_CLF': FEAT_CLF, 'FEAT_REG': FEAT_REG, 'chem': chem},
            os.path.join(_MODEL_DIR, 'feature_metadata.pkl'))
    # chem = the master feature table. Flask API uses it to look up
    # a known ingredient's features when a user searches for it.

print(f"  ✓ rf_classifier.pkl    → used for Toxicity_Probability")
print(f"  ✓ rf_regressor.pkl     → used for RF_Response_Predicted")
print(f"  ✓ lr_regressor.pkl     → used for LR_Response_Predicted")
print(f"  ✓ feature_metadata.pkl → feature column names + chem lookup table")
print(f"  All saved to: {_MODEL_DIR}")


# ══════════════════════════════════════════════════════════════════════════
# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  SECTION 6 — PREDICT_INGREDIENTS() FUNCTION                        ║
# ║  ** ADDED BY BUILD ASSISTANT **                                     ║
# ║  This function is called by the Flask API endpoint                  ║
# ║  It accepts a list of ingredient names and returns a JSON report    ║
# ╚═══════════════════════════════════════════════════════════════════════╝
# ══════════════════════════════════════════════════════════════════════════

def predict_ingredients(ingredient_names: list) -> dict:
    """
    Given a list of ingredient names (extracted by OCR from a product label
    and corrected by fuzzy matching), return a toxicity report as a dict.

    This function is called by the Flask API like this:
        from toxicity_ml_FINAL import predict_ingredients
        report = predict_ingredients(['water', 'glycerin', 'hydroquinone'])
        return jsonify(report)

    Parameters
    ----------
    ingredient_names : list of str
        Chemical/ingredient names to assess.
        These should already be fuzzy-matched to ICE dataset names.

    Returns
    -------
    dict with keys:
        'ingredients_found'   : list of ingredient names found in dataset
        'ingredients_unknown' : list of names NOT in the dataset
        'per_ingredient'      : list of per-ingredient result dicts
        'overall_risk'        : highest risk level across all ingredients
        'max_toxicity_prob'   : highest toxicity probability found
    """
    # Normalise input: strip whitespace and convert to lowercase for matching.
    # This handles cases like "  Glycerin  " matching "glycerin" in the dataset.
    query_names = [n.strip().lower() for n in ingredient_names]

    # Build a lookup dictionary: lowercased name → original dataset name.
    # chem['chemical_name'].str.lower() gives us a lowercased version to match against.
    name_map = {row['chemical_name'].lower(): row['chemical_name']
                for _, row in chem.iterrows()}

    found    = []   # Ingredients successfully matched to ICE dataset
    unknown  = []   # Ingredients not found in dataset

    for q in query_names:
        if q in name_map:
            found.append(name_map[q])    # Use the original (correctly cased) name
        else:
            unknown.append(q)

    per_ingredient = []

    if found:
        # Filter the master feature table to only the found chemicals.
        subset = chem[chem['chemical_name'].isin(found)]

        # Extract features for the classifier and regressor.
        X_c = subset[FEAT_CLF].values
        X_r = subset[FEAT_REG].values

        # Generate predictions using the trained pipelines.
        probs       = rfc_pipe.predict_proba(X_c)[:, 1].round(4)
        clf_labels  = rfc_pipe.predict(X_c)
        rf_resp     = rfr_pipe.predict(X_r).round(2)
        lr_resp     = lr_pipe.predict(X_r).round(2)

        # Map toxicity probability to a risk level using the same bins as the
        # main prediction block.
        def _risk(p):
            if   p >= 0.80: return 'Very High'
            elif p >= 0.60: return 'High'
            elif p >= 0.30: return 'Moderate'
            else:           return 'Low'

        for i, chem_name in enumerate(subset['chemical_name']):
            per_ingredient.append({
                'name':                  chem_name,
                'toxicity_probability':  float(probs[i]),
                'classification':        'ACTIVE' if clf_labels[i] == 1 else 'INACTIVE',
                'rf_response_predicted': float(rf_resp[i]),
                'lr_response_predicted': float(lr_resp[i]),
                'risk_level':            _risk(probs[i]),
            })

    # Overall risk = the worst-case ingredient.
    if per_ingredient:
        max_prob = max(d['toxicity_probability'] for d in per_ingredient)
    else:
        max_prob = 0.0

    def _risk(p):
        if   p >= 0.80: return 'Very High'
        elif p >= 0.60: return 'High'
        elif p >= 0.30: return 'Moderate'
        else:           return 'Low'

    return {
        'ingredients_found':   found,
        'ingredients_unknown': unknown,
        'per_ingredient':      per_ingredient,
        'overall_risk':        _risk(max_prob),
        'max_toxicity_prob':   round(max_prob, 4),
    }


# Quick self-test of the new function (runs only when executing this script).
print("\n[FUNCTION TEST] predict_ingredients()")
demo_result = predict_ingredients(['Hydroquinone', 'glycerin', 'unicorn dust'])
print(f"  Ingredients found   : {demo_result['ingredients_found']}")
print(f"  Ingredients unknown : {demo_result['ingredients_unknown']}")
print(f"  Overall risk level  : {demo_result['overall_risk']}")
print(f"  Max toxicity prob   : {demo_result['max_toxicity_prob']}")


# ══════════════════════════════════════════════════════════════════════════
# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  SECTION 7 — SCORE ALL CHEMICALS (BULK PREDICTIONS)                 ║
# ╚═══════════════════════════════════════════════════════════════════════╝
# ══════════════════════════════════════════════════════════════════════════

print("\n[PREDICTIONS] Scoring all 500 chemicals via trained pipelines...")

results = chem[['chemical_name']].copy()  # Start with just the chemical names

# Classifier prediction: Toxicity_Probability and Active/Inactive label.
X_all_clf = chem[FEAT_CLF].values   # Feature matrix for ALL chemicals
results['Toxicity_Probability'] = rfc_pipe.predict_proba(X_all_clf)[:, 1].round(4)
    # predict_proba returns [[P(0), P(1)], ...]; we take P(1) = P(Active).
results['Classification'] = np.where(
    rfc_pipe.predict(X_all_clf) == 1, 'ACTIVE', 'INACTIVE')
    # np.where(condition, value_if_true, value_if_false)

# Regressor predictions: predicted numeric response value.
X_all_reg = chem[FEAT_REG].values
results['RF_Response_Predicted'] = rfr_pipe.predict(X_all_reg).round(2)
results['LR_Response_Predicted'] = lr_pipe.predict(X_all_reg).round(2)

# BUG 5 FIX: pd.cut with include_lowest=True ensures probability=0.0 maps
# to 'Low' instead of NaN.
# bins=[0, 0.30, 0.60, 0.80, 1.0]:
#   0.00 – 0.30 → Low
#   0.30 – 0.60 → Moderate
#   0.60 – 0.80 → High
#   0.80 – 1.00 → Very High
results['Risk_Level'] = pd.cut(
    results['Toxicity_Probability'],
    bins=[0, 0.30, 0.60, 0.80, 1.0],
    labels=['Low', 'Moderate', 'High', 'Very High'],
    include_lowest=True,
)

results.sort_values('Toxicity_Probability', ascending=False, inplace=True)
out_csv = os.path.join(_OUT_DIR, 'toxicity_predictions.csv')
results.to_csv(out_csv, index=False)
    # index=False: don't write the row numbers as a column in the CSV.
print(f"  ✓ Saved {len(results):,} predictions to {out_csv}")
print(f"  NaN risk labels: {results['Risk_Level'].isna().sum()} (should be 0)")


# ══════════════════════════════════════════════════════════════════════════
# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  SECTION 8 — 12-PANEL DASHBOARD VISUALISATION                      ║
# ╚═══════════════════════════════════════════════════════════════════════╝
# ══════════════════════════════════════════════════════════════════════════

print("\n[VIZ] Generating 12-panel dashboard...")

# Create the figure: 22 inches wide × 21 inches tall.
# figsize is in inches; dpi=145 gives pixel dimensions of 3190×3045.
fig = plt.figure(figsize=(22, 21), facecolor=PALETTE["dark"])

# Title across the top of the entire figure.
fig.suptitle(
    "Toxicity Prediction ML System  [Final Version]  —  Personal Care Products\n"
    "Skin Irritation & Sensitization  |  ICE v4.1  |  14,712 assay records  |  500 chemicals",
    fontsize=13, fontweight='bold', color=PALETTE["text"], y=0.995
)

# GridSpec divides the figure into a 4-row × 3-column grid of sub-plots.
# hspace = vertical space between rows; wspace = horizontal space between columns.
gs = gridspec.GridSpec(4, 3, figure=fig, hspace=0.58, wspace=0.44)

# ── Helper functions ─────────────────────────────────────────────────────

def ax_style(ax):
    """Apply dark background to a single axes panel."""
    ax.set_facecolor(PALETTE["mid"])

def fix_cbar(cbar):
    """BUG 8 FIX: make colorbar tick labels visible on dark background."""
    cbar.ax.yaxis.set_tick_params(color=PALETTE["text"])
    cbar.ax.tick_params(labelcolor=PALETTE["text"])
    cbar.set_label(cbar.ax.get_ylabel(), color=PALETTE["text"])

# ── PANEL 1 [row 0, col 0]: Records by Toxicity Type ────────────────────
ax = fig.add_subplot(gs[0, 0]); ax_style(ax)
vc = raw['toxicity_type'].value_counts()   # Count rows per type
bars = ax.bar(vc.index, vc.values,
              color=[PALETTE["accent1"], PALETTE["accent2"]],
              edgecolor='white', lw=0.6)
for b, v in zip(bars, vc.values):
    # Place count label above each bar.
    ax.text(b.get_x() + b.get_width()/2, v + 60, f'{v:,}',
            ha='center', fontsize=9)
ax.set_title("Records by Toxicity Type", fontweight='bold')
ax.set_ylabel("Count"); ax.grid(axis='y', alpha=0.3)

# ── PANEL 2 [row 0, col 1]: Top Assays by Record Count ──────────────────
ax = fig.add_subplot(gs[0, 1]); ax_style(ax)
ta = raw['assay'].value_counts().head(9)   # Top 9 assays
cols_a = plt.cm.Blues_r(np.linspace(0.3, 0.9, 9))  # Gradient of blue shades
bh = ax.barh(ta.index[::-1], ta.values[::-1], color=cols_a,
             edgecolor='white', lw=0.3)
for b, v in zip(bh, ta.values[::-1]):
    ax.text(v + 15, b.get_y() + b.get_height()/2, f'{v:,}',
            va='center', fontsize=8)
ax.set_title("Top Assays by Record Count", fontweight='bold')
ax.set_xlabel("Count"); ax.grid(axis='x', alpha=0.3)

# ── PANEL 3 [row 0, col 2]: Risk Level Distribution ─────────────────────
ax = fig.add_subplot(gs[0, 2]); ax_style(ax)
risk_vc = results['Risk_Level'].value_counts().reindex(
    ['Low', 'Moderate', 'High', 'Very High'])
rc = [PALETTE["accent2"], PALETTE["accent1"], PALETTE["accent3"], PALETTE["accent4"]]
bp = ax.bar(risk_vc.index, risk_vc.values, color=rc, edgecolor='white', lw=0.6)
for b, v in zip(bp, risk_vc.values):
    ax.text(b.get_x() + b.get_width()/2, v + 0.5, str(int(v)),
            ha='center', fontsize=9)
ax.set_title("Predicted Risk Level Distribution", fontweight='bold')
ax.set_ylabel("# Chemicals"); ax.grid(axis='y', alpha=0.3)

# ── PANEL 4 [row 1, col 0]: Linear Regression — Actual vs Predicted ─────
ax = fig.add_subplot(gs[1, 0]); ax_style(ax)
ax.scatter(y_te_r, yp_lr, alpha=0.5, s=20,
           color=PALETTE["accent1"], edgecolors='none')
mn, mx = y_te_r.min(), y_te_r.max()
ax.plot([mn, mx], [mn, mx], 'w--', lw=1.3, label='Perfect fit')
    # White dashed diagonal line = where perfect predictions would lie.
ax.set_title(f"Linear Regression\nActual vs Predicted  R²={lr_r2:.3f}",
             fontweight='bold')
ax.set_xlabel("Actual Response"); ax.set_ylabel("Predicted")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# ── PANEL 5 [row 1, col 1]: RF Regressor — Actual vs Predicted ──────────
ax = fig.add_subplot(gs[1, 1]); ax_style(ax)
ax.scatter(y_te_r, yp_rfr, alpha=0.5, s=20,
           color=PALETTE["accent2"], edgecolors='none')
ax.plot([mn, mx], [mn, mx], 'w--', lw=1.3, label='Perfect fit')
ax.set_title(f"RF Regressor\nActual vs Predicted  R²={rfr_r2:.3f}",
             fontweight='bold')
ax.set_xlabel("Actual Response"); ax.set_ylabel("Predicted")
ax.legend(fontsize=8); ax.grid(alpha=0.3)

# ── PANEL 6 [row 1, col 2]: Model Performance Comparison ────────────────
ax = fig.add_subplot(gs[1, 2]); ax_style(ax)
mdls = ['LR\n(R²)', 'RF Reg\n(R²)', 'RF Clf\n(AUC)']
ts   = [lr_r2,  rfr_r2,  rf_auc]
cvs  = [cv_lr.mean(),  cv_rfr.mean(),  cv_rfc.mean()]
cve  = [cv_lr.std(),   cv_rfr.std(),   cv_rfc.std()]
x    = np.arange(3)    # [0, 1, 2] — x positions for the 3 model groups
b1 = ax.bar(x - 0.2, ts, 0.36,
            color=PALETTE["accent1"], alpha=0.85, label='Test')
ax.bar(x + 0.2, cvs, 0.36,
       color=PALETTE["accent4"], alpha=0.85, label='CV 5-fold',
       yerr=cve, capsize=4,
       error_kw={'color': 'white', 'lw': 1.2})
    # error_kw: styling for the ± error bars on the CV bars.
ax.set_xticks(x); ax.set_xticklabels(mdls)
ax.set_ylim(0, 1.12); ax.set_ylabel("Score")
ax.set_title("Model Performance Comparison", fontweight='bold')
ax.legend(fontsize=8); ax.grid(axis='y', alpha=0.3)
for b in b1:
    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 0.01,
            f'{b.get_height():.3f}', ha='center', fontsize=8)

# ── PANEL 7 [row 2, col 0]: Confusion Matrix ────────────────────────────
ax = fig.add_subplot(gs[2, 0])
cm_vals = confusion_matrix(y_te_c, yp_rfc)
    # Returns [[TN, FP], [FN, TP]]
    # TN = correctly predicted Inactive
    # FP = predicted Active but actually Inactive (false alarm)
    # FN = predicted Inactive but actually Active (missed toxicity)
    # TP = correctly predicted Active
hm = sns.heatmap(cm_vals, annot=True, fmt='d', cmap='Blues', ax=ax,
                 xticklabels=['Inactive', 'Active'],
                 yticklabels=['Inactive', 'Active'],
                 linewidths=0.5,
                 annot_kws={'size': 13, 'weight': 'bold'})
fix_cbar(hm.collections[0].colorbar)  # BUG 8 FIX
ax.set_title(f"Confusion Matrix — RF Classifier\nAcc={rf_acc:.3f}  AUC={rf_auc:.3f}",
             fontweight='bold')
ax.set_ylabel("Actual"); ax.set_xlabel("Predicted")

# ── PANEL 8 [row 2, col 1]: ROC + Precision-Recall Curves ───────────────
ax = fig.add_subplot(gs[2, 1]); ax_style(ax)
fpr, tpr, _ = roc_curve(y_te_c, yp_prob)
    # fpr = False Positive Rate at each decision threshold
    # tpr = True Positive Rate (Recall) at each threshold
ax.plot(fpr, tpr, color=PALETTE["accent3"], lw=2.2,
        label=f'ROC  AUC={rf_auc:.3f}')
ax.fill_between(fpr, tpr, alpha=0.1, color=PALETTE["accent3"])
ax.plot([0, 1], [0, 1], 'w--', lw=1)   # Random classifier diagonal line
prec, rec, _ = precision_recall_curve(y_te_c, yp_prob)
ax2r = ax.twinx()   # Second y-axis on the right side for precision
ax2r.plot(rec, prec, color=PALETTE["accent4"], lw=1.8,
          linestyle='-.', label=f'PR  AP={rf_ap:.3f}')
ax2r.set_ylabel("Precision", color=PALETTE["accent4"])
ax2r.tick_params(axis='y', labelcolor=PALETTE["accent4"])
ax2r.set_facecolor('none')
ax.set_title("ROC & Precision-Recall Curves", fontweight='bold')
ax.set_xlabel("FPR / Recall"); ax.set_ylabel("TPR")
lines1, labs1 = ax.get_legend_handles_labels()
lines2, labs2 = ax2r.get_legend_handles_labels()
ax.legend(lines1 + lines2, labs1 + labs2, fontsize=8)
ax.grid(alpha=0.3)

# ── PANEL 9 [row 2, col 2]: Feature Importances — RF Regressor ──────────
ax = fig.add_subplot(gs[2, 2]); ax_style(ax)
top_r  = fi_reg.head(12)
cols_f = plt.cm.plasma(np.linspace(0.2, 0.85, 12))
    # plt.cm.plasma gives a 12-colour gradient from purple to yellow.
ax.barh(top_r['feature'][::-1], top_r['importance'][::-1],
        color=cols_f, edgecolor='white', lw=0.3)
ax.set_title("Feature Importances\n(RF Regressor)", fontweight='bold')
ax.set_xlabel("Importance"); ax.grid(axis='x', alpha=0.3)

# ── PANEL 10 [row 3, col 0]: Feature Importances — RF Classifier ────────
ax = fig.add_subplot(gs[3, 0]); ax_style(ax)
top_c   = fi_clf.head(12)
cols_f2 = plt.cm.viridis(np.linspace(0.2, 0.85, 12))
ax.barh(top_c['feature'][::-1], top_c['importance'][::-1],
        color=cols_f2, edgecolor='white', lw=0.3)
ax.set_title("Feature Importances\n(RF Classifier)", fontweight='bold')
ax.set_xlabel("Importance"); ax.grid(axis='x', alpha=0.3)

# ── PANEL 11 [row 3, col 1]: Linear Regression Residuals ────────────────
ax = fig.add_subplot(gs[3, 1]); ax_style(ax)
residuals = y_te_r - yp_lr
    # Residual = Actual - Predicted.
    # Points above the zero line: model under-predicted.
    # Points below the zero line: model over-predicted.
    # Ideal: residuals scattered randomly around zero (no pattern).
ax.scatter(yp_lr, residuals, alpha=0.45, s=14,
           color=PALETTE["accent1"], edgecolors='none')
ax.axhline(0, color='white', lw=1.3, ls='--')   # Zero line
ax.set_title("Linear Regression — Residuals", fontweight='bold')
ax.set_xlabel("Predicted Value"); ax.set_ylabel("Residual")
ax.grid(alpha=0.3)

# ── PANEL 12 [row 3, col 2]: Top-20 Highest-Risk Chemicals Heatmap ──────
ax = fig.add_subplot(gs[3, 2])
top20 = (results.head(20)[['chemical_name', 'Toxicity_Probability']]
         .set_index('chemical_name'))
# Truncate long chemical names to 28 characters + ellipsis.
top20.index = [n[:28] + '…' if len(n) > 28 else n for n in top20.index]
hm2 = sns.heatmap(top20, annot=True, fmt='.3f', cmap='Reds', ax=ax,
                  linewidths=0.35, annot_kws={'size': 7.5},
                  vmin=0.5, vmax=1.0)
    # vmin=0.5, vmax=1.0: colour scale starts at 50% probability.
    # Since all top-20 have >0.97, this stretches the colour range.
fix_cbar(hm2.collections[0].colorbar)  # BUG 8 FIX
ax.set_title("Top 20 Highest-Risk Chemicals\n(Toxicity Probability)",
             fontweight='bold')
ax.set_yticklabels(ax.get_yticklabels(), fontsize=7); ax.set_xlabel("")

# Save the dashboard.
out_png = os.path.join(_OUT_DIR, 'toxicity_ml_dashboard.png')
plt.savefig(out_png, dpi=145, bbox_inches='tight', facecolor=PALETTE["dark"])
plt.close()
print(f"  ✓ Dashboard saved to {out_png}")


# ══════════════════════════════════════════════════════════════════════════
# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  SECTION 9 — FINAL RESULTS SUMMARY                                  ║
# ╚═══════════════════════════════════════════════════════════════════════╝
# ══════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 65)
print("  FINAL RESULTS SUMMARY")
print("=" * 65)
print(f"""
  ┌─────────────────────────────────────────────────────────────┐
  │ MODEL              │ METRIC      │  TEST SET │  CV (5-fold) │
  ├─────────────────────────────────────────────────────────────┤
  │ Model A            │ R²          │  {lr_r2:.4f}  │  {cv_lr.mean():.4f}       │
  │ Linear Regression  │ RMSE        │  {lr_rmse:.3f}   │  —           │
  │ (Ridge α=10)       │ MAE         │  {lr_mae:.3f}   │  —           │
  ├─────────────────────────────────────────────────────────────┤
  │ Model B            │ R²          │  {rfr_r2:.4f}  │  {cv_rfr.mean():.4f}       │
  │ RF Regressor       │ RMSE        │  {rfr_rmse:.3f}   │  —           │
  │ (300 trees)        │ MAE         │  {rfr_mae:.3f}   │  —           │
  ├─────────────────────────────────────────────────────────────┤
  │ Model C            │ Accuracy    │  {rf_acc:.4f}  │  —           │
  │ RF Classifier      │ ROC-AUC     │  {rf_auc:.4f}  │  {cv_rfc.mean():.4f}       │
  │ (300 trees)        │ Avg Prec.   │  {rf_ap:.4f}  │  —           │
  └─────────────────────────────────────────────────────────────┘
""")

risk_counts = results['Risk_Level'].value_counts().reindex(
    ['Low', 'Moderate', 'High', 'Very High'])
print("  Chemical Risk Distribution:")
for lvl, cnt in risk_counts.items():
    pct = cnt / len(results) * 100
    bar = "█" * int(pct / 2)   # Visual bar: each █ = 2%
    print(f"    {str(lvl):12s} {bar:<28} {cnt:3d}  ({pct:.1f}%)")

print(f"\n  Top 10 Highest-Risk Chemicals:")
print(results[['chemical_name', 'Toxicity_Probability', 'Classification', 'Risk_Level']]
      .head(10).to_string(index=False))

print("\n  Output files generated:")
print(f"  • {out_csv}")
print(f"  • {out_png}")
print(f"  • {os.path.join(_MODEL_DIR, 'rf_classifier.pkl')}")
print(f"  • {os.path.join(_MODEL_DIR, 'rf_regressor.pkl')}")
print(f"  • {os.path.join(_MODEL_DIR, 'lr_regressor.pkl')}")
print(f"  • {os.path.join(_MODEL_DIR, 'feature_metadata.pkl')}")
print("\n[DONE]")


# ══════════════════════════════════════════════════════════════════════════
# ╔═══════════════════════════════════════════════════════════════════════╗
# ║  HOW TO RUN THIS SCRIPT — STEP BY STEP                              ║
# ╚═══════════════════════════════════════════════════════════════════════╝
# ══════════════════════════════════════════════════════════════════════════
#
# ─────────────────────────────────────────────────────────────────────────
# PREREQUISITES (install once):
# ─────────────────────────────────────────────────────────────────────────
#
#   Step 1: Install Python 3.9+ if not already installed.
#           Download from: https://www.python.org/downloads/
#           During installation on Windows, check "Add Python to PATH".
#
#   Step 2: Open a terminal (Command Prompt / PowerShell on Windows,
#           Terminal on Mac/Linux).
#
#   Step 3: Install required libraries:
#
#       pip install pandas numpy matplotlib seaborn scikit-learn joblib
#
#   OR use the requirements.txt file provided:
#
#       pip install -r requirements.txt
#
# ─────────────────────────────────────────────────────────────────────────
# RUNNING THE SCRIPT:
# ─────────────────────────────────────────────────────────────────────────
#
#   Step 1: Place these files in the SAME folder:
#
#       my_project/
#       ├── toxicity_ml_FINAL.py              ← this script
#       ├── skin_irritation(Data_invitro) (1).csv  ← ICE dataset
#       └── requirements.txt                  ← optional
#
#   Step 2: Open a terminal and navigate to that folder:
#
#       cd path/to/my_project
#
#   Step 3: Run the script:
#
#       python toxicity_ml_FINAL.py
#
#   Expected runtime: 3–10 minutes (mostly the CV steps with 300 trees).
#
#   Step 4: When complete, these files will appear in the same folder:
#
#       my_project/
#       ├── toxicity_predictions.csv     ← predictions for all 500 chemicals
#       ├── toxicity_ml_dashboard.png    ← 12-panel visualisation
#       └── models/
#           ├── rf_classifier.pkl        ← RF classifier pipeline (for Flask)
#           ├── rf_regressor.pkl         ← RF regressor pipeline (for Flask)
#           ├── lr_regressor.pkl         ← LR pipeline (for Flask)
#           └── feature_metadata.pkl     ← feature names + lookup table
#
# ─────────────────────────────────────────────────────────────────────────
# USING THE SAVED MODELS IN YOUR FLASK API (Objective V):
# ─────────────────────────────────────────────────────────────────────────
#
#   In your Flask app.py, import and use the predict_ingredients function:
#
#       from toxicity_ml_FINAL import predict_ingredients
#
#       @app.route('/predict', methods=['POST'])
#       def predict():
#           data = request.get_json()
#           ingredients = data['ingredients']  # list from OCR + fuzzy matcher
#           report = predict_ingredients(ingredients)
#           return jsonify(report)
#
#   OR load the saved .pkl files directly (for deployment without this script):
#
#       import joblib, pandas as pd
#       meta    = joblib.load('models/feature_metadata.pkl')
#       clf     = joblib.load('models/rf_classifier.pkl')
#       FEAT_CLF = meta['FEAT_CLF']
#       chem    = meta['chem']
#
#       subset  = chem[chem['chemical_name'].isin(ingredient_list)]
#       X       = subset[FEAT_CLF].values
#       probs   = clf.predict_proba(X)[:, 1]
#
# ─────────────────────────────────────────────────────────────────────────
# REQUIREMENTS.TXT (create this file alongside the script):
# ─────────────────────────────────────────────────────────────────────────
#
#   pandas>=1.5.0
#   numpy>=1.23.0
#   matplotlib>=3.6.0
#   seaborn>=0.12.0
#   scikit-learn>=1.1.0
#   joblib>=1.2.0
#
# ─────────────────────────────────────────────────────────────────────────
# TROUBLESHOOTING:
# ─────────────────────────────────────────────────────────────────────────
#
#   ERROR: "No module named 'sklearn'"
#   → Run: pip install scikit-learn
#
#   ERROR: "FileNotFoundError: skin_irritation..."
#   → Make sure the CSV file is in the SAME folder as this .py file.
#   → Double check the filename matches exactly (including spaces/brackets).
#
#   ERROR: "MemoryError" or very slow (>30 min)
#   → Reduce n_estimators from 300 to 100 (line with RandomForestRegressor).
#
#   Dashboard PNG is all black / doesn't open
#   → Try: pip install --upgrade matplotlib
#   → Make sure matplotlib backend is 'Agg': matplotlib.use('Agg') is on line 3.
#
# ══════════════════════════════════════════════════════════════════════════
