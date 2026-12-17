"""
Turkish Music Emotion Classifier - Programming for Data Science term project.

A Streamlit app that walks through a complete classification workflow on the
UCI "Turkish Music Emotion" dataset:
overview -> visualization -> pre-processing -> feature importance -> model -> prediction.

Run locally:  streamlit run app.py

Sources for adapted code patterns (see References in README.md):
- Leakage-free Pipeline pattern: course project instructions (Tab 5 example) and the scikit-learn
  user guide on Pipelines (https://scikit-learn.org/stable/modules/compose.html).
- Top-k selection with SelectFromModel(max_features=k, threshold=-np.inf): scikit-learn docs
  (https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.SelectFromModel.html).
- RFE: https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.RFE.html
- Session-state callbacks for the "load a random song" button: Streamlit docs
  (https://docs.streamlit.io/develop/api-reference/caching-and-state/st.session_state).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from scipy.stats import chi2_contingency, spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectFromModel
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.2
N_FOLDS = 5
TARGET = "Class"
DATA_PATH = Path(__file__).parent / "data" / "turkish_music_emotion.csv"
# Fallback if the CSV is missing: the official UCI download (a zip that contains "Acoustic Features.csv")
DATA_ZIP_URL = "https://archive.ics.uci.edu/static/public/862/turkish+music+emotion.zip"
UCI_PAGE = "https://archive.ics.uci.edu/dataset/862/turkish+music+emotion"
DOI = "https://doi.org/10.24432/C5JG93"

CLASS_ORDER = ["happy", "relax", "sad", "angry"]
PALETTE = {"happy": "#E8A202", "relax": "#2E9E5B", "sad": "#3B6FB6", "angry": "#D1453B"}
EMOJI = {"happy": "😄", "relax": "😌", "sad": "😢", "angry": "😠"}

# Default variables for the charts in Tab 2 (they have a hand-written interpretation)
HIST_DEFAULT = "Zero-crossingrate_Mean"
BOX_DEFAULT = "Eventdensity_Mean"
SCATTER_X_DEFAULT = "Zero-crossingrate_Mean"
SCATTER_Y_DEFAULT = "HarmonicChangeDetectionFunction_Std"
N_MAIN_INPUTS = 10  # number of most important features shown first in the prediction form

# Fixed, domain-based tempo bins (classical tempo markings, in BPM). The edges come from music
# theory, not from the data, so the binning cannot leak information from the test set.
TEMPO_COL = "Tempo_Mean"
TEMPO_BINS = [0, 76, 108, 120, 168, np.inf]
TEMPO_LABELS = ["Slow (<76)", "Andante (76-108)", "Moderato (108-120)", "Allegro (120-168)", "Presto (≥168)"]

st.set_page_config(page_title="Turkish Music Emotion Classifier", page_icon="🎵", layout="wide")
sns.set_theme(style="whitegrid", font_scale=0.9)


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
@st.cache_data
def load_raw_data() -> pd.DataFrame:
    """Load the dataset from data/; if the file is missing, download the official zip from UCI."""
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
    else:
        import io
        import urllib.request
        import zipfile

        with urllib.request.urlopen(DATA_ZIP_URL, timeout=30) as resp:
            archive = zipfile.ZipFile(io.BytesIO(resp.read()))
        csv_name = [n for n in archive.namelist() if n.lower().endswith(".csv")][0]
        df = pd.read_csv(archive.open(csv_name))
    # Column names in the original file start with "_" (e.g. "_Tempo_Mean"); strip it for readability.
    df.columns = [c.strip().lstrip("_") for c in df.columns]
    df[TARGET] = df[TARGET].astype(str).str.strip().str.lower()
    return df


def feature_columns(df: pd.DataFrame) -> list:
    return [c for c in df.columns if c != TARGET]


# --------------------------------------------------------------------------
# Modelling helpers (everything that learns from data is fitted on TRAINING data only)
# --------------------------------------------------------------------------
@st.cache_data
def split_data(df: pd.DataFrame):
    """One stratified train/test split, shared by Tab 4, 5 and 6."""
    X = df[feature_columns(df)]
    y = df[TARGET]
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)


def cv_splitter():
    return StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def make_model(model_name: str = "Random Forest", n_neighbors: int = 5) -> Pipeline:
    if model_name == "kNN":
        # kNN is distance-based -> standardise. The scaler is a pipeline step, so it is fitted on
        # the training data only and re-used unchanged for test data and user input.
        return Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", KNeighborsClassifier(n_neighbors=n_neighbors)),
        ])
    # Random Forest: no scaler needed (tree splits are not affected by the scale of a feature)
    return Pipeline([
        ("classifier", RandomForestClassifier(n_estimators=500, random_state=RANDOM_STATE, n_jobs=-1)),
    ])


@st.cache_data
def rf_importance(X_train: pd.DataFrame, y_train: pd.Series) -> pd.Series:
    """Random Forest importances (mean decrease in impurity), fitted on the training set."""
    rf = RandomForestClassifier(n_estimators=500, random_state=RANDOM_STATE, n_jobs=-1)
    rf.fit(X_train, y_train)
    return pd.Series(rf.feature_importances_, index=X_train.columns).sort_values(ascending=False)


@st.cache_data
def rfe_ranking(X_train: pd.DataFrame, y_train: pd.Series) -> pd.Series:
    """RFE with a Random Forest: drop the weakest feature, refit, repeat -> full ranking (1 = best)."""
    rfe = RFE(RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
              n_features_to_select=1, step=1)
    rfe.fit(X_train, y_train)
    return pd.Series(rfe.ranking_, index=X_train.columns).sort_values()


@st.cache_data
def k_selection_curve(X_train: pd.DataFrame, y_train: pd.Series, ks: tuple) -> pd.DataFrame:
    """CV accuracy on the training set when only the top-k Random Forest features are used.

    The selector sits INSIDE the pipeline, so in every fold the ranking is learned from that
    fold's training part only and the validation part never influences it.
    """
    rows = []
    for k in ks:
        pipe = Pipeline([
            ("select", SelectFromModel(
                RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1),
                max_features=k, threshold=-np.inf)),
            ("classifier", RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)),
        ])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv_splitter(), scoring="accuracy")
        rows.append({"k (top features)": k, "CV accuracy (mean)": scores.mean(), "CV accuracy (std)": scores.std()})
    return pd.DataFrame(rows)


@st.cache_data
def compare_models_cv(X_train: pd.DataFrame, y_train: pd.Series):
    """kNN (k tuned by grid search) vs. Random Forest, both with 5-fold CV on the training set only."""
    knn_search = GridSearchCV(make_model("kNN"), {"classifier__n_neighbors": list(range(1, 32, 2))},
                              cv=cv_splitter(), scoring="accuracy")
    knn_search.fit(X_train, y_train)
    best_k = knn_search.best_params_["classifier__n_neighbors"]
    rf_scores = cross_val_score(make_model("Random Forest"), X_train, y_train, cv=cv_splitter(), scoring="accuracy")
    table = pd.DataFrame([
        {"Model": f"kNN (standardised, best k = {best_k})", "CV accuracy (mean)": knn_search.best_score_,
         "CV accuracy (std)": knn_search.cv_results_["std_test_score"][knn_search.best_index_]},
        {"Model": "Random Forest (500 trees)", "CV accuracy (mean)": rf_scores.mean(),
         "CV accuracy (std)": rf_scores.std()},
    ])
    return table, best_k


@st.cache_resource
def train_final_model(X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
    model = make_model("Random Forest")
    model.fit(X_train, y_train)  # learns from the training set only
    return model


@st.cache_data
def topk_test_accuracy(X_train, y_train, X_test, y_test, features: tuple) -> float:
    """Test accuracy of the same Random Forest trained on a subset of features (for comparison only)."""
    m = make_model("Random Forest").fit(X_train[list(features)], y_train)
    return accuracy_score(y_test, m.predict(X_test[list(features)]))


# --------------------------------------------------------------------------
# Plot / text helpers
# --------------------------------------------------------------------------
def show_fig(fig):
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


def class_medians(df: pd.DataFrame, feat: str) -> pd.Series:
    return df.groupby(TARGET)[feat].median().reindex(CLASS_ORDER)


def auto_explanation(df: pd.DataFrame, feat: str) -> str:
    """Data-driven explanation, used when the user selects a variable other than the default one."""
    med = class_medians(df, feat)
    hi, lo = med.idxmax(), med.idxmin()
    skew = df[feat].skew()
    q1, q3 = df[feat].quantile([0.25, 0.75])
    iqr = q3 - q1
    n_out = int(((df[feat] < q1 - 1.5 * iqr) | (df[feat] > q3 + 1.5 * iqr)).sum())
    spread = (med.max() - med.min()) / (df[feat].std() + 1e-12)
    if spread > 1:
        sep = "The class medians are more than one standard deviation apart, so this variable separates the emotions well."
    elif spread > 0.4:
        sep = "The class medians differ moderately: the variable helps, but the classes still overlap."
    else:
        sep = "The class medians are close together, so on its own this variable separates the emotions only weakly."
    shape = ("right-skewed (long tail of high values)" if skew > 0.75 else
             "left-skewed (long tail of low values)" if skew < -0.75 else "roughly symmetric")
    return (f"**{feat}** is highest for **{hi}** songs (median {med[hi]:.4g}) and lowest for **{lo}** songs "
            f"(median {med[lo]:.4g}). {sep} The distribution is {shape} (skewness {skew:.2f}), and "
            f"{n_out} of {len(df)} songs are outliers by the 1.5×IQR rule. "
            "*(This text is generated from the data for the variable you selected.)*")


def fmt_medians(df: pd.DataFrame, feat: str, digits: str = ".3g") -> str:
    med = class_medians(df, feat)
    return ", ".join(f"{c} {med[c]:{digits}}" for c in CLASS_ORDER)


# --------------------------------------------------------------------------
# Shared data & model (computed once, cached)
# --------------------------------------------------------------------------
with st.spinner("Loading data and training the models (first start takes ~30 seconds, then it is cached)…"):
    raw = load_raw_data()
    # Exact duplicate rows are removed before anything else (reason: see Tab 3.1).
    # This step does not learn anything from the data, so it is safe to do before the split.
    df = raw.drop_duplicates().reset_index(drop=True)
    FEATURES = feature_columns(df)
    X_train, X_test, y_train, y_test = split_data(df)

    model = train_final_model(X_train, y_train)
    y_pred_test = model.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred_test)
    error_rate = 1 - test_acc

    importances = rf_importance(X_train, y_train)
    rfe_rank = rfe_ranking(X_train, y_train)
    K_CANDIDATES = (5, 10, 15, 20, 30, len(FEATURES))
    k_curve = k_selection_curve(X_train, y_train, K_CANDIDATES)
    model_cmp, best_knn_k = compare_models_cv(X_train, y_train)
    rf_cv_mean = float(model_cmp.iloc[1]["CV accuracy (mean)"])
    rf_cv_std = float(model_cmp.iloc[1]["CV accuracy (std)"])
    knn_cv_mean = float(model_cmp.iloc[0]["CV accuracy (mean)"])

# --------------------------------------------------------------------------
# Sidebar: model performance is visible on every tab
# --------------------------------------------------------------------------
with st.sidebar:
    st.header("🎵 Model performance")
    st.metric("Test accuracy", f"{test_acc:.1%}")
    st.metric("Test error rate (1 − accuracy)", f"{error_rate:.1%}")
    st.caption(
        f"Random Forest (500 trees, all {len(FEATURES)} features), trained on {len(X_train)} songs and "
        f"evaluated on {len(X_test)} held-out test songs. "
        f"5-fold cross-validation on the training set: {rf_cv_mean:.1%} ± {rf_cv_std:.1%}. "
        "Random guessing would give 25%."
    )
    st.divider()
    st.markdown(f"**Dataset:** [Turkish Music Emotion (UCI)]({UCI_PAGE})")
    st.markdown(f"**Songs used:** {len(df)} (after removing {len(raw) - len(df)} duplicates)")
    st.markdown("**Target:** `Class` – happy / relax / sad / angry")

st.title("🎵 Which emotion does this Turkish song carry?")
st.caption("Music emotion recognition from 50 acoustic features of Turkish songs – a classification app.")

tabs = st.tabs([
    "1 · Data Overview", "2 · Visualization", "3 · Pre-processing",
    "4 · Feature Importance", "5 · Model", "6 · Make a Prediction",
])

# ==========================================================================
# Tab 1 - Data Overview
# ==========================================================================
with tabs[0]:
    st.header("Data Overview")
    left, right = st.columns([3, 2])
    with left:
        st.subheader("The problem and why it matters today")
        st.markdown(
            """
Most music today is consumed on streaming platforms, and a large part of listening happens through
**mood-based playlists** ("chill", "sad songs", "workout", "focus"). Labelling millions of tracks with an emotion
by hand does not scale, so platforms need models that recognise the emotion of a song **from the audio itself**.

Most music emotion recognition research uses Western, English-language music. Turkish music has its own
scales (makam), rhythms and instruments, so models built on Western data do not necessarily transfer. This app asks:

> **Can we tell whether a Turkish song sounds _happy_, _relaxing_, _sad_ or _angry_ from its acoustic features?**

**Who could benefit:** local streaming services and radio/TV editors (automatic mood tagging and playlists),
music therapists (finding calming or uplifting pieces), film, game and advertising producers who search music by
mood, and recommendation systems that adapt to the listener's mood.
"""
        )
    with right:
        st.subheader("Dataset")
        st.markdown(
            f"""
- **Name:** Turkish Music Emotion
- **Source:** UCI Machine Learning Repository – [{UCI_PAGE}]({UCI_PAGE})
- **Creator:** Mehmet Bilal Er (Harran University), donated to UCI in 2023
- **Citation:** Er, M. (2019). *Turkish Music Emotion* [Dataset]. UCI Machine Learning Repository. [{DOI}]({DOI})
- **Licence:** CC BY 4.0
- **Related paper:** Er, M. B. & Aydilek, I. B. (2019). *Music Emotion Recognition by Using Chroma Spectrogram
  and Deep Visual Features.* International Journal of Computational Intelligence Systems.
"""
        )
        st.info(
            "**One row = one song.** Verbal and instrumental pieces from different genres of Turkish music were "
            "selected (100 per emotion), and a 30-second excerpt of each was analysed with the MIR Toolbox. "
            "A row holds the 50 acoustic features of that excerpt and its emotion label. "
            "The data contains no personal information."
        )

    st.subheader("Target and predictive variables")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            f"""
**Target variable:** `Class` – the emotion of the song (4 categories: happy, relax, sad, angry).

**Predictive variables:** the other **{len(FEATURES)} numeric acoustic features**:
- **Dynamics / energy:** RMS energy, low-energy rate
- **Rhythm:** tempo, fluctuation, event density (note onsets per second), pulse clarity, attack time
- **Timbre:** 13 MFCCs, roughness, zero-crossing rate, brightness, roll-off,
  spectral centroid / spread / skewness / kurtosis / flatness / entropy
- **Tonality / harmony:** 12 chromagram bins (one per pitch class C … B) and the
  harmonic change detection function (HCDF), which measures how much the harmony changes over time

There are no categorical predictors: every feature is a continuous measurement of the audio signal.
No predictor is derived from the label, so the task is not trivial.
"""
        )
    with c2:
        counts = raw[TARGET].value_counts().reindex(CLASS_ORDER)
        counts_clean = df[TARGET].value_counts().reindex(CLASS_ORDER)
        fig, ax = plt.subplots(figsize=(5, 3.2))
        ax.bar(counts_clean.index, counts_clean.values, color=[PALETTE[c] for c in counts_clean.index])
        for i, v in enumerate(counts_clean.values):
            ax.text(i, v + 1, str(v), ha="center")
        ax.set_title("Class distribution of the target (after removing duplicates)")
        ax.set_xlabel("Emotion")
        ax.set_ylabel("Number of songs")
        ax.set_ylim(0, counts_clean.max() * 1.15)
        show_fig(fig)
        st.caption(
            f"The original file has exactly 100 songs per class. After removing {len(raw) - len(df)} duplicated rows "
            f"(Tab 3.1) every class still has {counts_clean.min()}–{counts_clean.max()} songs, so the classes are "
            "balanced: accuracy is a fair metric and no re-sampling is needed. Random guessing would be right 25% of the time."
        )

    st.subheader("Data preview")
    st.dataframe(raw.head(20))
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows (songs) in the file", raw.shape[0])
    m2.metric("Columns", raw.shape[1])
    m3.metric("Numeric predictors", len(FEATURES))
    m4.metric("Missing values", int(raw.isna().sum().sum()))

    c1, c2 = st.columns([1, 3])
    with c1:
        st.markdown("**Data types**")
        dtypes = raw.dtypes.astype(str).value_counts().rename_axis("dtype").reset_index(name="number of columns")
        st.dataframe(dtypes, hide_index=True)
        st.caption("`Class` is text (the label); all 50 predictors are floats.")
        with st.expander("Data type of every column"):
            st.dataframe(raw.dtypes.astype(str).rename("dtype"))
    with c2:
        st.markdown("**Summary statistics (`describe()`)**")
        st.dataframe(raw.describe().T.style.format("{:.4g}"))

# ==========================================================================
# Tab 2 - Visualization
# ==========================================================================
with tabs[1]:
    st.header("Data Visualization")
    st.write(
        "Three chart types: a histogram, a box plot comparing the four emotions and a scatter plot. "
        "The colours are the same in the whole app: "
        + ", ".join(f"{EMOJI[c]} **{c}**" for c in CLASS_ORDER) + ". "
        "You can choose other variables in the drop-down menus. The default variables have a hand-written "
        "interpretation; for other variables the explanation is generated from the data."
    )

    # ---------------- Histogram ----------------
    st.subheader("1. Histogram – distribution of a numeric variable")
    hist_feat = st.selectbox("Variable for the histogram", FEATURES, index=FEATURES.index(HIST_DEFAULT))
    c1, c2 = st.columns([3, 2])
    with c1:
        fig, ax = plt.subplots(figsize=(7, 3.8))
        sns.histplot(data=df, x=hist_feat, hue=TARGET, hue_order=CLASS_ORDER, palette=PALETTE, bins=30,
                     element="step", fill=False, linewidth=1.8, ax=ax)
        ax.set_title(f"Distribution of {hist_feat} by emotion")
        ax.set_xlabel(hist_feat)
        ax.set_ylabel("Number of songs")
        show_fig(fig)
    with c2:
        st.markdown("**What does the chart show?**")
        if hist_feat == HIST_DEFAULT:
            st.markdown(
                f"""
The **zero-crossing rate** counts how often the waveform crosses zero per second. It is high for bright, noisy and
percussive sounds (cymbals, hissing consonants, distorted guitars) and low for smooth, tonal sounds.

The distribution is **right-skewed** (skewness {df[hist_feat].skew():.2f}): most songs lie between about 400 and 1,300,
with a long tail up to about 3,100. That tail consists almost only of **happy** songs
(class medians: {fmt_medians(df, hist_feat, ".0f")}), while **relax** songs pile up at the low end.
Sad and angry songs overlap in the middle.

**For the classifier:** this feature is a strong "happy detector" but cannot separate sad from angry on its own.
Interestingly, angry songs are not brighter than happy ones; their intensity must come from other features (energy, harmony).
"""
            )
        else:
            st.markdown(auto_explanation(df, hist_feat))

    # ---------------- Box plot ----------------
    st.subheader("2. Box plot – a numeric variable across the four emotions")
    box_feat = st.selectbox("Variable for the box plot", FEATURES, index=FEATURES.index(BOX_DEFAULT))
    c1, c2 = st.columns([3, 2])
    with c1:
        fig, ax = plt.subplots(figsize=(7, 3.8))
        sns.boxplot(data=df, x=TARGET, y=box_feat, order=CLASS_ORDER, hue=TARGET, hue_order=CLASS_ORDER,
                    palette=PALETTE, legend=False, ax=ax)
        ax.set_title(f"{box_feat} for each emotion")
        ax.set_xlabel("Emotion (target class)")
        ax.set_ylabel(box_feat)
        show_fig(fig)
    with c2:
        st.markdown("**What does the chart show?**")
        if box_feat == BOX_DEFAULT:
            st.markdown(
                f"""
**Event density** is the number of note onsets per second, i.e. how "busy" the music is.
Class medians: {fmt_medians(df, box_feat, ".2f")}.

The boxes split the emotions into two groups: **happy and angry** songs are busy, **relax and sad** songs are calm.
This is the *arousal* (energy) axis of the well-known valence–arousal model of emotion: happy and angry are
high-arousal emotions, relax and sad low-arousal ones. Inside each pair the boxes overlap strongly.

**For the classifier:** event density separates high- from low-energy songs well, but it cannot tell happy from
angry or relax from sad; other features (e.g. zero-crossing rate, harmony) are needed for that. A few high
outliers (up to ≈ 8 onsets/s) are very fast, percussive songs, not errors.
"""
            )
        else:
            st.markdown(auto_explanation(df, box_feat))

    # ---------------- Scatter plot ----------------
    st.subheader("3. Scatter plot – two numeric variables coloured by emotion")
    s1, s2 = st.columns(2)
    sx = s1.selectbox("x-axis", FEATURES, index=FEATURES.index(SCATTER_X_DEFAULT))
    sy = s2.selectbox("y-axis", FEATURES, index=FEATURES.index(SCATTER_Y_DEFAULT))
    c1, c2 = st.columns([3, 2])
    with c1:
        fig, ax = plt.subplots(figsize=(7, 4.5))
        sns.scatterplot(data=df, x=sx, y=sy, hue=TARGET, hue_order=CLASS_ORDER, palette=PALETTE,
                        alpha=0.8, s=35, ax=ax)
        ax.set_title(f"{sy} vs. {sx}, coloured by emotion")
        ax.set_xlabel(sx)
        ax.set_ylabel(sy)
        ax.legend(title="Emotion")
        show_fig(fig)
    with c2:
        st.markdown("**What does the chart show?**")
        r = df[[sx, sy]].corr().iloc[0, 1] if sx != sy else 1.0
        if sx == SCATTER_X_DEFAULT and sy == SCATTER_Y_DEFAULT:
            st.markdown(
                f"""
Each dot is one song. The y-axis is the **standard deviation of the harmonic change detection function**: how
irregularly the harmony (chords) changes over time. The two variables are almost uncorrelated (r = {r:.2f}),
so they carry different information, and together they separate the classes much better than either alone:

- 😠 **angry** songs sit at the **bottom left**: low brightness and very steady harmony (e.g. a repeated riff),
- 😄 **happy** songs spread to the **right**: high zero-crossing rate,
- 😌 **relax** and 😢 **sad** songs share the **top left** and overlap heavily.

**For the classifier:** we can expect relax and sad to be confused most often, which is exactly what the
confusion matrix in Tab 5 shows.
"""
            )
        else:
            med = df.groupby(TARGET)[[sx, sy]].median().reindex(CLASS_ORDER)
            strength = ("strongly related (partly redundant information)" if abs(r) > 0.7 else
                        "moderately related" if abs(r) > 0.4 else "weakly related (different information)")
            st.markdown(
                f"Each dot is one song. The Pearson correlation of the two variables is **r = {r:.2f}**, so they are "
                f"{strength}. Class medians (x, y): "
                + "; ".join(f"{c} ({med.loc[c, sx]:.3g}, {med.loc[c, sy]:.3g})" for c in CLASS_ORDER)
                + ". Where the coloured clouds overlap, these two variables alone cannot tell the emotions apart, "
                  "which is why the model combines many features. *(Generated from the data for your selection.)*"
            )

# ==========================================================================
# Tab 3 - Pre-processing
# ==========================================================================
with tabs[2]:
    st.header("Data Pre-processing")
    st.info(
        "**Exploration vs. modelling.** The analyses on this tab use the whole dataset to *understand* it. "
        "Every step that learns something from the data and is used by the model (scaling for kNN, feature ranking, "
        "model fitting) is fitted on the **training set only**, inside a scikit-learn Pipeline (Tabs 4 and 5)."
    )

    # ---------------- 3.1 Missing values & duplicates ----------------
    st.subheader("3.1 Missing values and duplicate rows")
    n_missing = int(raw.isna().sum().sum())
    dup_mask = raw.duplicated(keep=False)
    n_dupes = int(raw.duplicated().sum())
    c1, c2 = st.columns([2, 3])
    with c1:
        miss = raw.isna().sum().rename("missing values").to_frame()
        miss["% missing"] = (miss["missing values"] / len(raw) * 100).round(2)
        st.dataframe(miss, height=260)
    with c2:
        st.markdown(
            f"**Missing values:** {n_missing}. "
            + ("**The dataset has no missing values, so no imputation is needed.** If future data had gaps, a "
               "`SimpleImputer(strategy='median')` would be added to the pipeline so that the fill value is learned "
               "from the training set only." if n_missing == 0 else "")
        )
        st.markdown(
            f"**Duplicates:** {n_dupes} rows are exact copies of another row (all 50 features *and* the label are "
            "identical), i.e. the same song excerpt appears twice. Examples:"
        )
        st.dataframe(raw[dup_mask].sort_values(FEATURES[:3])[[TARGET] + FEATURES[:4]].head(8), hide_index=True)
        st.markdown(
            f"""
**Decision: the duplicates are removed** ({len(raw)} → **{len(df)} songs**). If a song appeared in both the
training and the test set, the model would be tested on a song it has already memorised. That is a form of
**data leakage** and would make the accuracy look better than it really is. Removing exact copies does not learn any
statistic from the data, so it is safe to do before the train/test split.
"""
        )
        before_after = pd.DataFrame({"before": raw[TARGET].value_counts(), "after": df[TARGET].value_counts()}
                                    ).reindex(CLASS_ORDER)
        before_after.loc["total"] = before_after.sum()
        st.dataframe(before_after.T)

    # ---------------- 3.2 Correlation analysis ----------------
    st.subheader("3.2 Correlation analysis of the numeric variables")
    corr = df[FEATURES].corr()
    upper = corr.where(np.triu(np.ones(corr.shape, dtype=bool), k=1))
    pairs = upper.stack().rename("r").reset_index()
    pairs.columns = ["feature 1", "feature 2", "r"]
    strong = pairs[pairs["r"].abs() >= 0.8].sort_values("r", key=np.abs, ascending=False)
    c1, c2 = st.columns([3, 2])
    with c1:
        fig, ax = plt.subplots(figsize=(11, 9))
        sns.heatmap(corr, cmap="RdBu_r", vmin=-1, vmax=1, center=0, square=True, xticklabels=True,
                    yticklabels=True, cbar_kws={"shrink": 0.6, "label": "Pearson r"}, ax=ax)
        ax.tick_params(labelsize=6)
        ax.set_title("Pearson correlation between the 50 acoustic features")
        show_fig(fig)
    with c2:
        st.markdown(f"**Strongly correlated pairs (|r| ≥ 0.8): {len(strong)} of {len(pairs)}**")
        st.dataframe(strong.style.format({"r": "{:.2f}"}), hide_index=True, height=300)
        st.markdown(
            """
**Interpretation.** Most of the heatmap is pale: the majority of features are only weakly related.
The clear exception is a block of **spectral-shape features** (roll-off, spectral centroid, spread, brightness,
spectral entropy, skewness, kurtosis and MFCC 1). They all describe the same property, how much energy sits in
the high frequencies (the "brightness" of the sound), so they are largely **redundant**. Two other notable pairs:
RMS energy and roughness (loud songs sound rougher) and zero-crossing rate and brightness.

**Decision.** All features are kept. A Random Forest copes well with redundant features: it simply uses one of
them at a split. However, the redundancy matters for two later steps. In **Tab 4** the importance of a "brightness"
property is shared between several correlated features, so each of them looks less important than the property
really is. For **kNN** the redundant block would be counted several times in the distance (another reason why
Random Forest is the final model, see Tab 5). With only one redundant block, PCA is not necessary.
"""
        )

    # ---------------- 3.3 Scale check & standardisation ----------------
    st.subheader("3.3 Scale check and standardisation (z-score)")
    desc = df[FEATURES].describe().T
    ranges = (desc["max"] - desc["min"]).sort_values()
    c1, c2 = st.columns([3, 2])
    with c1:
        fig, ax = plt.subplots(figsize=(7, 8))
        ax.barh(ranges.index, ranges.values, color="#6C7A89")
        ax.set_xscale("log")
        ax.tick_params(axis="y", labelsize=6)
        ax.set_title("Value range (max − min) of every feature, log scale")
        ax.set_xlabel("max − min (log scale)")
        show_fig(fig)
    with c2:
        st.markdown(
            f"""
The value ranges differ enormously: the smallest range is **{ranges.iloc[0]:.3g}** (`{ranges.index[0]}`), the
largest **{ranges.iloc[-1]:,.0f}** (`{ranges.index[-1]}`), a factor of about **{ranges.iloc[-1] / ranges.iloc[0]:,.0f}×**.
Several features are also negative (MFCCs, slopes) and some are bounded in [0, 1] (chromagram, brightness).

**Decision.**
- **kNN** measures Euclidean distance, so roll-off, spectral centroid or zero-crossing rate (thousands) would
  dominate the distance and features like pulse clarity (0–1) would be ignored. kNN therefore **needs
  standardisation**. It is done with a `StandardScaler` *inside the kNN pipeline*, so it is fitted on the training
  data only.
- The final model is a **Random Forest** (Tab 5). A tree splits one feature at a time at a threshold
  ("is roll-off > 5,600?"); multiplying a feature by a constant moves the threshold but does not change the split.
  **Normalisation is therefore not needed for the Random Forest and is not applied to it.**
"""
        )
    st.markdown("**Before and after z-score standardisation**, z = (x − mean) / std, shown for four features with "
                "very different scales:")
    demo_feats = ["Rolloff_Mean", "Tempo_Mean", "Eventdensity_Mean", "Pulseclarity_Mean"]
    demo_feats = [f for f in demo_feats if f in FEATURES] or FEATURES[:4]
    before = df[demo_feats]
    after = (before - before.mean()) / before.std(ddof=0)
    c1, c2 = st.columns(2)
    with c1:
        st.caption("Before (original units)")
        st.dataframe(before.describe().T[["mean", "std", "min", "max"]].style.format("{:.4g}"))
        fig, ax = plt.subplots(figsize=(6, 3))
        sns.boxplot(data=before, orient="h", ax=ax, color="#9AA5B1")
        ax.set_xscale("symlog")
        ax.set_title("Before: original scales (symlog x-axis)")
        ax.set_xlabel("value")
        show_fig(fig)
    with c2:
        st.caption("After (z-scores)")
        st.dataframe(after.describe().T[["mean", "std", "min", "max"]].style.format("{:.3f}"))
        fig, ax = plt.subplots(figsize=(6, 3))
        sns.boxplot(data=after, orient="h", ax=ax, color="#7FB3D5")
        ax.set_title("After: every feature has mean 0 and std 1")
        ax.set_xlabel("z-score")
        show_fig(fig)
    st.caption("This demonstration uses the whole dataset for illustration only. In the kNN model the mean and std "
               "are learned from the training set by the pipeline.")

    # ---------------- 3.4 Outlier check ----------------
    st.subheader("3.4 Outlier check (1.5 × IQR rule)")
    q1, q3 = df[FEATURES].quantile(0.25), df[FEATURES].quantile(0.75)
    iqr = q3 - q1
    out_mask = (df[FEATURES] < q1 - 1.5 * iqr) | (df[FEATURES] > q3 + 1.5 * iqr)
    out_counts = out_mask.sum().sort_values(ascending=False)
    c1, c2 = st.columns([3, 2])
    with c1:
        top_out = out_counts.head(15)[::-1]
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.barh(top_out.index, top_out.values, color="#C0392B")
        ax.set_title("Features with the most IQR outliers (top 15)")
        ax.set_xlabel("Number of songs outside [Q1 − 1.5·IQR, Q3 + 1.5·IQR]")
        ax.tick_params(axis="y", labelsize=7)
        show_fig(fig)
    with c2:
        st.markdown(
            f"{int(out_mask.any(axis=1).sum())} of {len(df)} songs have at least one value outside the IQR fences; "
            f"`{out_counts.index[0]}` alone has {out_counts.iloc[0]} such values.\n\n"
            "**Decision: outliers are kept.** They are not measurement errors but real musical properties (e.g. an "
            "unusually loud or very percussive song), and an extreme value can be exactly what makes a song sound angry "
            "or relaxed. Removing every song with an outlier would delete a large part of a dataset of only "
            f"{len(df)} songs. The Random Forest is also robust to outliers, because a split depends only on the order "
            "of the values, not on their size."
        )

    # ---------------- 3.5 Discretization ----------------
    st.subheader("3.5 Discretization (binning) of tempo")
    binned = pd.cut(df[TEMPO_COL], bins=TEMPO_BINS, labels=TEMPO_LABELS, right=False)
    ct = pd.crosstab(binned, df[TARGET]).reindex(columns=CLASS_ORDER)
    chi2_stat, p_val, dof, _ = chi2_contingency(ct[ct.sum(axis=1) > 0])
    c1, c2 = st.columns([2, 3])
    with c1:
        st.caption("Before → after (first 8 songs)")
        st.dataframe(pd.DataFrame({"Tempo_Mean (BPM)": df[TEMPO_COL].round(1), "tempo category": binned,
                                   "emotion": df[TARGET]}).head(8), hide_index=True)
        st.markdown("**Counts per tempo category and emotion**")
        st.dataframe(ct)
    with c2:
        ct_pct = ct.div(ct.sum(axis=1), axis=0)
        fig, ax = plt.subplots(figsize=(7, 3.5))
        left = np.zeros(len(ct_pct))
        for c in CLASS_ORDER:
            ax.barh(ct_pct.index.astype(str), ct_pct[c].values, left=left, color=PALETTE[c], label=c)
            left += ct_pct[c].values
        for i, n in enumerate(ct.sum(axis=1)):
            ax.text(1.01, i, f"n={n}", va="center", fontsize=8)
        ax.set_xlim(0, 1.13)
        ax.set_title("Share of each emotion within each tempo category")
        ax.set_xlabel("Share of songs")
        ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.4), frameon=False)
        show_fig(fig)
        st.markdown(
            f"""
Tempo (beats per minute) is turned into **classical tempo markings** with fixed, music-theory bin edges.
Because the edges are not computed from the data, this binning cannot leak test information. It makes tempo easier
to interpret and allows a **chi-squared test of independence** between tempo category and emotion:
χ² = {chi2_stat:.1f}, dof = {dof}, **p = {p_val:.3f}**.

**Interpretation.** p < 0.05, so tempo and emotion are related, but only weakly: *Allegro* is the most common
category for every emotion, and only the extremes show a pattern (slow songs are mostly relax, very fast songs
are more often sad or angry). Automatic tempo detectors also often report double or half the felt tempo.
Tempo alone is therefore a weak predictor, which matches its low rank in Tab 4. The binned variable is used here
for interpretation; the model uses the original numeric tempo and finds its own thresholds.
"""
        )

# ==========================================================================
# Tab 4 - Feature importance & selection
# ==========================================================================
with tabs[3]:
    st.header("Feature Importance & Selection")
    st.markdown(
        f"""
All results on this tab are computed on the **training set only** ({len(X_train)} songs: 80 % stratified split,
`random_state={RANDOM_STATE}`). The {len(X_test)} test songs are not used.

**Why these techniques?** All 50 predictors are continuous and the target has four *unordered* categories.
- A correlation coefficient *with the target* needs a numeric, ordered target; an emotion label is neither.
- The chi-squared test needs non-negative or categorical inputs; many features here are negative (MFCCs, slopes).
- **Random Forest importance** works directly with continuous features, non-linear relations and four classes, and
  it comes from the same model type that is used in Tab 5.
- **Recursive Feature Elimination (RFE)** with a Random Forest gives a second ranking: it repeatedly refits the
  model and removes the weakest feature, so a feature that is redundant given the others drops out early.
"""
    )
    rank_table = pd.DataFrame({
        "RF importance": importances,
        "RF importance rank": importances.rank(ascending=False, method="first").astype(int),
        "RFE rank (1 = best)": rfe_rank,
    }).sort_values("RF importance", ascending=False)

    c1, c2 = st.columns([3, 2])
    with c1:
        top20 = importances.head(20)[::-1]
        fig, ax = plt.subplots(figsize=(7, 6))
        ax.barh(top20.index, top20.values, color="#2E86C1")
        ax.set_title("Random Forest feature importance (top 20 of 50, training set)")
        ax.set_xlabel("Mean decrease in impurity (all 50 importances sum to 1)")
        ax.tick_params(axis="y", labelsize=8)
        show_fig(fig)
    with c2:
        st.markdown("**Sorted ranking of all 50 features**")
        st.dataframe(rank_table.style.format({"RF importance": "{:.4f}"}), height=470)

    rho, _ = spearmanr(rank_table["RF importance rank"], rank_table["RFE rank (1 = best)"])
    top10_rf = list(importances.index[:10])
    common = [f for f in top10_rf if f in set(rfe_rank.index[:10])]
    chroma_ranks = rank_table.loc[[f for f in FEATURES if f.startswith("Chromagram")], "RF importance rank"]
    tempo_rank = int(rank_table.loc[TEMPO_COL, "RF importance rank"]) if TEMPO_COL in FEATURES else None

    st.subheader("Comparison of the two rankings and interpretation")
    c1, c2 = st.columns([3, 2])
    with c1:
        top_rfe = rfe_rank.head(20)[::-1]
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.barh(top_rfe.index, len(FEATURES) + 1 - top_rfe.values, color="#8E44AD")
        for i, rk in enumerate(top_rfe.values):
            ax.text(len(FEATURES) + 1 - rk + 0.3, i, f"rank {rk}", va="center", fontsize=7)
        ax.set_xlim(len(FEATURES) - 22, len(FEATURES) + 3)
        ax.set_title("RFE ranking (top 20; rank 1 = the last feature left = most important)")
        ax.set_xlabel(f"Elimination round survived ({len(FEATURES) + 1} − RFE rank); longer = more important")
        ax.tick_params(axis="y", labelsize=8)
        show_fig(fig)
    with c2:
        st.markdown(
            f"""
- The two rankings agree well: Spearman rank correlation **ρ = {rho:.2f}**, and **{len(common)} of the top-10**
  features are the same in both.
- **Most important:** {", ".join(f"`{f}`" for f in top10_rf[:6])}.
- **Least important:** {", ".join(f"`{f}`" for f in importances.index[-5:][::-1])}. Below the top ~12 the
  importances form a long, flat tail (≈ 0.01 each).
- The 12 **chromagram** bins have a median RF rank of {int(chroma_ranks.median())} (of 50), and
  `Tempo_Mean` is only rank {tempo_rank}.
"""
        )
    st.markdown(
        """
**Does this make sense?** Yes, and it matches the charts in Tab 2.
- **Harmony over time (HCDF std, period amplitude, mean)** is at the top. How steadily or irregularly the chords
  change separates the steady, riff-like angry songs from the freely moving relax and sad songs (scatter plot).
- **Rhythm features (fluctuation, pulse clarity, event density, attack time)** follow. They measure how busy and how
  clearly pulsed a song is, which is the *arousal* split between happy/angry and relax/sad seen in the box plot.
- **Zero-crossing rate** ranks very high because it isolates happy songs (histogram).
- Most **chromagram** bins are in the lower half. They mainly say *which key* a song is in (how much C, C#, …
  it contains), and a key is not happy or sad in itself, so this is expected. **Tempo** is only mid-ranked, in line
  with the weak chi-squared result in Tab 3.5: emotion depends more on how many notes are played and how clear the
  beat is than on the BPM number.
- Caveat: the spectral-shape features (roll-off, centroid, brightness, …) are strongly correlated (Tab 3.2), so
  their importance is *shared* between them. Each of them looks less important than the brightness property really is.
"""
    )

    st.subheader("Feature selection: do fewer features work as well?")
    best_idx = k_curve["CV accuracy (mean)"].idxmax()
    best_k_sel = int(k_curve.loc[best_idx, "k (top features)"])
    acc_by_k = {k: topk_test_accuracy(X_train, y_train, X_test, y_test, tuple(importances.index[:k]))
                for k in (10, 20)}
    c1, c2 = st.columns([3, 2])
    with c1:
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.errorbar(k_curve["k (top features)"], k_curve["CV accuracy (mean)"], yerr=k_curve["CV accuracy (std)"],
                    marker="o", capsize=3, color="#2E86C1")
        ax.set_title("5-fold CV accuracy on the training set vs. number of top features")
        ax.set_xlabel("k = number of top Random Forest features used")
        ax.set_ylabel("CV accuracy")
        show_fig(fig)
        st.dataframe(k_curve.style.format({"CV accuracy (mean)": "{:.3f}", "CV accuracy (std)": "{:.3f}"}),
                     hide_index=True)
    with c2:
        st.markdown(
            f"""
The number of features is evaluated with **5-fold cross-validation on the training set**. The ranking is re-computed
inside every fold (`SelectFromModel` is a pipeline step), so the validation songs never influence which features
are selected.

**Result:** the highest CV accuracy is reached with **k = {best_k_sel}** features. Smaller subsets are simpler
but lose some accuracy, and the differences are within about one standard deviation.

**Decision: the final model keeps all {len(FEATURES)} features.** It has the best CV score, and Random Forest
handles redundant features well. In the prediction form (Tab 6) the **{N_MAIN_INPUTS} most important features** are
shown first and the rest are in an expander.

Test-set accuracy of the same Random Forest, reported only for comparison (not used for the decision):

| Features | Test accuracy |
|---|---|
| Top 10 | {acc_by_k[10]:.1%} |
| Top 20 | {acc_by_k[20]:.1%} |
| All {len(FEATURES)} | {test_acc:.1%} |
"""
        )

# ==========================================================================
# Tab 5 - Classification model
# ==========================================================================
with tabs[4]:
    st.header("Classification Model")
    main, side = st.columns([3, 1.1])
    with side:
        with st.container(border=True):
            st.markdown("#### 📊 Model performance")
            st.metric("Accuracy (test set)", f"{test_acc:.1%}")
            st.metric("Error rate (1 − accuracy)", f"{error_rate:.1%}")
            st.caption(f"{int(round(test_acc * len(y_test)))} of {len(y_test)} test songs classified correctly.")
            st.metric("CV accuracy (training set)", f"{rf_cv_mean:.1%}", help="5-fold cross-validation, mean")
    with main:
        st.subheader("1. Train / test split")
        split_tbl = pd.DataFrame({"training set": y_train.value_counts(), "test set": y_test.value_counts()}
                                 ).reindex(CLASS_ORDER)
        split_tbl.loc["total"] = split_tbl.sum()
        c1, c2 = st.columns([2, 3])
        c1.dataframe(split_tbl)
        c2.markdown(
            f"An **80 % / 20 %** split with `train_test_split(X, y, test_size={TEST_SIZE}, "
            f"random_state={RANDOM_STATE}, stratify=y)`. Stratification keeps the four emotions equally represented "
            "in both sets. The split happens **before** any step that learns from the data (feature ranking, scaling, "
            "model fitting). The test set is used only once, for the final evaluation."
        )

        st.subheader("2. Which algorithm? kNN vs. Random Forest")
        c1, c2 = st.columns([2, 3])
        c1.dataframe(model_cmp.style.format({"CV accuracy (mean)": "{:.3f}", "CV accuracy (std)": "{:.3f}"}),
                     hide_index=True)
        c2.markdown(
            f"""
Both algorithms were compared with **5-fold cross-validation on the training set only**. For kNN the number of
neighbours was tuned (k = 1, 3, …, 31 → best k = {best_knn_k}), with the `StandardScaler` inside its pipeline.

**Random Forest was chosen** because:
1. it reaches the higher CV accuracy ({rf_cv_mean:.1%} vs. {knn_cv_mean:.1%});
2. with 50 features, of which a block is redundant (Tab 3.2), and only ~{len(X_train)} training songs, kNN distances
   become less meaningful and the redundant block is counted several times. A forest picks the useful features itself;
3. it does not need scaling, is robust to the skewed features and outliers (Tab 3.3–3.4), and provides class
   probabilities and feature importances for the prediction tab.
"""
        )

        st.subheader("3. The leakage-free pipeline")
        st.code(
            f"""df = raw.drop_duplicates()                     # Tab 3.1 - no statistic is learned
X, y = df.drop(columns="Class"), df["Class"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size={TEST_SIZE}, random_state={RANDOM_STATE}, stratify=y)

model = Pipeline([
    ("classifier", RandomForestClassifier(n_estimators=500, random_state={RANDOM_STATE}))
])   # no scaler: trees are scale-invariant (scale check, Tab 3.3)
model.fit(X_train, y_train)                     # learns from the training set only
y_pred = model.predict(X_test)                  # the test set is used once, for evaluation
accuracy = accuracy_score(y_test, y_pred)
error_rate = 1 - accuracy""",
            language="python",
        )
        st.markdown(
            "- **No imputation** is needed (no missing values) and **no encoding** (all predictors are numeric).\n"
            "- **No scaling** for the Random Forest. The kNN comparison model has its `StandardScaler` inside its own "
            "pipeline, so it is leakage-free as well.\n"
            "- Feature importances, RFE and the k-selection (Tab 4) use the training set only.\n"
            "- The user's input in Tab 6 is passed to the same `model.predict()`, with the same 50 columns in the same order."
        )

        st.subheader("4. Results on the test set")
        c1, c2 = st.columns(2)
        with c1:
            cm = confusion_matrix(y_test, y_pred_test, labels=CLASS_ORDER)
            fig, ax = plt.subplots(figsize=(4.6, 3.8))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_ORDER, yticklabels=CLASS_ORDER,
                        cbar=False, ax=ax)
            ax.set_title("Confusion matrix (test set)")
            ax.set_xlabel("Predicted emotion")
            ax.set_ylabel("True emotion")
            show_fig(fig)
        with c2:
            rep = pd.DataFrame(classification_report(y_test, y_pred_test, labels=CLASS_ORDER, output_dict=True)).T
            st.dataframe(rep.style.format({"precision": "{:.2f}", "recall": "{:.2f}", "f1-score": "{:.2f}",
                                           "support": "{:.0f}"}))
        per_class = pd.Series(np.diag(cm) / cm.sum(axis=1), index=CLASS_ORDER)
        off_diag = cm.copy()
        np.fill_diagonal(off_diag, 0)  # keep only the mistakes
        off = pd.DataFrame(off_diag, index=CLASS_ORDER, columns=CLASS_ORDER)
        worst_pair = off.stack().idxmax()
        st.markdown(
            f"""
**Interpretation.** The model classifies **{test_acc:.1%}** of the unseen test songs correctly (error rate
{error_rate:.1%}), far above the 25 % of random guessing. **{per_class.idxmax().capitalize()}** songs are recognised
best (recall {per_class.max():.0%}) and **{per_class.idxmin()}** songs worst (recall {per_class.min():.0%}). The most
frequent mistake is *{worst_pair[0]}* predicted as *{worst_pair[1]}* ({off.loc[worst_pair]} songs), as the overlapping
relax/sad cloud in the scatter plot (Tab 2) suggested.

**An honest note on reliability:** the test set contains only {len(y_test)} songs, so one song changes the accuracy by
{1 / len(y_test):.1%}. The cross-validated accuracy on the training set is lower ({rf_cv_mean:.1%} ± {rf_cv_std:.1%}).
The gap is mainly due to the small, single test set, so a realistic expectation for new songs lies between the
two numbers ({rf_cv_mean:.0%}–{test_acc:.0%}). All results are reported as obtained; nothing was tuned on the test set.
"""
        )

# ==========================================================================
# Tab 6 - Make a prediction
# ==========================================================================
with tabs[5]:
    st.header("Make a Prediction")
    train_stats = X_train.describe().T
    ordered_inputs = list(importances.index)  # most important first
    main_inputs, other_inputs = ordered_inputs[:N_MAIN_INPUTS], ordered_inputs[N_MAIN_INPUTS:]

    def _decimals(std: float) -> int:
        return int(min(5, max(1, 3 - np.floor(np.log10(std + 1e-12)))))

    # Initialise every input once with the training-set median
    for f in FEATURES:
        if f"in_{f}" not in st.session_state:
            st.session_state[f"in_{f}"] = float(train_stats.loc[f, "50%"])

    def load_random_test_song():
        idx = np.random.randint(len(X_test))
        for f in FEATURES:
            st.session_state[f"in_{f}"] = float(X_test.iloc[idx][f])
        st.session_state["true_label"] = y_test.iloc[idx]
        st.session_state["prediction"] = None

    def reset_inputs():
        for f in FEATURES:
            st.session_state[f"in_{f}"] = float(train_stats.loc[f, "50%"])
        st.session_state["true_label"] = None
        st.session_state["prediction"] = None

    def number_field(container, f: str, label: str):
        s = train_stats.loc[f]
        d = _decimals(s["std"])
        container.number_input(label, key=f"in_{f}", format=f"%.{d}f", step=float(10 ** (-d + 1)),
                               help=f"Training range: {s['min']:.4g} … {s['max']:.4g} (median {s['50%']:.4g})")

    form_col, result_col = st.columns([3, 2])
    with form_col:
        st.markdown(
            f"Enter the acoustic features of a song. The **{N_MAIN_INPUTS} most important features** (Tab 4) are shown "
            "first; the other features are in the expander. Every field starts at the training-set median.\n\n"
            "**Tip:** load a real song from the **test set**, which the model has never seen, and check whether the "
            "prediction matches its true label. You can then change a few values to see how the prediction reacts."
        )
        b1, b2 = st.columns(2)
        b1.button("🎲 Load a random test-set song", on_click=load_random_test_song)
        b2.button("↺ Reset all fields to the median", on_click=reset_inputs)

        with st.form("prediction_form"):
            st.markdown(f"**Top {N_MAIN_INPUTS} features**")
            cols = st.columns(2)
            for i, f in enumerate(main_inputs):
                number_field(cols[i % 2], f, f"{i + 1}. {f}")
            with st.expander(f"Other {len(other_inputs)} features (default: training median)"):
                cols2 = st.columns(3)
                for i, f in enumerate(other_inputs):
                    number_field(cols2[i % 3], f, f)
            submitted = st.form_submit_button("🎯 Predict the emotion", type="primary")

        if submitted:
            # Same columns, same order as in training -> same processing as the training data
            user_row = pd.DataFrame([{f: st.session_state[f"in_{f}"] for f in FEATURES}])[FEATURES]
            proba = pd.Series(model.predict_proba(user_row)[0], index=model.classes_).reindex(CLASS_ORDER)
            st.session_state["prediction"] = (model.predict(user_row)[0], proba)
            st.session_state["outside"] = [
                f for f in FEATURES
                if not (train_stats.loc[f, "min"] <= user_row[f].iloc[0] <= train_stats.loc[f, "max"])
            ]

    with result_col:
        with st.container(border=True):
            st.markdown("#### Model reliability")
            m1, m2 = st.columns(2)
            m1.metric("Test accuracy", f"{test_acc:.1%}")
            m2.metric("Error rate", f"{error_rate:.1%}")
            st.caption(f"Measured on {len(y_test)} held-out test songs (cross-validated accuracy: {rf_cv_mean:.1%}). "
                       f"Expect roughly {error_rate:.0%}–{1 - rf_cv_mean:.0%} of predictions on new songs to be wrong.")
        pred = st.session_state.get("prediction")
        if pred:
            label, proba = pred
            st.markdown("#### Prediction")
            st.markdown(f"<h2 style='color:{PALETTE[label]};margin:0'>{EMOJI[label]} {label.upper()}</h2>",
                        unsafe_allow_html=True)
            st.caption(f"Probability of this class: {proba[label]:.0%} (share of the 500 trees voting for it)")
            fig, ax = plt.subplots(figsize=(5, 2.6))
            ax.barh(proba.index[::-1], proba.values[::-1], color=[PALETTE[c] for c in proba.index[::-1]])
            for i, v in enumerate(proba.values[::-1]):
                ax.text(v + 0.01, i, f"{v:.0%}", va="center")
            ax.set_xlim(0, 1.12)
            ax.set_title("Class probabilities")
            ax.set_xlabel("Probability")
            show_fig(fig)
            true_label = st.session_state.get("true_label")
            if true_label:
                if true_label == label:
                    st.success(f"True label of the loaded test song: **{true_label}** → correct ✅")
                else:
                    st.error(f"True label of the loaded test song: **{true_label}** → wrong ❌")
                st.caption("If you edited the fields after loading the song, the true label may no longer apply.")
            if st.session_state.get("outside"):
                st.warning("Some inputs are outside the range seen in training, so the prediction is less reliable: "
                           + ", ".join(f"`{f}`" for f in st.session_state["outside"]))
        else:
            st.info("Fill in the form (or load a test song) and click **Predict the emotion**.")
