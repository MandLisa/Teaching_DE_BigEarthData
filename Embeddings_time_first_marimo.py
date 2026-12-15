# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "matplotlib",
#     "numpy",
#     "scikit-learn",
#     "scipy",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    app_title="Engineered features vs. learned embeddings",
    css_file="embeddings.css",
)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Hands-on: engineered features vs. learned embeddings
    ### Digital Earth: Big Earth Data Concepts · Time vs space

    In the theory part you saw how the time series of a pixel can be described. Classically, we design this description ourselves.
    We compute spectral indices such as the NDVI or a water index, statistics of the time series such as the median or the seasonal amplitude,
    or spatial features such as texture, which describe the neighbourhood of a pixel.
    Representation learning takes a different approach. A model learns the description itself from millions of unlabelled satellite time series,
    without being told which features matter. The result is called an embedding, a list of numbers for every pixel that the model chose itself.

    You do not need to know anything about embeddings yet. We build it up step by step, and you try everything yourself.

    We use Sentinel-2 data of 2024 for a small area of about 3 × 3 km in the Salzach valley south of Salzburg, and embeddings from the model TESSERA.

    After this hands-on you can

    * describe the time series of a pixel with engineered features,
    * explain what an embedding is and what its numbers (dimensions) are,
    * explain why "close" in an embedding means a similar time series and not a neighbour on the ground,
    * explain that in feature engineering the human decides what matters, while in an embedding the model decides,
    * name what both of them ignore, namely the space around a pixel.

    | Part | What you do | ⏱ Time |
    |:---|:---|:---|
    | 1 | Read the NDVI curves of six pixels | 10 min |
    | 2 | Engineered features: build your own feature space | 10 min |
    | 3 | What is an embedding? | 25 min |
    | 4 | Time first, space never? | 7 min |
    | 5 | Your turn: find look-alikes (on your own) | 15 min |
    | 6 | Wrap-up together | 5 min |

    How to work with this notebook

    * This is a marimo notebook. Run the code cells one after another, from top to bottom.
      Move the mouse over a cell and click ▶ on its right, or click into the cell and press Shift + Enter. Text cells do not need to be run.
    * Once a cell has run, it stays live. When you then change a menu or a slider, everything that depends on it updates automatically.
    * Most code is hidden because it only draws plots. The first line of each code cell and the text above it say what happens.
      If you are curious, move the mouse over a cell and click the eye symbol to show the whole code.
    * A few short code cells are fully visible on purpose. Change them and run them again.
    * ✏️ marks a task, 💬 marks a question. Type your answers into the text boxes. They are saved automatically.
    * Work in pairs in Parts 1 to 4, and on your own in Part 5.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Setup

    ▶ Run the two cells below. The first loads the Python packages and our helper functions. The second downloads the data file
    (if it is not there yet) and prepares everything for the parts below. This takes about a minute. Wait until you see "Data loaded".

    The data file contains

    * Sentinel-2 surface reflectance for 2024, with the two least cloudy days of every month and clouds masked,
    * TESSERA embeddings, computed from exactly these Sentinel-2 data with the TESSERA model (University of Cambridge),
    * ESA WorldCover, a land cover map with 10 m pixels. We use it as reference, but it is not perfect either.
    """)


@app.cell(hide_code=True)
def _():
    # Load the Python packages and our helper functions
    import json
    import logging
    import os
    import urllib.request
    import warnings

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.decomposition import PCA
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # no warnings if Segoe UI is missing (e.g. Colab)
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": ["Segoe UI", "DejaVu Sans"]})

    MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    MONTH_TICKS = ([15 + 30.4 * _i for _i in range(12)], [_m[0] for _m in MONTHS])
    LETTERS = ["A", "B", "C", "D", "E", "F"]

    # ESA WorldCover classes and their official colours (grassland a bit darker, so you can see it on white)
    WC_NAMES = {10: "Tree cover", 20: "Shrubland", 30: "Grassland", 40: "Cropland", 50: "Built-up",
                60: "Bare / sparse", 70: "Snow / ice", 80: "Water", 90: "Wetland", 95: "Mangroves", 100: "Moss / lichen"}
    WC_COLOURS = {10: "#006400", 20: "#FFBB22", 30: "#C9C93A", 40: "#F096FF", 50: "#FA0000",
                  60: "#B4B4B4", 70: "#A0A0F0", 80: "#0064C8", 90: "#0096A0", 95: "#00CF75", 100: "#FAE6A0"}
    WC_TO_GUESS = {10: "Forest", 30: "Meadow / grassland", 40: "Field (crops)", 50: "Built-up", 80: "Water"}

    DATA_FILE = "aoi_salzburg_anif_2024.npz"
    DATA_URL = "https://github.com/MandLisa/Teaching_DE_BigEarthData/releases/download/data-v1/aoi_salzburg_anif_2024.npz"


    def show(fig, dpi=90):
        """Show a matplotlib figure as a compressed picture (small and fast)."""
        import io
        _buf = io.BytesIO()
        fig.savefig(_buf, format="jpg", dpi=dpi, bbox_inches="tight", pil_kwargs={"quality": 88})
        plt.close(fig)
        return mo.image(_buf.getvalue())


    def ndvi(s2):
        """NDVI from Sentinel-2 (index 0 = red B04, index 3 = near infrared B08)."""
        s2 = s2.astype(np.float32)
        return (s2[..., 3] - s2[..., 0]) / np.maximum(s2[..., 3] + s2[..., 0], 1)


    def ndvi_series(aoi, row, col):
        """Day of year and NDVI of all clear observations of one pixel."""
        clear = aoi["masks"][:, row, col].astype(bool)
        return aoi["doys"][clear], ndvi(aoi["s2"][clear, row, col])


    def stretch(img, lo=2, hi=98):
        """Contrast stretch for display."""
        out = np.full(img.shape, 0.5, np.float32)
        ok = np.isfinite(img).all(axis=-1)
        for _b in range(img.shape[-1]):
            _a, _z = np.nanpercentile(img[..., _b][ok], [lo, hi])
            out[..., _b][ok] = np.clip((img[..., _b][ok] - _a) / max(_z - _a, 1e-6), 0, 1)
        return out


    def true_colour(aoi):
        """True colour image (B04, B03, B02) of the area."""
        return stretch(aoi["s2_median"][..., [0, 2, 1]]) ** 0.8


    def load_aoi(path):
        """Load the prepared data file."""
        f = np.load(path, allow_pickle=False)
        aoi = json.loads(str(f["meta"]))
        aoi.update(s2=f["s2"], masks=f["masks"], doys=f["doys"], embeddings=f["embeddings"].astype(np.float32))
        aoi["worldcover"] = f["worldcover"] if "worldcover" in f.files else None
        m = aoi["masks"].astype(bool)
        aoi["valid_counts"] = m.sum(axis=0)
        aoi["valid"] = np.isfinite(aoi["embeddings"]).all(axis=-1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            aoi["s2_median"] = np.nanmedian(np.where(m[..., None], aoi["s2"].astype(np.float32), np.nan), axis=0)
        aoi["H"], aoi["W"] = aoi["valid"].shape
        return aoi


    def unit(x):
        """Scale vectors to length 1, so that the dot product is the cosine similarity."""
        return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


    def knn_score(X, y):
        """How well can a simple classifier tell the land cover types apart with these numbers?
        k nearest neighbours (k = 5), tested on pixels it has not seen (5-fold cross-validation), balanced accuracy."""
        clf = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
        pred = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0))
        return balanced_accuracy_score(y, pred)


    # Your answers are saved in this file every time you change one, and loaded again when you reopen the notebook.
    ANSWERS_FILE = "my_answers.json"
    try:
        with open(ANSWERS_FILE) as _f:
            SAVED_ANSWERS = json.load(_f)
    except (OSError, ValueError):
        SAVED_ANSWERS = {}


    def save_answer(key, value):
        """Save one answer to my_answers.json and my_answers.md (called every time you change an answer)."""
        SAVED_ANSWERS[key] = value
        with open(ANSWERS_FILE, "w") as _f:
            json.dump(SAVED_ANSWERS, _f, indent=1, ensure_ascii=False)
        with open("my_answers.md", "w", encoding="utf8") as _f:
            _f.write(answers_text())


    def answers_text():
        """All answers as readable text."""
        return "# My answers\n\n" + "\n\n".join(f"{_k}: {_v}" for _k, _v in SAVED_ANSWERS.items() if _v.strip()) + "\n"


    def answers(*questions, rows=3):
        """Text boxes for your answers. questions: ("Q1", "label"), ..."""
        return mo.ui.dictionary({key: mo.ui.text_area(value=SAVED_ANSWERS.get(key, ""), label=f"💬 {key} {label}",
                                                      placeholder="your answer", rows=rows, full_width=True,
                                                      on_change=lambda v, key=key: save_answer(key, v))
                                 for key, label in questions})
    return (
        ANSWERS_FILE,
        DATA_FILE,
        DATA_URL,
        LETTERS,
        MONTH_TICKS,
        PCA,
        SAVED_ANSWERS,
        WC_COLOURS,
        WC_NAMES,
        WC_TO_GUESS,
        answers,
        answers_text,
        json,
        knn_score,
        load_aoi,
        mo,
        ndvi,
        ndvi_series,
        np,
        os,
        plt,
        save_answer,
        show,
        true_colour,
        unit,
        urllib,
        warnings,
    )


@app.cell(hide_code=True)
def _(
    DATA_FILE,
    DATA_URL,
    LETTERS,
    WC_TO_GUESS,
    load_aoi,
    mo,
    ndvi,
    np,
    os,
    urllib,
    warnings,
):
    # Load the data and prepare the six example pixels, the engineered features and a sample of 4,000 pixels
    if not os.path.exists(DATA_FILE):
        with mo.status.spinner(title="Downloading the data file ..."):
            urllib.request.urlretrieve(DATA_URL, DATA_FILE)
    with mo.status.spinner(title="Loading the data ..."):
        aoi = load_aoi(DATA_FILE)

    # Six example pixels: clear examples of different land cover types, in the middle of a patch of the same type
    def _pick_six_pixels(aoi, n=6, seed=3, min_dist=40):
        rng = np.random.default_rng(seed)
        wc = aoi["worldcover"]
        H, W = aoi["valid"].shape
        enough = aoi["valid"] & (aoi["valid_counts"] >= np.percentile(aoi["valid_counts"], 25))
        if wc is None:
            rr, cc = np.nonzero(enough)
            idx = rng.choice(len(rr), n, replace=False)
            return [(int(rr[i]), int(cc[i])) for i in idx], ["?"] * n

        def pure(radius):
            ok = np.zeros((H, W), bool)
            r = radius
            ok[r:H - r, r:W - r] = True
            for dr in range(-r, r + 1):
                for dc in range(-r, r + 1):
                    ok[r:H - r, r:W - r] &= wc[r + dr:H - r + dr, r + dc:W - r + dc] == wc[r:H - r, r:W - r]
            return ok

        wanted = [10, 30, 40, 50, 80, 30, 10]   # one pixel per type, plus a second meadow
        picks, codes = [], []
        for c in wanted:
            if len(picks) == n:
                break
            for radius in (3, 2, 1):
                cand = pure(radius) & enough & (wc == c)
                rr, cc = np.nonzero(cand)
                far = [i for i in rng.permutation(len(rr))
                       if all(np.hypot(rr[i] - r0, cc[i] - c0) >= min_dist for r0, c0 in picks)]
                if far:
                    picks.append((int(rr[far[0]]), int(cc[far[0]])))
                    codes.append(c)
                    break
        perm = rng.permutation(len(picks))   # mix the order, so the letters give nothing away
        return [picks[i] for i in perm], [WC_TO_GUESS.get(int(codes[i]), "Something else") for i in perm]

    _rowcol, _answer = _pick_six_pixels(aoi, len(LETTERS))
    six_pixels = dict(rowcol=_rowcol, answer=_answer,
                      embeddings=np.stack([aoi["embeddings"][_r, _c] for _r, _c in _rowcol]))

    # Engineered features for every pixel, each computed from the clear observations of this one pixel
    def _engineered_features(aoi):
        clear = aoi["masks"].astype(bool)
        s2 = aoi["s2"].astype(np.float32)
        nd = np.where(clear, ndvi(aoi["s2"]), np.nan)
        ndwi = np.where(clear, (s2[..., 2] - s2[..., 3]) / np.maximum(s2[..., 2] + s2[..., 3], 1), np.nan)
        ndbi = np.where(clear, (s2[..., 8] - s2[..., 3]) / np.maximum(s2[..., 8] + s2[..., 3], 1), np.nan)
        summer = (aoi["doys"] >= 152) & (aoi["doys"] <= 243)
        p10, p50, p90 = np.nanpercentile(nd, [10, 50, 90], axis=0)
        feats = {
            "NDVI 10th percentile": p10,
            "NDVI median": p50,
            "NDVI 90th percentile": p90,
            "NDVI amplitude (p90 - p10)": p90 - p10,
            "NDVI variability (std)": np.nanstd(nd, axis=0),
            "NDVI summer mean (Jun-Aug)": np.nanmean(nd[summer], axis=0),
            "NDWI median (water index)": np.nanmedian(ndwi, axis=0),
            "NDBI median (built-up index)": np.nanmedian(ndbi, axis=0),
        }
        return {k: v.astype(np.float32) for k, v in feats.items()}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        features_img = _engineered_features(aoi)
    FEATURE_NAMES = list(features_img)

    # Standardised features (0 = average pixel, +1 / -1 = one standard deviation above / below)
    _stack = np.stack([features_img[k] for k in FEATURE_NAMES], axis=-1)
    eng_z = (_stack - np.nanmean(_stack, axis=(0, 1))) / np.nanstd(_stack, axis=(0, 1))
    eng_valid = aoi["valid"] & np.isfinite(eng_z).all(axis=-1)

    # About 4,000 random pixels with a land cover label, for the scatter plots and the scores
    def _make_sample(n=4000, seed=0, min_class=40):
        rng = np.random.default_rng(seed)
        ok = eng_valid & (aoi["valid_counts"] >= 5)
        if aoi["worldcover"] is not None:
            ok &= aoi["worldcover"] > 0
        rr, cc = np.nonzero(ok)
        idx = rng.choice(len(rr), min(n, len(rr)), replace=False)
        rr, cc = rr[idx], cc[idx]
        label = aoi["worldcover"][rr, cc].astype(int)
        classes, counts = np.unique(label, return_counts=True)
        keep = np.isin(label, classes[counts >= min_class])     # drop very rare classes
        rr, cc, label = rr[keep], cc[keep], label[keep]
        return dict(rows=rr, cols=cc, label=label,
                    features={k: v[rr, cc] for k, v in features_img.items()},
                    embeddings=aoi["embeddings"][rr, cc],
                    classes=[int(c) for c in classes[counts >= min_class]])

    sample = _make_sample()
    feature_table = lambda names: np.column_stack([sample["features"][k] for k in names])

    mo.md(f"Data loaded: {aoi['H']} × {aoi['W']} pixels of 10 m, {len(aoi['dates'])} Sentinel-2 days in {aoi['year']}.")
    return (
        FEATURE_NAMES,
        aoi,
        eng_valid,
        eng_z,
        feature_table,
        features_img,
        sample,
        six_pixels,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 1 · Read the curves (⏱ 10 min)

    The goal is to get a feeling for what the time series of one pixel tells you about the surface.

    Below are six pixels from our area, called A to F. For each pixel you see its NDVI on every cloud-free day of the year.
    This is exactly what a "time first" analysis works with, one pixel and its values through time, but nothing around it.
    Two of the six pixels have the same land cover type on purpose.

    ✏️ Task 1.1 · Look at each curve and guess what the surface is. Choose your guess in the menus below the plot.

    Some reading tips. Forests stay green for a long time and change slowly. Meadows are cut several times, so their NDVI drops and recovers.
    Fields have one sharp peak (growing, then harvest). Water stays around or below zero. Roofs and roads stay low all year.
    Careful with winter, because snow also pushes NDVI down to about zero.
    """)


@app.cell(hide_code=True)
def _(LETTERS, MONTH_TICKS, aoi, ndvi_series, plt, show, six_pixels):
    # One small plot per pixel with the NDVI of all cloud-free days
    _fig, _axes = plt.subplots(2, 3, figsize=(11, 5.2), sharex=True, sharey=True)
    for _ax, _letter, (_r, _c) in zip(_axes.flat, LETTERS, six_pixels["rowcol"]):
        _doy, _nd = ndvi_series(aoi, _r, _c)
        _ax.axhline(0, color="#DDDDDD", lw=0.8)
        _ax.plot(_doy, _nd, "o-", color="#0B3D61", ms=4, lw=1.2)
        _ax.set_title(f"Pixel {_letter}  ({len(_doy)} cloud-free days)", fontsize=10)
        _ax.set_ylim(-0.6, 1.0)
        _ax.set_xticks(*MONTH_TICKS)
    for _ax in _axes[:, 0]:
        _ax.set_ylabel("NDVI")
    _fig.tight_layout()
    show(_fig)
    return


@app.cell(hide_code=True)
def _(LETTERS, mo):
    # Menus for your guesses and the switch that shows the answers
    GUESS_OPTIONS = ["?", "Forest", "Meadow / grassland", "Field (crops)", "Built-up", "Water", "Something else"]
    guesses = mo.ui.dictionary({_l: mo.ui.dropdown(GUESS_OPTIONS, value="?", label=f"Pixel {_l}") for _l in LETTERS})
    reveal = mo.ui.switch(label="Show the answers")
    mo.vstack([mo.hstack(list(guesses.values()), wrap=True), reveal])
    return guesses, reveal


@app.cell(hide_code=True)
def _(LETTERS, aoi, guesses, mo, plt, reveal, show, six_pixels, true_colour):
    # The answers, with the position of the pixels and what the land cover map says
    mo.stop(not reveal.value, mo.md("Make your guesses, then flip the switch."))
    _fig, _ax = plt.subplots(figsize=(6.5, 6.5))
    _ax.imshow(true_colour(aoi))
    for _letter, (_r, _c) in zip(LETTERS, six_pixels["rowcol"]):
        _ax.scatter([_c], [_r], s=160, facecolors="none", edgecolors="yellow", linewidths=2)
        _ax.text(_c + 4, _r - 4, _letter, color="yellow", fontsize=14, fontweight="bold")
    _ax.set_title("Where the six pixels are (Sentinel-2, true colour)", fontsize=10)
    _ax.axis("off")
    _rows, _correct = [], 0
    for _letter, _truth in zip(LETTERS, six_pixels["answer"]):
        _g = guesses.value[_letter]
        _correct += _g == _truth
        _rows.append(f"| {_letter} | {_g} | {_truth} |")
    _table = "\n".join(["| Pixel | Your guess | Land cover map |", "|:---|:---|:---|"] + _rows)
    mo.hstack([show(_fig), mo.md(f"{_table}\n\n{_correct} of {len(LETTERS)} match the land cover map.")])
    return


@app.cell(hide_code=True)
def _(answers, mo):
    # Text box for your answer
    ans_1 = answers(("Q1", "Which pixels were easy to recognise, which were hard? What in the curve helped you?"))
    mo.vstack(list(ans_1.values()))
    return (ans_1,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 2 · Engineered features (⏱ 10 min)

    The goal is to see that the features you choose decide what a classifier can tell apart.

    Reading curves by eye does not work for millions of pixels. The classic way is to describe each curve with a few numbers
    that you design yourself. Each number has a name and a clear meaning. We call them engineered features.

    > In feature engineering, the human decides what matters, namely the bands, the index, the statistic and the time window.
    > Everything you did not think of is not in the description.

    The notebook has computed eight such features for every pixel:

    | Feature | What it measures |
    |:---|:---|
    | NDVI 10th / 50th (median) / 90th percentile | how green the pixel is on its "bad", typical and "good" days |
    | NDVI amplitude (p90 - p10) | how much the greenness changes over the year |
    | NDVI variability (std) | how restless the curve is (mowing, harvest, snow) |
    | NDVI summer mean (Jun-Aug) | greenness in high summer |
    | NDWI median | green vs. near infrared, high for water |
    | NDBI median | shortwave infrared vs. near infrared, high for roofs, roads and bare soil |

    ### 2.1 Your feature space

    Two features span a feature space, in which each feature is one axis and each pixel is one point. Below you see about 4,000 random pixels,
    coloured by the land cover map.

    ✏️ Task 2.1 · Choose two features. Which land cover types separate, which overlap? Try at least four pairs and look for the best one.

    The score shows how often a simple classifier gets the land cover right when it only knows your two numbers (100 % = always right).
    The classifier gives each pixel the land cover that is most common among the 5 closest points in the feature space.
    """)


@app.cell(hide_code=True)
def _(FEATURE_NAMES, mo):
    # Menus for the two axes
    metric_x = mo.ui.dropdown(FEATURE_NAMES, value="NDVI median", label="x axis")
    metric_y = mo.ui.dropdown(FEATURE_NAMES, value="NDVI amplitude (p90 - p10)", label="y axis")
    mo.hstack([metric_x, metric_y], justify="start")
    return metric_x, metric_y


@app.cell(hide_code=True)
def _(
    WC_COLOURS,
    WC_NAMES,
    feature_table,
    knn_score,
    metric_x,
    metric_y,
    mo,
    np,
    plt,
    sample,
    show,
):
    # Scatter plot of your two features (one dot per pixel) and the score of the classifier
    _x = sample["features"][metric_x.value]
    _y = sample["features"][metric_y.value]
    _order = np.random.default_rng(2).permutation(len(_x))   # random drawing order, so no type hides behind another
    _fig, _ax = plt.subplots(figsize=(7, 5))
    _ax.scatter(_x[_order], _y[_order], s=6, alpha=0.6, c=[WC_COLOURS[_c] for _c in sample["label"][_order]])
    for _c in sample["classes"]:
        _ax.scatter([], [], s=30, color=WC_COLOURS[_c], label=WC_NAMES[_c])
    _ax.set_xlabel(metric_x.value)
    _ax.set_ylabel(metric_y.value)
    _ax.legend(fontsize=8, frameon=False, loc="best")
    _fig.tight_layout()
    score_two = knn_score(feature_table([metric_x.value, metric_y.value]), sample["label"])
    mo.vstack([show(_fig), mo.md(f"Score with your two features: {score_two:.0%}")])
    return (score_two,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.2 What makes a good feature?

    The classifier only knows the position of the points. It can tell two land cover types apart only if they end up in different parts
    of the feature space. You may have noticed two things.

    * Similar features add little. NDVI median and NDVI summer mean measure almost the same thing, so the points lie on a diagonal line.
    * Other bands open new directions. All NDVI features use only red and near infrared. NDWI and NDBI bring in the green
      and the shortwave infrared band, and that helps with water and built-up areas.

    A good engineered feature comes from your knowledge of the surface and the sensor. Every feature you add is a decision,
    and so is every feature you leave out.

    The cell below gives the classifier all eight features at once. We cannot draw an 8-dimensional space, but the classifier can use it.
    """)


@app.cell(hide_code=True)
def _(FEATURE_NAMES, feature_table, knn_score, mo, sample, score_two):
    # The same classifier with all eight engineered features
    score_eight = knn_score(feature_table(FEATURE_NAMES), sample["label"])
    mo.md(f"""
    | Description of each pixel | Numbers per pixel | Score |
    |:---|:---|:---|
    | Your two features | 2 | {score_two:.0%} |
    | All eight engineered features | 8 | {score_eight:.0%} |
    """)
    return (score_eight,)


@app.cell(hide_code=True)
def _(answers, mo):
    # Text box for your answer
    ans_2 = answers(("Q2", "Which land cover types are still hard to separate, even with all eight features? Which feature would you add?"))
    mo.vstack(list(ans_2.values()))
    return (ans_2,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 3 · What is an embedding? (⏱ 25 min)

    So far you decided how to describe a pixel. Now a model does it.

    An embedding is a list of numbers that describes something. Here it describes the year of one pixel.
    The model TESSERA was trained on millions of Sentinel-2 time series from all over the world.
    It takes all bands and all cloud-free days of a pixel and turns them into a list of 128 numbers.
    Each of these numbers is called a dimension of the embedding.

    Nobody told the model which numbers to compute. During training it learned to give the same pixel the same numbers,
    no matter on which days the satellite happened to see it. To do that, it had to find out by itself what is typical for the year of a pixel.

    > In an embedding, the model decides what matters. You only choose the model.
    > That is why the 128 numbers have no names and no units.

    ### 3.1 One pixel, 128 numbers

    This short code cell takes one pixel and prints its embedding. Change the letter (A to F) and run the cell again with Shift + Enter.
    """)


@app.cell
def _(LETTERS, aoi, np, six_pixels):
    my_letter = "A"
    _row, _col = six_pixels["rowcol"][LETTERS.index(my_letter)]
    my_embedding = aoi["embeddings"][_row, _col]

    print(f"Pixel {my_letter} is described by {len(my_embedding)} numbers:")
    print(np.round(my_embedding, 2))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A long list of numbers is hard to read. Below you see the same pixel described in three ways, by its NDVI curve,
    its eight engineered features (standardised, 0 = average pixel of the area) and its 128 embedding numbers.

    ✏️ Task 3.1 · Look at one pixel. Then add a second pixel, first one that should be similar (the two pixels with the same land cover type),
    then one that is very different. In which description can you explain the difference? In which can you only see it?
    """)


@app.cell(hide_code=True)
def _(LETTERS, mo, six_pixels):
    # Menus for one pixel and a second one to compare
    _opts = {f"{_l} · {_a}": _l for _l, _a in zip(LETTERS, six_pixels["answer"])}
    pix_a = mo.ui.dropdown(_opts, value=list(_opts)[0], label="pixel")
    pix_b = mo.ui.dropdown({"none": "none", **_opts}, value="none", label="compare with")
    mo.hstack([pix_a, pix_b], justify="start")
    return pix_a, pix_b


@app.cell(hide_code=True)
def _(
    FEATURE_NAMES,
    LETTERS,
    MONTH_TICKS,
    aoi,
    eng_z,
    ndvi_series,
    np,
    pix_a,
    pix_b,
    plt,
    show,
    six_pixels,
):
    # One pixel, three descriptions
    _sel = [pix_a.value] + ([pix_b.value] if pix_b.value not in ("none", pix_a.value) else [])
    _cols = ["#0B3D61", "#D9822B"]
    _fig = plt.figure(figsize=(14, 4.6))
    _gs = _fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.6])
    _a0, _a1, _a2 = _fig.add_subplot(_gs[0]), _fig.add_subplot(_gs[1]), _fig.add_subplot(_gs[2])
    _h = 0.8 / len(_sel)
    for _k, (_letter, _col) in enumerate(zip(_sel, _cols)):
        _r, _c = six_pixels["rowcol"][LETTERS.index(_letter)]
        _d, _n = ndvi_series(aoi, _r, _c)
        _a0.plot(_d, _n, "o-", color=_col, ms=3, lw=1.3, label=f"pixel {_letter}")
        _a1.barh(np.arange(len(FEATURE_NAMES)) + (_k - (len(_sel) - 1) / 2) * _h, eng_z[_r, _c], height=_h, color=_col)
        _a2.plot(np.arange(128), aoi["embeddings"][_r, _c], "-", color=_col, lw=1.2)
    _a0.set(ylim=(-0.6, 1.0), ylabel="NDVI", title="NDVI on all clear days")
    _a0.set_xticks(*MONTH_TICKS)
    _a0.legend(fontsize=8, frameon=False)
    _a1.set_yticks(range(len(FEATURE_NAMES)), [_n.split(" (")[0] for _n in FEATURE_NAMES], fontsize=8)
    _a1.invert_yaxis()
    _a1.axvline(0, color="grey", lw=0.8)
    _a1.set(xlabel="standardised value", title="Eight engineered features")
    _a2.axhline(0, color="grey", lw=0.8)
    _a2.set(xlabel="dimension (0 to 127)", ylabel="value (no unit)", title="128 embedding numbers", xlim=(-1, 128))
    _fig.tight_layout()
    show(_fig)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.2 Six pixels as barcodes

    Another way to show an embedding is a barcode, with one row per pixel and one small box per dimension.
    Red means a high value, blue a low value. The row labels show the land cover map.

    ✏️ Task 3.2 · Which rows look alike? Does this fit the land cover? Is there a single dimension that tells you "this is forest"?
    """)


@app.cell(hide_code=True)
def _(LETTERS, np, plt, show, six_pixels):
    # The embeddings of the six pixels as barcodes
    _E = six_pixels["embeddings"]
    _lim = np.percentile(np.abs(_E), 98)
    _fig, _ax = plt.subplots(figsize=(13, 3.2))
    _ax.imshow(_E, cmap="RdBu_r", vmin=-_lim, vmax=_lim, aspect="auto", interpolation="nearest")
    _ax.set_yticks(range(len(LETTERS)), [f"{_l} · {_a}" for _l, _a in zip(LETTERS, six_pixels["answer"])])
    _ax.set_xlabel("dimension (0 to 127)")
    for _s in _ax.spines.values():
        _s.set_visible(False)
    _fig.tight_layout()
    show(_fig)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.3 Proximity · how close are two embeddings?

    Two pixels are close in the embedding if their lists of numbers are similar.
    A common way to measure this is the cosine similarity. You multiply the two lists number by number, add everything up,
    and divide by the length of the two lists. The result is

    * close to 1 when the two pixels have a very similar year,
    * lower when they are different (it can even become negative).

    The short code cell below does exactly this. Change the two letters and run it again with Shift + Enter.
    """)


@app.cell
def _(LETTERS, np, six_pixels):
    first, second = "A", "B"

    e1 = six_pixels["embeddings"][LETTERS.index(first)]
    e2 = six_pixels["embeddings"][LETTERS.index(second)]
    similarity = np.sum(e1 * e2) / (np.linalg.norm(e1) * np.linalg.norm(e2))

    print(f"Cosine similarity of pixel {first} and pixel {second}: {similarity:.2f}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The table below shows the cosine similarity for all pairs of the six pixels at once.

    ✏️ Task 3.3 · Which pair is most similar, which is least similar? Does this match what you saw in the curves in Part 1?
    """)


@app.cell(hide_code=True)
def _(LETTERS, plt, show, six_pixels, unit):
    # Cosine similarity of all pairs of the six pixels
    _U = unit(six_pixels["embeddings"])
    _S = _U @ _U.T
    _labels = [f"{_l} · {_a}" for _l, _a in zip(LETTERS, six_pixels["answer"])]
    _fig, _ax = plt.subplots(figsize=(6.5, 5.2))
    _ax.imshow(_S, cmap="Greens", vmin=0, vmax=1)
    for _i in range(len(_S)):
        for _j in range(len(_S)):
            _ax.text(_j, _i, f"{_S[_i, _j]:.2f}", ha="center", va="center", fontsize=9,
                     color="white" if _S[_i, _j] > 0.7 else "black")
    _ax.set_xticks(range(len(_labels)), _labels, rotation=40, ha="right", fontsize=8)
    _ax.set_yticks(range(len(_labels)), _labels, fontsize=8)
    _ax.set_title("Cosine similarity of the embeddings", fontsize=10)
    for _s in _ax.spines.values():
        _s.set_visible(False)
    _fig.tight_layout()
    show(_fig)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.4 The embedding space · close in the embedding, but far on the ground?

    Just like your two features spanned a feature space in Part 2, the 128 numbers span an embedding space with 128 axes.
    Every pixel is one point in it. We cannot draw 128 axes, so the left plot shows the two directions in which the pixels differ most
    (the first two principal components of a PCA). The right plot shows the same pixels on the map.

    The key idea is that pixels with a similar year end up close to each other in the embedding space, no matter where they are on the ground.
    Two meadows 3 km apart can be neighbours in the embedding space, while a meadow and the roof right next to it are far apart.

    ✏️ Task 3.4 · Choose a pixel. The orange circles are the pixels that are closest to it in the embedding space (highest cosine similarity).
    Where are they on the map? Which land cover types have their own region in the embedding space, which overlap?
    """)


@app.cell(hide_code=True)
def _(LETTERS, mo, six_pixels):
    # Menu for the pixel and slider for the number of closest pixels
    _opts = {f"{_l} · {_a}": _l for _l, _a in zip(LETTERS, six_pixels["answer"])}
    space_letter = mo.ui.radio(_opts, value=list(_opts)[0], label="pixel", inline=True)
    space_n = mo.ui.slider(10, 100, value=40, step=10, label="closest pixels", show_value=True)
    mo.vstack([space_letter, space_n])
    return space_letter, space_n


@app.cell(hide_code=True)
def _(
    LETTERS,
    PCA,
    WC_COLOURS,
    WC_NAMES,
    aoi,
    mo,
    np,
    plt,
    sample,
    show,
    six_pixels,
    space_letter,
    space_n,
    true_colour,
    unit,
):
    # The embedding space (left) and the same pixels on the map (right)
    _pca2 = PCA(n_components=2, random_state=0).fit(sample["embeddings"])
    _xy = _pca2.transform(sample["embeddings"])
    _E = sample["embeddings"]
    _i = LETTERS.index(space_letter.value)
    _ref = six_pixels["embeddings"][_i]
    _ref_xy = _pca2.transform(_ref[None])[0]
    _r0, _c0 = six_pixels["rowcol"][_i]
    _close = np.argsort(-(unit(_E) @ unit(_ref)))[:space_n.value]
    _cols = [WC_COLOURS[_c] for _c in sample["label"]]
    _fig, _axes = plt.subplots(1, 2, figsize=(13, 6))
    _axes[0].scatter(_xy[:, 0], _xy[:, 1], s=5, alpha=0.35, c=_cols)
    _axes[0].scatter(_xy[_close, 0], _xy[_close, 1], s=28, facecolors="none", edgecolors="#D9822B", linewidths=1.3)
    _axes[0].scatter([_ref_xy[0]], [_ref_xy[1]], s=200, marker="x", c="red", linewidths=3)
    for _c in sample["classes"]:
        _axes[0].scatter([], [], s=30, color=WC_COLOURS[_c], label=WC_NAMES[_c])
    _axes[0].legend(fontsize=8, frameon=False, loc="best")
    _axes[0].set(xlabel="principal component 1", ylabel="principal component 2", title="Embedding space")
    _axes[1].imshow(true_colour(aoi))
    _axes[1].scatter(sample["cols"], sample["rows"], s=4, alpha=0.5, c=_cols)
    _axes[1].scatter(sample["cols"][_close], sample["rows"][_close], s=40, facecolors="none", edgecolors="#D9822B", linewidths=1.5)
    _axes[1].scatter([_c0], [_r0], s=200, marker="x", c="red", linewidths=3)
    _axes[1].set_title("The same pixels on the map", fontsize=10)
    _axes[1].axis("off")
    _fig.tight_layout()
    _px = abs(aoi["transform"][0])
    _d_close = np.median(np.hypot(sample["rows"][_close] - _r0, sample["cols"][_close] - _c0)) * _px
    _d_all = np.median(np.hypot(sample["rows"] - _r0, sample["cols"] - _c0)) * _px
    mo.vstack([show(_fig), mo.md(
        f"Median distance on the ground from pixel {space_letter.value}: {_d_close:.0f} m for its closest pixels in the embedding space, "
        f"{_d_all:.0f} m for all pixels. Keep in mind that the left plot shows only 2 of 128 directions, so it cannot show every neighbour correctly.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.5 The embedding as a map

    An embedding can also be shown as a map. You see three pictures of the same area.

    * Sentinel-2 in true colour.
    * Engineered features as RGB, with red = NDBI (built-up), green = NDVI 90th percentile (vegetation) and blue = NDWI (water).
      Here you know what each colour means, because you designed the features.
    * Embedding as RGB. A PCA finds the three directions in which the 128 numbers differ most, and we show them as red, green and blue.
      Same colour means similar embedding. The colours themselves mean nothing, another area would get completely different colours.

    Below the three pictures you see one single number at a time, like one band of a satellite image,
    with one engineered feature on the left and one embedding dimension on the right.

    ✏️ Task 3.5 · (a) Say what a red, a green and a blue pixel is in the engineered RGB. Try the same for two colours of the embedding RGB.
    (b) Look at about five embedding dimensions with the slider. Does any of them show just one land cover type, or do they mix several?
    """)


@app.cell(hide_code=True)
def _(FEATURE_NAMES, mo):
    # Menu for one engineered feature and slider for one embedding dimension
    feat_map = mo.ui.dropdown(FEATURE_NAMES, value="NDVI 90th percentile", label="engineered feature")
    dim_map = mo.ui.slider(0, 127, value=0, label="embedding dimension", show_value=True)
    mo.hstack([feat_map, dim_map], justify="start")
    return dim_map, feat_map


@app.cell(hide_code=True)
def _(PCA, aoi, features_img, np, plt, show, true_colour):
    # Embedding and engineered features of the whole area as RGB, next to Sentinel-2
    _v = aoi["valid"]
    _X = aoi["embeddings"][_v]
    _pca = PCA(n_components=3, random_state=0).fit(_X[np.random.default_rng(0).choice(len(_X), min(20000, len(_X)), replace=False)])
    _pc = _pca.transform(_X)
    emb_rgb = np.full(_v.shape + (3,), 0.5, np.float32)
    for _b in range(3):
        _lo, _hi = np.percentile(_pc[:, _b], [2, 98])
        emb_rgb[..., _b][_v] = np.clip((_pc[:, _b] - _lo) / (_hi - _lo), 0, 1)

    eng_rgb = np.full(_v.shape + (3,), 0.5, np.float32)
    for _b, _k in enumerate(["NDBI median (built-up index)", "NDVI 90th percentile", "NDWI median (water index)"]):
        _f = features_img[_k]
        _ok = np.isfinite(_f)
        _lo, _hi = np.percentile(_f[_ok], [2, 98])
        eng_rgb[..., _b][_ok] = np.clip((_f[_ok] - _lo) / (_hi - _lo), 0, 1)

    # Three pictures of the area
    _fig, _axes = plt.subplots(1, 3, figsize=(14, 5))
    for _ax, _img, _title in zip(_axes, [true_colour(aoi), eng_rgb, emb_rgb],
                                 ["Sentinel-2, true colour", "Engineered: R = NDBI, G = NDVI p90, B = NDWI",
                                  "Embedding: 3 principal components as RGB"]):
        _ax.imshow(_img)
        _ax.set_title(_title, fontsize=10)
        _ax.axis("off")
    _fig.tight_layout()
    show(_fig)
    return (emb_rgb,)


@app.cell(hide_code=True)
def _(aoi, dim_map, feat_map, features_img, np, plt, show):
    # One engineered feature and one embedding dimension as maps
    _fig, _axes = plt.subplots(1, 2, figsize=(11, 5))
    _f = features_img[feat_map.value]
    _im1 = _axes[0].imshow(_f, cmap="viridis", vmin=np.nanpercentile(_f, 2), vmax=np.nanpercentile(_f, 98))
    _axes[0].set_title(feat_map.value, fontsize=10)
    _fig.colorbar(_im1, ax=_axes[0], fraction=0.046, pad=0.03)
    _e = aoi["embeddings"][..., dim_map.value]
    _lim = np.nanpercentile(np.abs(_e), 98)
    _im2 = _axes[1].imshow(_e, cmap="RdBu_r", vmin=-_lim, vmax=_lim)
    _axes[1].set_title(f"Embedding dimension {dim_map.value} (no unit)", fontsize=10)
    _fig.colorbar(_im2, ax=_axes[1], fraction=0.046, pad=0.03)
    for _ax in _axes:
        _ax.axis("off")
    _fig.tight_layout()
    show(_fig)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.6 Which description helps the classifier more?

    Now the same classifier as in Part 2, the same pixels and the same labels. Only the description of the pixel changes.
    To compare with the same number of values, the third row squeezes the 128 embedding numbers into 8 with a PCA.

    Keep in mind that training and test pixels come from the same small area and are often neighbours.
    All scores would be lower in a new region.
    """)


@app.cell(hide_code=True)
def _(PCA, knn_score, mo, sample, score_eight, score_two):
    # Same classifier, same pixels, same labels, only the description changes
    _emb8 = PCA(n_components=8, random_state=0).fit_transform(sample["embeddings"])
    score_emb8 = knn_score(_emb8, sample["label"])
    score_emb128 = knn_score(sample["embeddings"], sample["label"])
    mo.md(f"""
    | Description of each pixel | Designed by | Numbers per pixel | Score |
    |:---|:---|:---|:---|
    | Your two features | you | 2 | {score_two:.0%} |
    | All engineered features | you | 8 | {score_eight:.0%} |
    | Embedding, squeezed to 8 numbers | the model | 8 | {score_emb8:.0%} |
    | Embedding, all numbers | the model | 128 | {score_emb128:.0%} |
    """)
    return (score_emb128,)


@app.cell(hide_code=True)
def _(answers, mo):
    # Text box for your answer
    ans_3 = answers(("Q3", "The embedding is hard to interpret, because you cannot say what a single dimension means. "
                           "Name one task where this does not matter, and one where it does."))
    mo.vstack(list(ans_3.values()))
    return (ans_3,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 4 · Time first, space never? (⏱ 7 min)

    The goal is to see that both descriptions ignore the space around a pixel.

    Your engineered features and the TESSERA embedding are both computed from the time series of one single pixel.
    Neither of them looks at the pixels around it. This is the "time first" view from the theory part.

    ### 4.1 A thought experiment

    On the right, the same pixels are moved to random places. Each pixel keeps its whole year of observations.
    For a pixel-wise description nothing changes, because every pixel gets the same features and the same embedding as before.
    For you as a human almost everything is lost, because fields, rivers, roads and villages are gone.
    """)


@app.cell(hide_code=True)
def _(aoi, emb_rgb, np, plt, show, true_colour):
    # The same pixels in random places, for Sentinel-2 and the embedding map
    _rgb = true_colour(aoi)
    _H, _W = _rgb.shape[:2]
    _perm = np.random.default_rng(42).permutation(_H * _W)
    _fig, _axes = plt.subplots(2, 2, figsize=(10, 10))
    for _row, (_img, _what) in enumerate([(_rgb, "Sentinel-2"), (emb_rgb, "Embedding (3 principal components)")]):
        _axes[_row, 0].imshow(_img)
        _axes[_row, 0].set_title(f"{_what}, our area", fontsize=10)
        _axes[_row, 1].imshow(_img.reshape(-1, 3)[_perm].reshape(_H, _W, 3))
        _axes[_row, 1].set_title(f"{_what}, the same pixels shuffled", fontsize=10)
    for _ax in _axes.ravel():
        _ax.axis("off")
    _fig.tight_layout()
    show(_fig)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.2 Does space carry information?

    We add two simple spatial features, computed from a window of 5 × 5 pixels (50 m × 50 m) around each pixel.
    The first is the average NDVI median of the neighbours (is the pixel surrounded by green or by grey?).
    The second is how much it varies (a village is a patchwork, a forest or a lake is smooth).

    Then we compute the scores for the real area and for the shuffled area. In the shuffled area the spatial features describe random neighbours.

    ✏️ Task 4.2 · Look at the first row first. How much do the neighbours alone know about a pixel, and what is left after shuffling?
    Then compare with the pixel-wise rows.
    """)


@app.cell(hide_code=True)
def _(
    FEATURE_NAMES,
    aoi,
    feature_table,
    features_img,
    knn_score,
    mo,
    np,
    sample,
    score_eight,
    score_emb128,
):
    # Spatial features in the real and in the shuffled area, and the scores
    from scipy.ndimage import uniform_filter

    def _spatial_features(img, size=5):
        filled = np.where(np.isfinite(img), img, np.nanmean(img))
        mean = uniform_filter(filled, size)
        sq = uniform_filter(filled ** 2, size)
        return mean, np.sqrt(np.maximum(sq - mean ** 2, 0))

    _H, _W = aoi["valid"].shape
    _flat = sample["rows"] * _W + sample["cols"]
    _base = features_img["NDVI median"]
    _m_real, _t_real = _spatial_features(_base)
    _perm = np.random.default_rng(42).permutation(_H * _W)
    _inv = np.argsort(_perm)                          # where each pixel ends up after shuffling
    _m_shuf, _t_shuf = _spatial_features(_base.ravel()[_perm].reshape(_H, _W))
    _sp_real = np.column_stack([_m_real.ravel()[_flat], _t_real.ravel()[_flat]])
    _sp_shuf = np.column_stack([_m_shuf.ravel()[_inv[_flat]], _t_shuf.ravel()[_inv[_flat]]])
    _eng = feature_table(FEATURE_NAMES)
    _emb = sample["embeddings"]
    _y = sample["label"]
    with mo.status.spinner(title="Computing the scores ..."):
        _rows = [
            ("Only the 2 spatial features", knn_score(_sp_real, _y), knn_score(_sp_shuf, _y)),
            ("Engineered features (pixel-wise)", score_eight, score_eight),
            ("Embedding (pixel-wise)", score_emb128, score_emb128),
            ("Engineered + 2 spatial features", knn_score(np.column_stack([_eng, _sp_real]), _y), knn_score(np.column_stack([_eng, _sp_shuf]), _y)),
            ("Embedding + 2 spatial features", knn_score(np.column_stack([_emb, _sp_real]), _y), knn_score(np.column_stack([_emb, _sp_shuf]), _y)),
        ]
    mo.md("| Description | Score, real area | Score, shuffled area |\n|:---|:---|:---|\n" +
          "\n".join(f"| {_n} | {_a:.0%} | {_b:.0%} |" for _n, _a, _b in _rows))
    return


@app.cell(hide_code=True)
def _(answers, mo):
    # Text box for your answer
    ans_4 = answers(("Q4", "Why do the pixel-wise scores not change when the pixels are shuffled? "
                           "What would an embedding model have to look at to also learn from space?"))
    mo.vstack(list(ans_4.values()))
    return (ans_4,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 5 · Your turn: find look-alikes (⏱ 15 min, on your own)

    A typical use of embeddings is similarity search. You point at one place, and the computer finds all places in the area
    with the most similar description. No labels are needed. You now compare two ways to search.

    * With engineered features, you choose which features count.
    * With the embedding, the model decides.

    How to use the tool below

    * Choose a place with the two sliders (row and column). The small map shows where you are (red cross). The grid lines help you to find places.
    * Choose which engineered features the search may use, and how many look-alikes it should find.
    * You get the found pixels on the map for both searches, their NDVI curves, and a small table
      with the share of found pixels that have the same land cover as your place, and their distance from it.
      Pixels closer than 50 m to your place are left out, because they usually belong to the same field or roof.

    ✏️ Tasks

    5.1 Choose three places of different kinds (for example a forest, a meadow, a village, the river).
    For each place, write down the land cover and the numbers from the table for both searches.

    5.2 Choose one of your places and change the selection of engineered features.
    Can you find a set of features that finds look-alikes as good as the embedding? Which features did you need?

    5.3 Find one place where the embedding finds something surprising (another land cover, or curves that look different).
    Describe it and give a possible reason.

    5.4 In two or three sentences, what did the embedding do better, and what did your engineered features do better?
    """)


@app.cell(hide_code=True)
def _(FEATURE_NAMES, aoi, mo, six_pixels):
    # Sliders for the place, menu for the features and slider for the number of look-alikes
    _start = next((_i for _i, _a in enumerate(six_pixels["answer"]) if _a == "Meadow / grassland"), 0)
    _r0, _c0 = six_pixels["rowcol"][_start]
    my_row = mo.ui.slider(0, aoi["H"] - 1, value=_r0, label="row", show_value=True, full_width=True)
    my_col = mo.ui.slider(0, aoi["W"] - 1, value=_c0, label="column", show_value=True, full_width=True)
    my_features = mo.ui.multiselect(FEATURE_NAMES, value=FEATURE_NAMES, label="engineered features used for the search")
    my_n = mo.ui.slider(5, 50, value=20, step=5, label="number of look-alikes", show_value=True)
    mo.vstack([my_row, my_col, my_features, my_n])
    return my_col, my_features, my_n, my_row


@app.cell(hide_code=True)
def _(WC_NAMES, aoi, mo, my_col, my_row, np, plt, show, true_colour):
    # Small map with your place
    _fig, _ax = plt.subplots(figsize=(4.6, 4.6))
    _ax.imshow(true_colour(aoi))
    _ax.set_xticks(np.arange(0, aoi["W"], 50))
    _ax.set_yticks(np.arange(0, aoi["H"], 50))
    _ax.grid(color="white", alpha=0.4, lw=0.6)
    _ax.tick_params(labelsize=7)
    _ax.set_xlabel("column", fontsize=8)
    _ax.set_ylabel("row", fontsize=8)
    _ax.scatter([my_col.value], [my_row.value], s=160, marker="x", c="red", linewidths=2.5)
    _wc = aoi["worldcover"]
    _here = WC_NAMES.get(int(_wc[my_row.value, my_col.value]), "?") if _wc is not None else "?"
    mo.hstack([show(_fig), mo.md(f"Your place: row {my_row.value}, column {my_col.value}.\n\nLand cover map: {_here}")],
              justify="start", align="center")
    return


@app.cell(hide_code=True)
def _(
    FEATURE_NAMES,
    MONTH_TICKS,
    WC_NAMES,
    aoi,
    emb_rgb,
    eng_valid,
    eng_z,
    mo,
    my_col,
    my_features,
    my_n,
    my_row,
    ndvi_series,
    np,
    plt,
    show,
    true_colour,
    unit,
):
    # Search the whole area for the most similar pixels, once with your engineered features and once with the embedding
    mo.stop(len(my_features.value) == 0, mo.md("Choose at least one engineered feature."))
    _r0, _c0 = my_row.value, my_col.value
    mo.stop(not eng_valid[_r0, _c0], mo.md("This pixel has no data. Choose another place."))

    def _search(score, n, skip=5):
        score = score.copy()
        score[max(_r0 - skip, 0):_r0 + skip + 1, max(_c0 - skip, 0):_c0 + skip + 1] = -np.inf
        best = np.argsort(score.ravel())[::-1][:n]
        return np.unravel_index(best, score.shape)

    _idx = [FEATURE_NAMES.index(_f) for _f in my_features.value]
    _z = np.nan_to_num(eng_z[..., _idx])
    _s_eng = -np.linalg.norm(_z - _z[_r0, _c0], axis=-1)          # small distance = similar
    _s_eng[~eng_valid] = -np.inf
    _emb = unit(np.nan_to_num(aoi["embeddings"]))
    _s_emb = _emb @ _emb[_r0, _c0]                                 # cosine similarity
    _s_emb[~aoi["valid"]] = -np.inf
    _found = {"Engineered features": _search(_s_eng, my_n.value), "Embedding": _search(_s_emb, my_n.value)}

    _wc = aoi["worldcover"]
    _px = abs(aoi["transform"][0])
    _fig, _axes = plt.subplots(2, 2, figsize=(12, 10), gridspec_kw=dict(height_ratios=[1.25, 1]))
    _summary = []
    for _k, ((_name, (_rows, _cols)), _bg, _col) in enumerate(zip(_found.items(), [true_colour(aoi), emb_rgb], ["#D9822B", "#FFFFFF"])):
        _ax = _axes[0, _k]
        _ax.imshow(_bg)
        _ax.scatter(_cols, _rows, s=40, facecolors="none", edgecolors=_col, linewidths=1.5)
        _ax.scatter([_c0], [_r0], s=160, marker="x", c="red", linewidths=2.5)
        _ax.set_title(f"{_name}: {len(_rows)} look-alikes" + (" (on the embedding map)" if _k else ""), fontsize=10)
        _ax.axis("off")
        _ax2 = _axes[1, _k]
        for _r, _c in zip(_rows, _cols):
            _d, _n = ndvi_series(aoi, _r, _c)
            _ax2.plot(_d, _n, "-", color="#D9822B", alpha=0.3, lw=1)
        _d, _n = ndvi_series(aoi, _r0, _c0)
        _ax2.plot(_d, _n, "o-", color="red", lw=2, ms=3, label="your place")
        _ax2.set(ylim=(-0.6, 1.0), ylabel="NDVI", title=f"NDVI of the look-alikes ({_name.lower()})")
        _ax2.set_xticks(*MONTH_TICKS)
        _ax2.legend(fontsize=8, frameon=False)
        _same = np.mean(_wc[_rows, _cols] == _wc[_r0, _c0]) if _wc is not None else np.nan
        _dist = np.median(np.hypot(_rows - _r0, _cols - _c0)) * _px
        _summary.append(f"| {_name} | {_same:.0%} | {_dist:.0f} m |")
    _fig.tight_layout()
    _ref_class = WC_NAMES.get(int(_wc[_r0, _c0]), "?") if _wc is not None else "?"
    mo.vstack([
        mo.md(f"Your place: land cover map says {_ref_class}.\n\n"
              "| Search with | Same land cover as your place | Median distance from your place |\n|:---|:---|:---|\n" + "\n".join(_summary)),
        show(_fig),
    ])
    return


@app.cell(hide_code=True)
def _(answers, mo):
    # Text boxes for your answers
    ans_5 = answers(("5.1", "Three places: land cover, and the table numbers for both searches"),
                    ("5.2", "A set of engineered features that works as well as the embedding?"),
                    ("5.3", "A surprising result of the embedding, and a possible reason"),
                    ("5.4", "What did the embedding do better, what did your features do better?"), rows=4)
    mo.vstack(list(ans_5.values()))
    return (ans_5,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 6 · Wrap-up (⏱ 5 min, together)

    We discuss this together. Fill in a few keywords before, so you are ready.
    """)


@app.cell(hide_code=True)
def _(SAVED_ANSWERS, mo, save_answer):
    # Small table for keywords
    _rows = ["Who decides what matters?", "Does each number have a meaning?", "Can you explain a wrong result?",
             "Does it use the space around a pixel?", "When would you use it?"]
    _keys = [f"6: {_r} | {_c}" for _r in _rows for _c in ("engineered features", "embedding")]
    synthesis_table = mo.ui.dictionary({_k: mo.ui.text(value=SAVED_ANSWERS.get(_k, ""), placeholder="keywords", full_width=True,
                                                       on_change=lambda v, k=_k: save_answer(k, v)) for _k in _keys})
    _grid = [mo.hstack([mo.md(" "), mo.md("Engineered features"), mo.md("Embedding")], widths=[1.3, 1, 1])]
    for _r in _rows:
        _grid.append(mo.hstack([mo.md(_r), synthesis_table[f"6: {_r} | engineered features"],
                                synthesis_table[f"6: {_r} | embedding"]], widths=[1.3, 1, 1], align="center"))
    mo.vstack(_grid)
    return (synthesis_table,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Outlook · the next session

    Next time we stay with embeddings, but move from single pixels to whole maps and through time.
    You will group an area into map units without any labels, and compare the embeddings of two years (2018 and 2024)
    in the Lesachtal in Carinthia, where the storm Vaia threw large areas of forest in October 2018.
    The guiding question is what a change in the embedding tells us, and what it does not.

    Before you leave, download your answers with the button below (or with cell 3 of the Colab launcher).
    Colab forgets everything when the session ends.
    """)


@app.cell(hide_code=True)
def _(answers_text, mo):
    # Button to download all your answers as a text file
    mo.download(data=lambda: answers_text().encode("utf8"), filename="my_answers.md", label="Download my answers")
    return


if __name__ == "__main__":
    app.run()
