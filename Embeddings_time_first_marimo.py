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
    | 1 | Engineered features: build your own feature space | 15 min |
    | 2 | What is an embedding? | 30 min |
    | 3 | Time first, space never? | 7 min |
    | 4 | Your turn: find look-alikes (on your own) | 15 min |
    | 5 | Wrap-up together | 5 min |

    Sections marked "optional" can be skipped if time is short.

    How to work with this notebook

    * This is a marimo notebook. It computes all cells by itself when it opens. Loading the data takes about a minute.
    * Menus and sliders are live. When you change one, every figure and number that depends on it updates automatically.
    * Most code is hidden because it only draws plots. The first line of each code cell and the text above it say what happens.
      If you are curious, move the mouse over a cell and click the eye symbol to show the whole code.
    * A few short code cells are fully visible on purpose, so you can see how an embedding is used in Python.
      You can change them and run them again with Shift + Enter.
    * ✏️ marks a task, 💬 marks a question. Type your answers into the text boxes. They are saved automatically.
    * Work in pairs in Parts 1 to 3, and on your own in Part 4.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Setup

    The two cells below load the Python packages and our helper functions, download the data file (if it is not there yet)
    and prepare everything for the parts below. Wait until you see "Data loaded".

    The data file contains

    * Sentinel-2 surface reflectance for 2024, with the two least cloudy days of every month and clouds masked,
    * TESSERA embeddings, computed from exactly these Sentinel-2 data with the TESSERA model (University of Cambridge),
    * ESA WorldCover, a land cover map with 10 m pixels. We use it as reference, but it is not perfect either.
    """)


@app.cell(hide_code=True)
def _():
    # Load the Python packages and our helper functions
    import io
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
                         "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11,
                         "axes.titlesize": 12, "axes.labelsize": 11})

    MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    MONTH_TICKS = ([15 + 30.4 * _i for _i in range(12)], [_m[0] for _m in MONTHS])

    # ESA WorldCover classes and their official colours (grassland a bit darker, so you can see it on white)
    WC_NAMES = {10: "Tree cover", 20: "Shrubland", 30: "Grassland", 40: "Cropland", 50: "Built-up",
                60: "Bare / sparse", 70: "Snow / ice", 80: "Water", 90: "Wetland", 95: "Mangroves", 100: "Moss / lichen"}
    WC_COLOURS = {10: "#006400", 20: "#FFBB22", 30: "#C9C93A", 40: "#F096FF", 50: "#FA0000",
                  60: "#B4B4B4", 70: "#A0A0F0", 80: "#0064C8", 90: "#0096A0", 95: "#00CF75", 100: "#FAE6A0"}
    # the five example pixels: their name and the WorldCover class they are taken from
    EXAMPLE_TYPES = {"Forest": 10, "Meadow": 30, "Field": 40, "Built-up": 50, "Water": 80}
    PIXEL_COLOURS = {"Forest": "#1B7837", "Meadow": "#A6A61E", "Field": "#C051C9", "Built-up": "#D7301F", "Water": "#2166AC"}

    DATA_FILE = "aoi_salzburg_anif_2024.npz"
    DATA_URL = "https://github.com/MandLisa/Teaching_DE_BigEarthData/releases/download/data-v1/aoi_salzburg_anif_2024.npz"


    def show(fig, dpi=150, photo=False):
        """Show a matplotlib figure in sharp quality (PNG for plots, high-quality JPG for figures with images)."""
        _buf = io.BytesIO()
        if photo:
            fig.savefig(_buf, format="jpg", dpi=dpi, bbox_inches="tight", pil_kwargs={"quality": 93})
        else:
            fig.savefig(_buf, format="png", dpi=dpi, bbox_inches="tight")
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


    def knn_accuracy(X, y):
        """Balanced accuracy of a k-nearest-neighbour classifier (k = 5), tested with 5-fold cross-validation.
        The features are scaled first, so that every feature counts the same."""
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


    def answers_text():
        """All answers as readable text."""
        return "# My answers\n\n" + "\n\n".join(f"{_k} = {_v}" for _k, _v in SAVED_ANSWERS.items() if _v.strip()) + "\n"


    def save_answer(key, value):
        """Save one answer to my_answers.json and my_answers.md (called every time you change an answer)."""
        SAVED_ANSWERS[key] = value
        with open(ANSWERS_FILE, "w") as _f:
            json.dump(SAVED_ANSWERS, _f, indent=1, ensure_ascii=False)
        with open("my_answers.md", "w", encoding="utf8") as _f:
            _f.write(answers_text())


    def answers(*questions, rows=3):
        """Text boxes for your answers. questions: ("Q1", "label"), ..."""
        return mo.ui.dictionary({key: mo.ui.text_area(value=SAVED_ANSWERS.get(key, ""), label=f"💬 {key} · {label}",
                                                      placeholder="your answer", rows=rows, full_width=True,
                                                      on_change=lambda v, key=key: save_answer(key, v))
                                 for key, label in questions})


    def answer_grid(prefix, rows, cols):
        """A small table of text boxes to fill in. Returns the boxes (they must be stored in a variable)."""
        return mo.ui.dictionary({f"{prefix} | {r} | {c}": mo.ui.text(value=SAVED_ANSWERS.get(f"{prefix} | {r} | {c}", ""),
                                                                    full_width=True,
                                                                    on_change=lambda v, k=f"{prefix} | {r} | {c}": save_answer(k, v))
                                 for r in rows for c in cols})


    def grid_layout(grid, prefix, rows, cols, corner=""):
        """Arrange the boxes of answer_grid as a table."""
        _w = [1] + [1.4] * len(cols)
        _lines = [mo.hstack([mo.md(corner)] + [mo.md(c) for c in cols], widths=_w)]
        for r in rows:
            _lines.append(mo.hstack([mo.md(r)] + [grid[f"{prefix} | {r} | {c}"] for c in cols], widths=_w, align="center"))
        return mo.vstack(_lines)
    return (
        DATA_FILE,
        DATA_URL,
        EXAMPLE_TYPES,
        MONTH_TICKS,
        PCA,
        PIXEL_COLOURS,
        SAVED_ANSWERS,
        WC_COLOURS,
        WC_NAMES,
        answer_grid,
        answers,
        answers_text,
        grid_layout,
        knn_accuracy,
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
    EXAMPLE_TYPES,
    load_aoi,
    mo,
    ndvi,
    np,
    os,
    urllib,
    warnings,
):
    # Load the data and prepare the five example pixels, the engineered features and a sample of 4,000 pixels
    if not os.path.exists(DATA_FILE):
        with mo.status.spinner(title="Downloading the data file ..."):
            urllib.request.urlretrieve(DATA_URL, DATA_FILE)
    with mo.status.spinner(title="Loading the data ..."):
        aoi = load_aoi(DATA_FILE)

    # Five example pixels, one per land cover type, each in the middle of a patch of the same type
    def _pick_pixels(seed=3, min_dist=40):
        rng = np.random.default_rng(seed)
        wc = aoi["worldcover"]
        H, W = aoi["valid"].shape
        enough = aoi["valid"] & (aoi["valid_counts"] >= np.percentile(aoi["valid_counts"], 25))

        def pure(r):
            ok = np.zeros((H, W), bool)
            ok[r:H - r, r:W - r] = True
            for dr in range(-r, r + 1):
                for dc in range(-r, r + 1):
                    ok[r:H - r, r:W - r] &= wc[r + dr:H - r + dr, r + dc:W - r + dc] == wc[r:H - r, r:W - r]
            return ok

        picks = {}
        for name, code in EXAMPLE_TYPES.items():
            for radius in (3, 2, 1):   # narrow things like rivers need a smaller window
                rr, cc = np.nonzero(pure(radius) & enough & (wc == code))
                far = [i for i in rng.permutation(len(rr))
                       if all(np.hypot(rr[i] - r0, cc[i] - c0) >= min_dist for r0, c0 in picks.values())]
                if far:
                    picks[name] = (int(rr[far[0]]), int(cc[far[0]]))
                    break
        return picks

    PIXELS = _pick_pixels()                       # name -> (row, column)
    PIXEL_NAMES = list(PIXELS)
    PIXEL_EMB = {_n: aoi["embeddings"][_r, _c] for _n, (_r, _c) in PIXELS.items()}

    # Engineered features for every pixel, each computed from the clear observations of this one pixel
    def _engineered_features():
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
        features_img = _engineered_features()
    FEATURE_NAMES = list(features_img)

    # Scaled features (used for the similarity search in Part 4, so that every feature counts the same)
    _stack = np.stack([features_img[k] for k in FEATURE_NAMES], axis=-1)
    eng_z = (_stack - np.nanmean(_stack, axis=(0, 1))) / np.nanstd(_stack, axis=(0, 1))
    eng_valid = aoi["valid"] & np.isfinite(eng_z).all(axis=-1)

    # About 4,000 random pixels with a land cover label, for the scatter plots and the accuracies
    def _make_sample(n=4000, seed=0, min_class=40):
        rng = np.random.default_rng(seed)
        ok = eng_valid & (aoi["valid_counts"] >= 5) & (aoi["worldcover"] > 0)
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
        PIXELS,
        PIXEL_EMB,
        PIXEL_NAMES,
        aoi,
        eng_valid,
        eng_z,
        feature_table,
        features_img,
        sample,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 1 · Engineered features (⏱ 15 min)

    Every pixel has a time series. Below you see the NDVI of five pixels with different land cover on every cloud-free day of 2024.
    Each curve is the NDVI time series of one pixel. This is exactly what a "time first" analysis works with,
    one pixel and its values through time, but nothing around it.

    Take a minute and compare the curves. Forests stay green for a long time and change slowly.
    Meadows are cut several times, so their NDVI drops and recovers. Fields have one sharp peak (growing, then harvest).
    Water stays around or below zero, and roofs and roads stay low all year. In winter, snow also pushes the NDVI down to about zero.
    """)


@app.cell(hide_code=True)
def _(MONTH_TICKS, PIXELS, PIXEL_COLOURS, aoi, ndvi_series, plt, show):
    # The NDVI time series of the five example pixels
    _fig, _axes = plt.subplots(1, 5, figsize=(15, 3.4), sharey=True)
    for _ax, (_name, (_r, _c)) in zip(_axes, PIXELS.items()):
        _doy, _nd = ndvi_series(aoi, _r, _c)
        _ax.axhline(0, color="#DDDDDD", lw=0.8)
        _ax.plot(_doy, _nd, "o-", color=PIXEL_COLOURS[_name], ms=4, lw=1.5)
        _ax.set_title(_name)
        _ax.set_ylim(-0.6, 1.0)
        _ax.set_xticks(*MONTH_TICKS)
    _axes[0].set_ylabel("NDVI")
    _fig.tight_layout()
    show(_fig)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 1.1 Describing a time series with a few numbers

    Reading curves by eye does not work for millions of pixels. The classic way is to describe the NDVI time series of each pixel
    (one curve in the plot above) with a few numbers that you design yourself. Each number has a name and a clear meaning.
    We call them engineered features.

    /// admonition | Note
        type: info

    In feature engineering, the human decides what matters, namely the bands, the index, the statistic and the time window.
    Everything you did not think of is not in the description.
    ///

    The notebook has computed eight such features for every pixel of the area.

    | Feature | What it measures |
    |:---|:---|
    | NDVI 10th / 50th (median) / 90th percentile | how green the pixel is on its "bad", typical and "good" days |
    | NDVI amplitude (p90 - p10) | how much the greenness changes over the year |
    | NDVI variability (std) | how restless the curve is (mowing, harvest, snow) |
    | NDVI summer mean (Jun-Aug) | greenness in high summer |
    | NDWI median | green vs. near infrared, high for water |
    | NDBI median | shortwave infrared vs. near infrared, high for roofs, roads and bare soil |

    ### 1.2 Your feature space (✏️ 5 min on your own)

    Features span a feature space, in which every feature is one axis and every pixel is one point.
    With two features this is a flat plot. With three features it would be a cube, and with eight features an 8-dimensional space.
    We cannot draw that any more, but a computer can work with it just as well.
    Below you see the space of two features with about 4,000 random pixels, coloured by the land cover map.

    How well do your two features separate the land cover types? We test it with a simple classifier, k nearest neighbours.
    To classify a pixel, it looks for the 5 pixels that are closest to it in the feature space and takes their most common land cover.
    We test it fairly. The pixels are split into five groups, the classifier learns from four groups and is tested on the fifth,
    and this is repeated until every group was tested once. The result is the accuracy, the share of correctly classified pixels,
    averaged over the land cover types so that rare types count as much as common ones (balanced accuracy, 100 % = always right).

    ✏️ Task 1.2 · Try at least four pairs of features and fill in the table below the plot. Look for the best pair.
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
    knn_accuracy,
    metric_x,
    metric_y,
    mo,
    np,
    plt,
    sample,
    show,
):
    # Scatter plot of your two features (one dot per pixel) and the accuracy of the classifier
    _x = sample["features"][metric_x.value]
    _y = sample["features"][metric_y.value]
    _order = np.random.default_rng(2).permutation(len(_x))   # random drawing order, so no type hides behind another
    _fig, _ax = plt.subplots(figsize=(7.5, 5.2))
    _ax.scatter(_x[_order], _y[_order], s=7, alpha=0.6, c=[WC_COLOURS[_c] for _c in sample["label"][_order]])
    for _c in sample["classes"]:
        _ax.scatter([], [], s=30, color=WC_COLOURS[_c], label=WC_NAMES[_c])
    _ax.set_xlabel(metric_x.value)
    _ax.set_ylabel(metric_y.value)
    _ax.legend(fontsize=9, frameon=False, loc="best")
    _fig.tight_layout()
    acc_two = knn_accuracy(feature_table([metric_x.value, metric_y.value]), sample["label"])
    mo.vstack([show(_fig), mo.md(f"Accuracy with these two features: {acc_two:.0%}")])
    return (acc_two,)


@app.cell(hide_code=True)
def _(answer_grid, grid_layout, mo):
    # Table for your feature pairs
    _rows = ["Pair 1", "Pair 2", "Pair 3", "Pair 4"]
    _cols = ["x axis", "y axis", "accuracy", "separates well / overlaps"]
    grid_pairs = answer_grid("1.2", _rows, _cols)
    mo.vstack([mo.md("✏️ Your feature pairs"), grid_layout(grid_pairs, "1.2", _rows, _cols)])
    return (grid_pairs,)


@app.cell(hide_code=True)
def _(answers, mo):
    # Text box for your answer
    ans_12 = answers(("1.2", "Your best pair probably uses two different kinds of information. Why does a pair of very similar features "
                             "(for example NDVI median and NDVI summer mean) help less?"))
    mo.vstack(list(ans_12.values()))
    return (ans_12,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 1.3 All eight features together

    Similar features add little, because the points then lie on a diagonal line and the second axis brings hardly any new information.
    Features from other bands open new directions. All NDVI features use only red and near infrared, while NDWI and NDBI
    bring in the green and the shortwave infrared band, and that helps with water and built-up areas.

    The cell below gives the same classifier all eight features at once.
    """)


@app.cell(hide_code=True)
def _(FEATURE_NAMES, acc_two, feature_table, knn_accuracy, mo, sample):
    # The same classifier with all eight engineered features
    acc_eight = knn_accuracy(feature_table(FEATURE_NAMES), sample["label"])
    mo.md(f"""
    | Description of each pixel | Features per pixel | Accuracy |
    |:---|:---|:---|
    | Your two features | 2 | {acc_two:.0%} |
    | All eight engineered features | 8 | {acc_eight:.0%} |
    """)
    return (acc_eight,)


@app.cell(hide_code=True)
def _(answers, mo):
    # Text box for your answer
    ans_13 = answers(("1.3", "Which land cover types are probably still hard to separate, even with all eight features? Which feature would you add?"))
    mo.vstack(list(ans_13.values()))
    return (ans_13,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 2 · What is an embedding? (⏱ 30 min)

    So far you decided how to describe a pixel. Now a model does it.

    An embedding is a list of numbers that describes something, here the year of one pixel.
    The model TESSERA was trained on millions of Sentinel-1 and Sentinel-2 time series from all over the world.
    It takes all bands and all cloud-free days of a pixel and turns them into a list of 128 numbers.
    Each of these numbers is called a dimension of the embedding. TESSERA can use both satellites, but our embeddings were computed from Sentinel-2 only,
    so they use exactly the same data as your engineered features.

    Nobody told the model which numbers to compute. During training it learned to give the same pixel the same numbers,
    no matter on which days the satellite happened to see it. To do that, it had to find out by itself what is typical for the year of a pixel.

    /// admonition | Note
        type: info

    In an embedding, the model decides what matters. You only choose the model.
    That is why the 128 numbers have no names and no units.
    ///

    ### 2.1 One pixel, 128 numbers

    Choose a pixel in the menu. The short code cell below it takes the embedding of this pixel from the data and prints it.
    It updates by itself when you choose another pixel.
    """)


@app.cell(hide_code=True)
def _(PIXEL_NAMES, mo):
    # Menu for the code cell below
    code_pixel = mo.ui.dropdown(PIXEL_NAMES, value="Forest", label="pixel")
    code_pixel
    return (code_pixel,)


@app.cell
def _(PIXELS, aoi, code_pixel, np):
    # Take the pixel chosen in the menu above and print its embedding
    row, col = PIXELS[code_pixel.value]
    my_embedding = aoi["embeddings"][row, col]

    print(f"The {code_pixel.value} pixel is described by {len(my_embedding)} numbers")
    print(np.round(my_embedding, 2))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A long list of numbers is hard to read. Below you see one pixel described in three ways,
    by its NDVI time series, by its eight engineered features and by its 128 embedding numbers.
    Choose a second pixel to compare.
    """)


@app.cell(hide_code=True)
def _(PIXEL_NAMES, mo):
    # Menus for one pixel and a second one to compare
    pix_a = mo.ui.dropdown(PIXEL_NAMES, value="Forest", label="pixel")
    pix_b = mo.ui.dropdown(["none"] + PIXEL_NAMES, value="Meadow", label="compare with")
    mo.hstack([pix_a, pix_b], justify="start")
    return pix_a, pix_b


@app.cell(hide_code=True)
def _(
    FEATURE_NAMES,
    MONTH_TICKS,
    PIXELS,
    PIXEL_COLOURS,
    aoi,
    features_img,
    ndvi_series,
    np,
    pix_a,
    pix_b,
    plt,
    show,
):
    # One pixel, three descriptions
    _sel = [pix_a.value] + ([pix_b.value] if pix_b.value not in ("none", pix_a.value) else [])
    _fig = plt.figure(figsize=(15, 4.8))
    _gs = _fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.6])
    _a0, _a1, _a2 = _fig.add_subplot(_gs[0]), _fig.add_subplot(_gs[1]), _fig.add_subplot(_gs[2])
    _h = 0.8 / len(_sel)
    for _k, _name in enumerate(_sel):
        _r, _c = PIXELS[_name]
        _col = PIXEL_COLOURS[_name]
        _d, _n = ndvi_series(aoi, _r, _c)
        _a0.plot(_d, _n, "o-", color=_col, ms=3, lw=1.5, label=_name)
        _vals = [features_img[f][_r, _c] for f in FEATURE_NAMES]
        _a1.barh(np.arange(len(FEATURE_NAMES)) + (_k - (len(_sel) - 1) / 2) * _h, _vals, height=_h, color=_col)
        _a2.plot(np.arange(128), aoi["embeddings"][_r, _c], "-", color=_col, lw=1.4)
    _a0.set(ylim=(-0.6, 1.0), ylabel="NDVI", title="NDVI time series")
    _a0.set_xticks(*MONTH_TICKS)
    _a0.legend(fontsize=9, frameon=False)
    _a1.set_yticks(range(len(FEATURE_NAMES)), [_n.split(" (")[0] for _n in FEATURE_NAMES], fontsize=9)
    _a1.invert_yaxis()
    _a1.axvline(0, color="grey", lw=0.8)
    _a1.set(xlim=(-1, 1), xlabel="feature value", title="Eight engineered features")
    _a2.axhline(0, color="grey", lw=0.8)
    _a2.set(xlabel="dimension (0 to 127)", ylabel="value (no unit)", title="128 embedding numbers", xlim=(-1, 128))
    _fig.tight_layout()
    show(_fig)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    How to read this figure

    * Left, the NDVI time series. You can see and explain the difference, for example "the forest stays green longer than the meadow".
    * Middle, the eight engineered features. All of them are indices between -1 and 1. Every bar has a name,
      so you can say why two pixels differ, for example "the water pixel has a negative NDVI median and a high NDWI".
    * Right, the 128 embedding numbers. You see where the two lines differ, but no dimension has a name,
      so you cannot say what the difference means. Pay attention to the size of the differences, not to single wiggles.

    ✏️ Task 2.1 · Compare a similar pair (for example Meadow and Field) and a very different pair (for example Forest and Water).
    In which description can you explain the difference, in which can you only see it?
    """)


@app.cell(hide_code=True)
def _(answers, mo):
    # Text box for your answer
    ans_21 = answers(("2.1", "Where can you explain the difference, where can you only see it?"))
    mo.vstack(list(ans_21.values()))
    return (ans_21,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.2 Proximity · how close are two embeddings? (✏️ 7 min on your own)

    Another way to show embeddings is a barcode, with one row per pixel and one small box per dimension.
    Red means a high value, blue a low value.
    """)


@app.cell(hide_code=True)
def _(PIXEL_EMB, PIXEL_NAMES, np, plt, show):
    # The embeddings of the five example pixels as barcodes
    _E = np.stack([PIXEL_EMB[_n] for _n in PIXEL_NAMES])
    _lim = np.percentile(np.abs(_E), 98)
    _fig, _ax = plt.subplots(figsize=(14, 2.8))
    _im = _ax.imshow(_E, cmap="RdBu_r", vmin=-_lim, vmax=_lim, aspect="auto", interpolation="nearest")
    _ax.set_yticks(range(len(PIXEL_NAMES)), PIXEL_NAMES)
    _ax.set_xlabel("dimension (0 to 127)")
    for _s in _ax.spines.values():
        _s.set_visible(False)
    _fig.colorbar(_im, ax=_ax, fraction=0.02, pad=0.01, label="value")
    _fig.tight_layout()
    show(_fig)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Two pixels are close in the embedding if their lists of numbers are similar.
    A common way to measure this is the cosine similarity. You multiply the two lists number by number, add everything up,
    and divide by the length of the two lists. The result is close to 1 when two pixels have a very similar year,
    and lower when they are different (it can even become negative).

    The short code cell below does exactly this for the two pixels you choose in the menus.
    """)


@app.cell(hide_code=True)
def _(PIXEL_NAMES, mo):
    # Menus for the code cell below
    first_pixel = mo.ui.dropdown(PIXEL_NAMES, value="Meadow", label="first pixel")
    second_pixel = mo.ui.dropdown(PIXEL_NAMES, value="Field", label="second pixel")
    mo.hstack([first_pixel, second_pixel], justify="start")
    return first_pixel, second_pixel


@app.cell
def _(PIXEL_EMB, first_pixel, np, second_pixel):
    # Cosine similarity of the two pixels chosen in the menus above
    e1 = PIXEL_EMB[first_pixel.value]
    e2 = PIXEL_EMB[second_pixel.value]
    similarity = np.sum(e1 * e2) / (np.linalg.norm(e1) * np.linalg.norm(e2))

    print(f"Cosine similarity of {first_pixel.value} and {second_pixel.value} = {similarity:.2f}")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The table shows the cosine similarity for all pairs at once. The diagonal is always 1, because every pixel is identical to itself.
    """)


@app.cell(hide_code=True)
def _(PIXEL_EMB, PIXEL_NAMES, np, plt, show, unit):
    # Cosine similarity of all pairs of the five example pixels
    _U = unit(np.stack([PIXEL_EMB[_n] for _n in PIXEL_NAMES]))
    _S = _U @ _U.T
    _fig, _ax = plt.subplots(figsize=(5.8, 4.8))
    _ax.imshow(_S, cmap="Greens", vmin=0, vmax=1)
    for _i in range(len(_S)):
        for _j in range(len(_S)):
            _ax.text(_j, _i, f"{_S[_i, _j]:.2f}", ha="center", va="center", fontsize=11,
                     color="white" if _S[_i, _j] > 0.7 else "black")
    _ax.set_xticks(range(len(PIXEL_NAMES)), PIXEL_NAMES, rotation=30, ha="right")
    _ax.set_yticks(range(len(PIXEL_NAMES)), PIXEL_NAMES)
    _ax.set_title("Cosine similarity of the embeddings")
    for _s in _ax.spines.values():
        _s.set_visible(False)
    _fig.tight_layout()
    show(_fig)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ✏️ Task 2.2 · Use the barcodes, the code cell and the table.

    * (a) Which two pixels are most similar, which two are least similar? Does this match their NDVI time series from Part 1?
    * (b) Look at the barcodes. Is there a single dimension that tells you "this is forest" or "this is water"?
    * (c) Similarity is always relative. Is a cosine similarity of 0.8 high or low? What do you need to compare it with?
    """)


@app.cell(hide_code=True)
def _(answers, mo):
    # Text boxes for your answers
    ans_22 = answers(("2.2a", "Most and least similar pair, and does it match the curves?"),
                     ("2.2b", "A single dimension for one land cover type?"),
                     ("2.2c", "Is 0.8 high or low?"))
    mo.vstack(list(ans_22.values()))
    return (ans_22,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.3 The embedding space · close in the embedding, but far on the ground? (✏️ 8 min on your own)

    Just like your features spanned a feature space in Part 1, the 128 numbers span an embedding space with 128 axes.
    Every pixel is one point in it. We cannot draw 128 axes, so the left plot shows the two directions in which the pixels differ most
    (the first two principal components of a PCA). The right plot shows the same pixels on the map.

    The key idea is that pixels with a similar year end up close to each other in the embedding space, no matter where they are on the ground.
    Two meadows 3 km apart can be neighbours in the embedding space, while a meadow and the roof right next to it are far apart.

    The orange circles mark the pixels that are closest to your chosen pixel in the embedding space (highest cosine similarity
    in all 128 dimensions). The text below the figure tells you how far away they are on the ground and how many have the same land cover.
    """)


@app.cell(hide_code=True)
def _(PIXEL_NAMES, mo):
    # Menu for the pixel and slider for the number of closest pixels
    space_pixel = mo.ui.radio(PIXEL_NAMES, value="Forest", label="pixel", inline=True)
    space_n = mo.ui.slider(10, 100, value=40, step=10, label="closest pixels", show_value=True)
    mo.hstack([space_pixel, space_n], justify="start", gap=3)
    return space_n, space_pixel


@app.cell(hide_code=True)
def _(
    PCA,
    PIXELS,
    PIXEL_EMB,
    WC_COLOURS,
    WC_NAMES,
    aoi,
    mo,
    np,
    plt,
    sample,
    show,
    space_n,
    space_pixel,
    true_colour,
    unit,
):
    # The embedding space (left) and the same pixels on the map (right)
    _E = sample["embeddings"]
    _pca2 = PCA(n_components=2, random_state=0).fit(_E)
    _xy = _pca2.transform(_E)
    _ref = PIXEL_EMB[space_pixel.value]
    _ref_xy = _pca2.transform(_ref[None])[0]
    _r0, _c0 = PIXELS[space_pixel.value]
    _close = np.argsort(-(unit(_E) @ unit(_ref)))[:space_n.value]
    _cols = [WC_COLOURS[_c] for _c in sample["label"]]
    _fig, _axes = plt.subplots(1, 2, figsize=(14, 6.3))
    _axes[0].scatter(_xy[:, 0], _xy[:, 1], s=6, alpha=0.35, c=_cols)
    _axes[0].scatter(_xy[_close, 0], _xy[_close, 1], s=30, facecolors="none", edgecolors="#E08214", linewidths=1.4)
    _axes[0].scatter([_ref_xy[0]], [_ref_xy[1]], s=220, marker="x", c="black", linewidths=3)
    for _c in sample["classes"]:
        _axes[0].scatter([], [], s=30, color=WC_COLOURS[_c], label=WC_NAMES[_c])
    _axes[0].legend(fontsize=9, frameon=False, loc="best")
    _axes[0].set(xlabel="principal component 1", ylabel="principal component 2", title="Embedding space")
    _axes[1].imshow(true_colour(aoi))
    _axes[1].scatter(sample["cols"], sample["rows"], s=5, alpha=0.5, c=_cols)
    _axes[1].scatter(sample["cols"][_close], sample["rows"][_close], s=45, facecolors="none", edgecolors="#E08214", linewidths=1.6)
    _axes[1].scatter([_c0], [_r0], s=220, marker="x", c="black", linewidths=3)
    _axes[1].set_title("The same pixels on the map")
    _axes[1].axis("off")
    _fig.tight_layout()
    _px = abs(aoi["transform"][0])
    _d_close = np.median(np.hypot(sample["rows"][_close] - _r0, sample["cols"][_close] - _c0)) * _px
    _d_all = np.median(np.hypot(sample["rows"] - _r0, sample["cols"] - _c0)) * _px
    _same = np.mean(sample["label"][_close] == aoi["worldcover"][_r0, _c0])
    mo.vstack([show(_fig, photo=True), mo.md(
        f"{space_pixel.value} pixel (black cross). Its {space_n.value} closest pixels in the embedding space have a median distance of "
        f"{_d_close:.0f} m on the ground (all pixels {_d_all:.0f} m), and {_same:.0%} of them have the same land cover. "
        f"The left plot shows only 2 of 128 directions, so it cannot show every neighbour correctly.")])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ✏️ Task 2.3 · Go through all five pixels and fill in the table. Then answer the question below.
    """)


@app.cell(hide_code=True)
def _(PIXEL_NAMES, answer_grid, grid_layout, mo):
    # Table for the five pixels
    _cols = ["median distance (m)", "same land cover (%)", "where on the map? (keywords)"]
    grid_space = answer_grid("2.3", PIXEL_NAMES, _cols)
    mo.vstack([mo.md("✏️ Your table"), grid_layout(grid_space, "2.3", PIXEL_NAMES, _cols)])
    return (grid_space,)


@app.cell(hide_code=True)
def _(answers, mo):
    # Text box for your answer
    ans_23 = answers(("2.3", "Why can two pixels be close in the embedding space but far apart on the ground? "
                             "For which pixel does it work worst, and why could that be?"))
    mo.vstack(list(ans_23.values()))
    return (ans_23,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.4 The embedding as a map (✏️ 8 min on your own)

    An embedding can also be shown as a map. Below you see three pictures of the same area. Go through them from left to right.

    * Sentinel-2 in true colour. You can recognise many surfaces by colour, shape and context.
    * Engineered features as RGB, with red = NDBI (built-up), green = NDVI 90th percentile (vegetation) and blue = NDWI (water).
      You know what each colour means, because you chose the indices.
    * Embedding as RGB. A PCA finds the three directions in which the 128 numbers differ most, and we show them as red, green and blue.
      Same colour means similar embedding. The colours themselves mean nothing, another area would get completely different colours.
    """)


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

    _eng_rgb = np.full(_v.shape + (3,), 0.5, np.float32)
    for _b, _k in enumerate(["NDBI median (built-up index)", "NDVI 90th percentile", "NDWI median (water index)"]):
        _f = features_img[_k]
        _ok = np.isfinite(_f)
        _lo, _hi = np.percentile(_f[_ok], [2, 98])
        _eng_rgb[..., _b][_ok] = np.clip((_f[_ok] - _lo) / (_hi - _lo), 0, 1)

    _fig, _axes = plt.subplots(1, 3, figsize=(15, 5.4))
    for _ax, _img, _title in zip(_axes, [true_colour(aoi), _eng_rgb, emb_rgb],
                                 ["Sentinel-2, true colour", "Engineered: R = NDBI, G = NDVI p90, B = NDWI",
                                  "Embedding: 3 principal components as RGB"]):
        _ax.imshow(_img, interpolation="nearest")
        _ax.set_title(_title)
        _ax.axis("off")
    _fig.tight_layout()
    show(_fig, photo=True)
    return (emb_rgb,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ✏️ Task 2.4

    * (a) Sentinel-2 · Name three surfaces you can recognise. What helps you, colour, shape or context?
    * (b) Engineered RGB · What is a red, a green and a blue pixel? Where does the picture show something that the true colour image does not?
    * (c) Embedding RGB · Find two places far apart with the same colour. Do they have the same land cover in the Sentinel-2 image?
      What can you say from an embedding colour, and what not?
    """)


@app.cell(hide_code=True)
def _(answers, mo):
    # Text boxes for your answers
    ans_24 = answers(("2.4a", "Three surfaces in Sentinel-2 and what helps you"),
                     ("2.4b", "Red, green and blue in the engineered RGB"),
                     ("2.4c", "Same colour in the embedding RGB, and what it tells you"))
    mo.vstack(list(ans_24.values()))
    return (ans_24,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Optional · one number at a time

    Like one band of a satellite image, you can also look at one number at a time.
    On the left one engineered feature, on the right one embedding dimension. Look at about five dimensions.
    Does any of them show just one land cover type, or do they mix several?
    """)


@app.cell(hide_code=True)
def _(FEATURE_NAMES, mo):
    # Menu for one engineered feature and slider for one embedding dimension
    feat_map = mo.ui.dropdown(FEATURE_NAMES, value="NDVI 90th percentile", label="engineered feature")
    dim_map = mo.ui.slider(0, 127, value=0, label="embedding dimension", show_value=True)
    mo.hstack([feat_map, dim_map], justify="start", gap=3)
    return dim_map, feat_map


@app.cell(hide_code=True)
def _(aoi, dim_map, feat_map, features_img, np, plt, show):
    # One engineered feature and one embedding dimension as maps
    _fig, _axes = plt.subplots(1, 2, figsize=(12, 5.3))
    _f = features_img[feat_map.value]
    _im1 = _axes[0].imshow(_f, cmap="viridis", vmin=np.nanpercentile(_f, 2), vmax=np.nanpercentile(_f, 98), interpolation="nearest")
    _axes[0].set_title(feat_map.value)
    _fig.colorbar(_im1, ax=_axes[0], fraction=0.046, pad=0.03)
    _e = aoi["embeddings"][..., dim_map.value]
    _lim = np.nanpercentile(np.abs(_e), 98)
    _im2 = _axes[1].imshow(_e, cmap="RdBu_r", vmin=-_lim, vmax=_lim, interpolation="nearest")
    _axes[1].set_title(f"Embedding dimension {dim_map.value} (no unit)")
    _fig.colorbar(_im2, ax=_axes[1], fraction=0.046, pad=0.03)
    for _ax in _axes:
        _ax.axis("off")
    _fig.tight_layout()
    show(_fig, photo=True)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.5 Which description helps the classifier more?

    Now we use the classifier from Part 1.2 again (k nearest neighbours, tested with five groups, balanced accuracy).
    It gets the same pixels and the same labels. Only the description of the pixels changes.
    To compare with the same number of values, the third row squeezes the 128 embedding numbers into 8 with a PCA.
    """)


@app.cell(hide_code=True)
def _(PCA, acc_eight, acc_two, knn_accuracy, mo, sample):
    # Same classifier, same pixels, same labels, only the description changes
    _emb8 = PCA(n_components=8, random_state=0).fit_transform(sample["embeddings"])
    acc_emb8 = knn_accuracy(_emb8, sample["label"])
    acc_emb128 = knn_accuracy(sample["embeddings"], sample["label"])
    mo.md(f"""
    | Description of each pixel | Designed by | Numbers per pixel | Accuracy |
    |:---|:---|:---|:---|
    | Your two features | you | 2 | {acc_two:.0%} |
    | All eight engineered features | you | 8 | {acc_eight:.0%} |
    | Embedding, squeezed to 8 numbers | the model | 8 | {acc_emb8:.0%} |
    | Embedding, all numbers | the model | 128 | {acc_emb128:.0%} |
    """)
    return (acc_emb128,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The embedding is a bit better than your eight features, but not by much. Embeddings are not a miracle solution.
    In our small area the land cover types differ mainly in how green they are and when, and a few good indices already capture most of that.
    The advantage of the embedding is that nobody had to design it, and that the same 128 numbers can serve many different tasks.
    The disadvantage is that you cannot say what they mean.

    Keep in mind that training and test pixels come from the same small area and are often neighbours.
    All accuracies would be lower in a new region.

    /// admonition | Key message
        type: info

    No model can encode information that is not in its input data. TESSERA saw exactly the same Sentinel-2 pixels as your features.
    It can find patterns in these data that you did not think of, but it cannot add what the satellite never measured.
    ///
    """)


@app.cell(hide_code=True)
def _(answers, mo):
    # Text box for your answer
    ans_25 = answers(("2.5", "The embedding is hard to interpret, because you cannot say what a single dimension means. "
                             "Name one task where this does not matter, and one where it does."))
    mo.vstack(list(ans_25.values()))
    return (ans_25,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 3 · Time first, space never? (⏱ 7 min)

    The goal is to see that both descriptions ignore the space around a pixel.

    Your engineered features and the TESSERA embedding are both computed from the time series of one single pixel.
    Neither of them looks at the pixels around it. This is the "time first" view from the theory part.

    ### 3.1 A thought experiment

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
        _axes[_row, 0].imshow(_img, interpolation="nearest")
        _axes[_row, 0].set_title(f"{_what}, our area")
        _axes[_row, 1].imshow(_img.reshape(-1, 3)[_perm].reshape(_H, _W, 3), interpolation="nearest")
        _axes[_row, 1].set_title(f"{_what}, the same pixels shuffled")
    for _ax in _axes.ravel():
        _ax.axis("off")
    _fig.tight_layout()
    show(_fig, photo=True)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.2 Optional · does space carry information?

    We add two simple spatial features, computed from a window of 5 × 5 pixels (50 m × 50 m) around each pixel.

    * Neighbourhood greenness is the mean NDVI median of the 25 pixels in the window. Is the pixel surrounded by green or by grey?
    * Neighbourhood texture is how much the NDVI median varies within the window. A village is a patchwork, a forest or a lake is smooth.

    Then we compute the accuracy for the real area and for the shuffled area, where the window contains random neighbours.
    """)


@app.cell(hide_code=True)
def _(
    FEATURE_NAMES,
    acc_eight,
    acc_emb128,
    aoi,
    feature_table,
    features_img,
    knn_accuracy,
    mo,
    np,
    sample,
):
    # Spatial features in the real and in the shuffled area, and the accuracies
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
    _y = sample["label"]
    _rows = [
        ("Only the 2 spatial features", knn_accuracy(_sp_real, _y), knn_accuracy(_sp_shuf, _y)),
        ("8 engineered features (pixel-wise)", acc_eight, acc_eight),
        ("8 engineered + 2 spatial features", knn_accuracy(np.column_stack([_eng, _sp_real]), _y),
         knn_accuracy(np.column_stack([_eng, _sp_shuf]), _y)),
        ("Embedding (pixel-wise)", acc_emb128, acc_emb128),
    ]
    _chance = 1 / len(sample["classes"])
    mo.md("| Description | Accuracy, real area | Accuracy, shuffled area |\n|:---|:---|:---|\n" +
          "\n".join(f"| {_n} | {_a:.0%} | {_b:.0%} |" for _n, _a, _b in _rows) +
          f"\n\nGuessing at random would give about {_chance:.0%}.")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    What the table shows

    * The neighbourhood alone already knows a lot about a pixel. In the shuffled area this knowledge drops to the level of random guessing.
    * The pixel-wise descriptions do not change at all, because shuffling does not change the time series of a pixel.
    * Adding the two spatial features to the engineered features helps only a little here. In our area most land cover types
      are already well described by their year. Space matters more for objects with a typical shape or context, such as buildings, roads or field edges.
    """)


@app.cell(hide_code=True)
def _(answers, mo):
    # Text box for your answer
    ans_3 = answers(("3", "What would an embedding model have to look at to also learn from space? Name one land cover type "
                           "that would profit from it."))
    mo.vstack(list(ans_3.values()))
    return (ans_3,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 4 · Your turn · find look-alikes (⏱ 15 min, on your own)

    A typical use of embeddings is similarity search. You point at one place, and the computer finds all places in the area
    with the most similar description. No labels are needed. You now compare two ways to search.

    * With engineered features, you choose which features count.
    * With the embedding, the model decides.

    How to use the tool below

    * Choose a place with the two sliders (row and column). The small map shows where you are (black cross). The grid lines help you to find places.
    * Choose which engineered features the search may use, and how many look-alikes it should find.
    * You get the found pixels on the map for both searches and a small table with the share of found pixels
      that have the same land cover as your place, and their distance from it.
      Pixels closer than 50 m to your place are left out, because they usually belong to the same field or roof.
    * Below the maps you see the NDVI time series of the found pixels. The features or the embedding only decide which pixels are found.
      The curves always show the Sentinel-2 NDVI of these pixels, so you can check whether they really have a similar year.

    ✏️ Tasks

    4.1 Choose three places of different kinds (for example a forest, a meadow, a village, the river).
    For each place, write down the land cover and the numbers from the table for both searches.

    4.2 Optional · Choose one of your places and change the selection of engineered features.
    Can you find a set of features that finds look-alikes as good as the embedding? Which features did you need?

    4.3 Find one place where the embedding finds something surprising (another land cover, or curves that look different).
    Describe it and give a possible reason.

    4.4 In two or three sentences, what did the embedding do better, and what did your engineered features do better?
    """)


@app.cell(hide_code=True)
def _(FEATURE_NAMES, PIXELS, aoi, mo):
    # Sliders for the place, menu for the features and slider for the number of look-alikes
    _r0, _c0 = PIXELS["Meadow"]
    my_row = mo.ui.slider(0, aoi["H"] - 1, value=_r0, label="row", show_value=True, full_width=True)
    my_col = mo.ui.slider(0, aoi["W"] - 1, value=_c0, label="column", show_value=True, full_width=True)
    my_features = mo.ui.multiselect(FEATURE_NAMES, value=FEATURE_NAMES, label="engineered features used for the search")
    my_n = mo.ui.slider(5, 50, value=20, step=5, label="number of look-alikes", show_value=True)
    mo.vstack([my_row, my_col, my_features, my_n])
    return my_col, my_features, my_n, my_row


@app.cell(hide_code=True)
def _(WC_NAMES, aoi, mo, my_col, my_row, np, plt, show, true_colour):
    # Small map with your place
    _fig, _ax = plt.subplots(figsize=(5, 5))
    _ax.imshow(true_colour(aoi), interpolation="nearest")
    _ax.set_xticks(np.arange(0, aoi["W"], 50))
    _ax.set_yticks(np.arange(0, aoi["H"], 50))
    _ax.grid(color="white", alpha=0.4, lw=0.6)
    _ax.tick_params(labelsize=8)
    _ax.set_xlabel("column", fontsize=9)
    _ax.set_ylabel("row", fontsize=9)
    _ax.scatter([my_col.value], [my_row.value], s=200, marker="x", c="black", linewidths=3)
    _here = WC_NAMES.get(int(aoi["worldcover"][my_row.value, my_col.value]), "?")
    mo.hstack([show(_fig, photo=True), mo.md(f"Your place is row {my_row.value}, column {my_col.value}.\n\nLand cover map says {_here}.")],
              justify="start", align="center")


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
    _s_eng = -np.linalg.norm(_z - _z[_r0, _c0], axis=-1)          # small distance in the feature space = similar
    _s_eng[~eng_valid] = -np.inf
    _emb = unit(np.nan_to_num(aoi["embeddings"]))
    _s_emb = _emb @ _emb[_r0, _c0]                                 # cosine similarity
    _s_emb[~aoi["valid"]] = -np.inf
    _found = {"engineered features": _search(_s_eng, my_n.value), "the embedding": _search(_s_emb, my_n.value)}

    _wc = aoi["worldcover"]
    _px = abs(aoi["transform"][0])
    _fig, _axes = plt.subplots(2, 2, figsize=(13, 11), gridspec_kw=dict(height_ratios=[1.25, 1]))
    _summary = []
    for _k, ((_name, (_rows, _cols)), _bg, _col) in enumerate(zip(_found.items(), [true_colour(aoi), emb_rgb], ["#E08214", "#FFFFFF"])):
        _ax = _axes[0, _k]
        _ax.imshow(_bg, interpolation="nearest")
        _ax.scatter(_cols, _rows, s=45, facecolors="none", edgecolors=_col, linewidths=1.6)
        _ax.scatter([_c0], [_r0], s=180, marker="x", c="black", linewidths=3)
        _ax.set_title(f"{len(_rows)} look-alikes found with {_name}" + ("\n(shown on the embedding map)" if _k else "\n(shown on Sentinel-2)"))
        _ax.axis("off")
        _ax2 = _axes[1, _k]
        for _r, _c in zip(_rows, _cols):
            _d, _n = ndvi_series(aoi, _r, _c)
            _ax2.plot(_d, _n, "-", color="#E08214", alpha=0.35, lw=1)
        _d, _n = ndvi_series(aoi, _r0, _c0)
        _ax2.plot(_d, _n, "o-", color="black", lw=2, ms=3, label="your place")
        _ax2.plot([], [], "-", color="#E08214", label="found pixels")
        _ax2.set(ylim=(-0.6, 1.0), ylabel="NDVI", title=f"Sentinel-2 NDVI of the pixels found with {_name}")
        _ax2.set_xticks(*MONTH_TICKS)
        _ax2.legend(fontsize=9, frameon=False)
        _same = np.mean(_wc[_rows, _cols] == _wc[_r0, _c0])
        _dist = np.median(np.hypot(_rows - _r0, _cols - _c0)) * _px
        _summary.append(f"| {_name} | {_same:.0%} | {_dist:.0f} m |")
    _fig.tight_layout()
    _ref_class = WC_NAMES.get(int(_wc[_r0, _c0]), "?")
    mo.vstack([
        mo.md(f"Your place is {_ref_class} in the land cover map.\n\n"
              "| Search with | Same land cover as your place | Median distance from your place |\n|:---|:---|:---|\n" + "\n".join(_summary)),
        show(_fig, photo=True),
    ])


@app.cell(hide_code=True)
def _(answers, mo):
    # Text boxes for your answers
    ans_4 = answers(("4.1", "Three places, their land cover, and the table numbers for both searches"),
                    ("4.2", "Optional · a set of engineered features that works as well as the embedding?"),
                    ("4.3", "A surprising result of the embedding, and a possible reason"),
                    ("4.4", "What did the embedding do better, what did your features do better?"), rows=4)
    mo.vstack(list(ans_4.values()))
    return (ans_4,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 5 · Wrap-up (⏱ 5 min, together)

    We discuss this together. Fill in a few keywords before, so you are ready.
    """)


@app.cell(hide_code=True)
def _(answer_grid, grid_layout, mo):
    # Small table for keywords
    _rows = ["Who decides what matters?", "Does each number have a meaning?", "Can you explain a wrong result?",
             "Does it use the space around a pixel?", "When would you use it?"]
    _cols = ["Engineered features", "Embedding"]
    synthesis_table = answer_grid("5", _rows, _cols)
    grid_layout(synthesis_table, "5", _rows, _cols)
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


if __name__ == "__main__":
    app.run()
