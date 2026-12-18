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
    ### Digital Earth: Big Earth Data Concepts, Time vs space

    In the theory part you saw how the time series of a pixel can be described. Classically, we design this description ourselves,
    for example with spectral indices such as the NDVI, with statistics of the time series such as the median or the seasonal amplitude,
    or with spatial features such as texture.
    Representation learning takes a different approach. Here, a model learns from the data itself how to describe them,
    instead of a person defining the description. It is trained on millions of unlabelled satellite time series.
    The result is called an embedding, a list of values for every pixel. Each value is called a dimension.

    | Part | Content |
    |:---|:---|
    | 1 | Engineered features |
    | 2 | Embeddings |
    | 3 | Spatial context |
    | 4 | Similarity search 👩‍💻 |
    | 5 | Wrap-up |

    How to work with this notebook

    * Run the code cells one after another, from top to bottom. Move the mouse over a cell and click ▶ on its right,
      or click into the cell and press Shift + Enter. Text cells do not need to be run.
    * Menus and sliders appear when you run their cell. After that, every figure that depends on them updates by itself.
    * Most code is hidden. The first line of each cell says what it does, and the eye symbol shows the whole code.
      A few short code cells are visible on purpose. You can change them and run them again.
    * ✏️ marks a task, 💬 a question and 👩‍💻 a block you work on by yourself.
      Type your answers into the text boxes. At the end you can download them as your workbook.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Setup

    ▶ Run the two cells below. They load the packages, our helper functions and the data. This takes about a minute.
    Wait until you see "Data loaded".
    """)


@app.cell(hide_code=True)
def _():
    # Load the Python packages and our helper functions
    import datetime
    import html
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
    # the five example pixels, the WorldCover class they are taken from, and the letter they get in Part 1
    EXAMPLE_TYPES = {"Forest": 10, "Meadow": 30, "Field": 40, "Built-up": 50, "Water": 80}
    PIXEL_COLOURS = {"Forest": "#1B7837", "Meadow": "#A6A61E", "Field": "#C051C9", "Built-up": "#D7301F", "Water": "#2166AC"}
    LETTERS = {"A": "Field", "B": "Water", "C": "Forest", "D": "Built-up", "E": "Meadow"}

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


    # ---- Your answers --------------------------------------------------------------------------------
    # They are saved every time you change one (my_answers.json, my_answers.md, my_workbook.html)
    # and loaded again when you reopen the notebook.
    ANSWERS_FILE = "my_answers.json"
    try:
        with open(ANSWERS_FILE) as _f:
            SAVED_ANSWERS = json.load(_f)
    except (OSError, ValueError):
        SAVED_ANSWERS = {}
    WORKBOOK = {}   # all questions and answer tables, in the order they appear in the notebook


    def answers_text():
        """All answers as readable text."""
        return "# My answers\n\n" + "\n\n".join(f"{_k} = {_v}" for _k, _v in SAVED_ANSWERS.items() if _v.strip()) + "\n"


    def workbook_html():
        """All questions, tables and answers as one HTML page (your filled-in workbook)."""
        _e = html.escape
        _parts = []
        for _key, _item in WORKBOOK.items():
            if _item["kind"] == "question":
                _a = SAVED_ANSWERS.get(_key, "").strip()
                _parts.append(f"<h3>💬 {_e(_key)} {_e(_item['label'])}</h3>"
                              f"<p class='a'>{_e(_a).replace(chr(10), '<br>') if _a else '<span class=empty>no answer</span>'}</p>")
            else:
                _head = "".join(f"<th>{_e(_c)}</th>" for _c in [_item["corner"]] + _item["cols"])
                _body = "".join("<tr><td>" + _e(_r) + "</td>" +
                                "".join(f"<td>{_e(SAVED_ANSWERS.get(f'{_key} | {_r} | {_c}', ''))}</td>" for _c in _item["cols"]) +
                                "</tr>" for _r in _item["rows"])
                _parts.append(f"<h3>✏️ {_e(_key)} {_e(_item['label'])}</h3><table><tr>{_head}</tr>{_body}</table>")
        _style = ("body{font-family:'Segoe UI',Arial,sans-serif;max-width:900px;margin:40px auto;color:#222;line-height:1.5}"
                  "h1{font-size:24px}h3{font-size:16px;margin-top:28px}.a{background:#F4F6F8;padding:10px 14px;border-radius:6px}"
                  ".empty{color:#999}table{border-collapse:collapse;width:100%}td,th{border:1px solid #CCC;padding:6px 8px;text-align:left}"
                  "th{background:#EEF1F4}")
        return (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>My workbook</title><style>{_style}</style></head><body>"
                f"<h1>My workbook, engineered features vs. learned embeddings</h1>"
                f"<p>Digital Earth: Big Earth Data Concepts, Time vs space, saved {datetime.date.today():%d %B %Y}</p>"
                + "".join(_parts) + "</body></html>")


    def save_answer(key, value):
        """Save one answer (called every time you change an answer)."""
        SAVED_ANSWERS[key] = value
        with open(ANSWERS_FILE, "w") as _f:
            json.dump(SAVED_ANSWERS, _f, indent=1, ensure_ascii=False)
        with open("my_answers.md", "w", encoding="utf8") as _f:
            _f.write(answers_text())
        with open("my_workbook.html", "w", encoding="utf8") as _f:
            _f.write(workbook_html())


    def answers(*questions, rows=3):
        """Text boxes for your answers. questions: ("Q1", "label"), ..."""
        for key, label in questions:
            WORKBOOK[key] = dict(kind="question", label=label)
        return mo.ui.dictionary({key: mo.ui.text_area(value=SAVED_ANSWERS.get(key, ""), label=f"💬 {key}  {label}",
                                                      placeholder="your answer", rows=rows, full_width=True,
                                                      on_change=lambda v, key=key: save_answer(key, v))
                                 for key, label in questions})


    def answer_grid(prefix, rows, cols, label="", corner=""):
        """A small table of text boxes to fill in. Returns the boxes (they must be stored in a variable)."""
        WORKBOOK[prefix] = dict(kind="table", label=label, rows=rows, cols=cols, corner=corner)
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
        LETTERS,
        MONTH_TICKS,
        PCA,
        PIXEL_COLOURS,
        SAVED_ANSWERS,
        WC_COLOURS,
        WC_NAMES,
        WORKBOOK,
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
        workbook_html,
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

    mo.md(f"Data loaded: an area of about 3 km × 3 km with 10 m pixels and {len(aoi['dates'])} Sentinel-2 days in {aoi['year']}.")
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
    ## The data

    We work with three datasets for a small area in the Salzach valley south of Salzburg (Anif, about 3 km × 3 km, 10 m pixels).

    | Dataset | What it is | What we use it for |
    |:---|:---|:---|
    | Sentinel-2, 2024 | reflectance in 10 bands from visible light to shortwave infrared, the two least cloudy days of every month (24 days), clouds masked | time series, indices and engineered features |
    | TESSERA embeddings, 2024 | 128 dimensions per pixel, computed by the model TESSERA from the observations of 2024 | the learned description of each pixel |
    | ESA WorldCover, 2021 | global land cover map with 10 m pixels | reference labels. They are three years older than our data and not perfect either. |

    Clouds are masked, and even the least cloudy day of a month can be completely cloudy, which is common in the Alps.
    So the time series of every pixel has gaps. You will see them in the NDVI curves in Part 1.
    The engineered features and the embedding are both computed from the cloud-free days only.

    ▶ Run the cell below. It shows the area, the land cover map and the TESSERA embedding as RGB.
    What this RGB means comes in Part 2.
    """)


@app.cell(hide_code=True)
def _(PCA, WC_COLOURS, WC_NAMES, aoi, np, plt, show, true_colour):
    # A first look at the data: Sentinel-2, the land cover map and the TESSERA embedding
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    _wc = aoi["worldcover"]
    _codes = [int(_c) for _c in np.unique(_wc) if int(_c) in WC_NAMES]
    _idx = np.zeros(_wc.shape, int)
    for _i, _c in enumerate(_codes):
        _idx[_wc == _c] = _i
    _fig = plt.figure(figsize=(15, 5.2))
    _gs = _fig.add_gridspec(1, 3, width_ratios=[1, 1, 1])
    _a0, _a1, _a2 = _fig.add_subplot(_gs[0]), _fig.add_subplot(_gs[1]), _fig.add_subplot(_gs[2])
    _a0.imshow(true_colour(aoi), interpolation="nearest")
    _a0.set_title("Sentinel-2, true colour")
    _a0.axis("off")
    _a1.imshow(_idx, cmap=ListedColormap([WC_COLOURS[_c] for _c in _codes]), vmin=0, vmax=len(_codes) - 1, interpolation="nearest")
    _a1.set_title("ESA WorldCover land cover")
    _a1.axis("off")
    _a1.legend(handles=[Patch(color=WC_COLOURS[_c], label=WC_NAMES[_c]) for _c in _codes],
               loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False, fontsize=9)
    # same colouring as in Part 2.4 (3 principal components of the 128 dimensions as RGB)
    _v = aoi["valid"]
    _X = aoi["embeddings"][_v]
    _pca = PCA(n_components=3, random_state=0).fit(_X[np.random.default_rng(0).choice(len(_X), min(20000, len(_X)), replace=False)])
    _pc = _pca.transform(_X)
    _rgb = np.full(_v.shape + (3,), 0.5, np.float32)
    for _b in range(3):
        _lo, _hi = np.percentile(_pc[:, _b], [2, 98])
        _rgb[..., _b][_v] = np.clip((_pc[:, _b] - _lo) / (_hi - _lo), 0, 1)
    _a2.imshow(_rgb, interpolation="nearest")
    _a2.set_title("TESSERA embedding 2024")
    _a2.axis("off")
    _fig.tight_layout()
    show(_fig, photo=True)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 1 Engineered features

    ### 1.1 NDVI time series 👩‍💻

    Below you see the NDVI of five pixels, A to E, on every cloud-free day of 2024. This is what a "time first" analysis works with,
    one pixel and its values through time, nothing around it.

    ✏️ Task 1.1 Guess the land cover of each pixel and choose it in the menus. Then flip the switch to see the answers.

    Reading tips. Forests stay green and change slowly. Meadows are cut several times, so their NDVI drops and recovers.
    Fields have a sharp peak (growing, then harvest). Water stays around or below zero, roofs and roads stay low all year.
    Snow pushes the NDVI to about zero in winter.
    """)


@app.cell(hide_code=True)
def _(LETTERS, MONTH_TICKS, PIXELS, aoi, ndvi_series, plt, show):
    # The NDVI time series of the five example pixels A to E
    _fig, _axes = plt.subplots(1, 5, figsize=(15, 3.4), sharey=True)
    for _ax, (_letter, _name) in zip(_axes, LETTERS.items()):
        _r, _c = PIXELS[_name]
        _doy, _nd = ndvi_series(aoi, _r, _c)
        _ax.axhline(0, color="#DDDDDD", lw=0.8)
        _ax.plot(_doy, _nd, "o-", color="#0B3D61", ms=4, lw=1.5)
        _ax.set_title(f"Pixel {_letter}")
        _ax.set_ylim(-0.6, 1.0)
        _ax.set_xticks(*MONTH_TICKS)
    _axes[0].set_ylabel("NDVI")
    _fig.tight_layout()
    show(_fig)


@app.cell(hide_code=True)
def _(LETTERS, SAVED_ANSWERS, WORKBOOK, mo, save_answer):
    # Menus for your guesses and the switch that shows the answers
    _opts = ["?", "Forest", "Meadow", "Field", "Built-up", "Water"]
    WORKBOOK["1.1"] = dict(kind="table", label="Your guesses", rows=[f"Pixel {_l}" for _l in LETTERS],
                           cols=["your guess"], corner="")
    guesses = mo.ui.dictionary({
        _l: mo.ui.dropdown(_opts, value=SAVED_ANSWERS.get(f"1.1 | Pixel {_l} | your guess", "?") or "?", label=f"Pixel {_l}",
                           on_change=lambda v, _l=_l: save_answer(f"1.1 | Pixel {_l} | your guess", v))
        for _l in LETTERS})
    reveal = mo.ui.switch(label="Show the answers")
    mo.vstack([mo.hstack(list(guesses.values()), justify="start", wrap=True), reveal])
    return guesses, reveal


@app.cell(hide_code=True)
def _(LETTERS, PIXELS, aoi, guesses, mo, plt, reveal, show, true_colour):
    # The answers, with the position of the pixels on the map
    mo.stop(not reveal.value)
    _fig, _ax = plt.subplots(figsize=(5.5, 5.5))
    _ax.imshow(true_colour(aoi), interpolation="nearest")
    for _letter, _name in LETTERS.items():
        _r, _c = PIXELS[_name]
        _ax.scatter([_c], [_r], s=170, facecolors="none", edgecolors="yellow", linewidths=2.2)
        _ax.text(_c + 5, _r - 5, _letter, color="yellow", fontsize=15, fontweight="bold")
    _ax.axis("off")
    _rows = [f"| {_l} | {guesses.value[_l]} | {_n} |" for _l, _n in LETTERS.items()]
    _correct = sum(guesses.value[_l] == _n for _l, _n in LETTERS.items())
    mo.hstack([show(_fig, photo=True),
               mo.md("\n".join(["| Pixel | Your guess | Answer |", "|:---|:---|:---|"] + _rows) +
                     f"\n\n{_correct} of 5 correct.")],
              justify="start", align="center")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 1.2 Features of a time series

    Reading curves by eye does not work for millions of pixels. The classic way is to summarise each time series with a few values
    that you design yourself, for example the median NDVI of the year. Each value is a feature with a name and a clear meaning.
    We call them engineered features.

    Every feature needs a reason, why it should help with your task. For example, fields are bare for a few weeks
    after ploughing, meadows are not. So the NDVI 10th percentile, the greenness on the "worst" days of the year,
    should be lower for fields than for meadows. A feature without such a reason usually adds noise rather than information.

    /// admonition | Note
        type: info

    In feature engineering, you decide what matters (bands, index, statistic, time window). What you did not think of is not in the description.
    ///

    The notebook has computed eight features for every pixel. NDVI, NDWI and NDBI are normalised differences of two bands and range from -1 to 1.

    | Feature | Formula / band | What it measures |
    |:---|:---|:---|
    | NDVI 10th / 50th (median) / 90th percentile | NDVI = (NIR - red) / (NIR + red) | how green the pixel is on its "bad", typical and "good" days |
    | NDVI amplitude | 90th - 10th percentile | how much the greenness changes over the year |
    | NDVI variability | standard deviation | how restless the curve is (mowing, harvest, snow) |
    | NDVI summer mean | mean of June to August | greenness in high summer |
    | NDWI median (Normalised Difference Water Index) | (green - NIR) / (green + NIR) | high for open water |
    | NDBI median (Normalised Difference Built-up Index) | (SWIR - NIR) / (SWIR + NIR) | high for roofs, roads and bare soil |
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 1.3 Feature space

    Every feature is one axis and every pixel one point. With two features this is a flat plot, with eight features an 8-dimensional space.
    We cannot draw that, but a computer can work with it just as well.
    Below you see two features for about 4,000 random pixels, coloured by the land cover map.

    /// admonition | How we measure accuracy
        type: info

    We use a simple classifier, k nearest neighbours. For each pixel it looks at the 5 closest pixels in the feature space
    and takes their most common land cover from the WorldCover map. It is always tested on pixels it did not learn from (5-fold cross-validation).
    The accuracy is the share of correctly classified pixels, with every land cover type counting the same.
    We use this for all accuracies in this notebook.
    ///

    #### 👩‍💻 Your turn

    ✏️ Task 1.3 Try at least four pairs of features and fill in the table below the plot. Which pair works best?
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
    mo.vstack([show(_fig), mo.md(
        f"Accuracy with these two features: {acc_two:.0%}")])
    return (acc_two,)


@app.cell(hide_code=True)
def _(answer_grid, grid_layout, mo):
    # Table for your feature pairs
    _rows = ["Pair 1", "Pair 2", "Pair 3", "Pair 4"]
    _cols = ["x axis", "y axis", "accuracy", "separates well / overlaps"]
    grid_pairs = answer_grid("Table 1.3", _rows, _cols, label="Your feature pairs")
    mo.vstack([mo.md("✏️ Your feature pairs"), grid_layout(grid_pairs, "Table 1.3", _rows, _cols)])
    return (grid_pairs,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 1.4 All eight features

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
    ans_14 = answers(("1.4", "Which land cover types are probably still hard to separate, even with all eight features? Which feature would you add?"))
    mo.vstack(list(ans_14.values()))
    return (ans_14,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 2 Embeddings

    So far you decided how to describe a pixel. Now a model does it.

    An embedding is a list of values that describes something, here the year of one pixel.
    The model TESSERA was trained on millions of satellite time series from all over the world.
    It takes all bands and all cloud-free days of a pixel and turns them into 128 values, called dimensions.

    How does the model learn this without labels? During training it gets the time series of the same pixel twice,
    each time with a different random selection of its cloud-free days. It has to give both versions similar dimensions.
    To manage this, it has to keep what is typical for the pixel over the whole year, and ignore on which days the satellite happened to see it.
    Nobody tells the model which properties to keep. It finds them itself.

    /// admonition | Note
        type: info

    In an embedding, the model decides what matters. That is why the 128 dimensions have no names and no units.
    ///

    ### 2.1 The embedding of one pixel

    Run the menu cell and the code cell below it. The code cell prints the embedding of the chosen pixel
    and updates by itself when you choose another pixel.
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

    print(f"The {code_pixel.value} pixel is described by {len(my_embedding)} dimensions")
    print(np.round(my_embedding, 2))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    A long list of values is hard to read. Below you see one pixel described in three ways, by its NDVI time series,
    its eight engineered features and its 128 embedding dimensions. Choose a second pixel to compare.
    """)


@app.cell(hide_code=True)
def _(PIXEL_NAMES, mo):
    # Menus for one pixel and a second one to compare
    pix_a = mo.ui.dropdown(PIXEL_NAMES, value="Meadow", label="pixel")
    pix_b = mo.ui.dropdown(["none"] + PIXEL_NAMES, value="Built-up", label="compare with")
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
    _a2.set(xlabel="dimension (0 to 127)", ylabel="value (no unit)", title="128 embedding dimensions", xlim=(-1, 128))
    _fig.tight_layout()
    show(_fig)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    How to read this figure (Meadow and Built-up)

    * Left, the NDVI time series. The meadow is green for most of the year. Its NDVI drops in January (snow)
      and briefly when it is cut. The built-up pixel stays around zero all year, because roofs and roads have hardly any vegetation.
    * Middle, the eight engineered features. Each bar has a meaning, so you can say why the two pixels differ.
      For example, all NDVI features are much lower for the built-up pixel, and its NDBI is higher.
    * Right, the 128 embedding dimensions. The lines differ in many dimensions at once, but no single dimension tells you why.
      Look at how far apart the lines are overall, not at single peaks.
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
    Two pixels are similar if their dimensions are similar. A common measure is the cosine similarity.
    Think of each embedding as an arrow in the 128-dimensional space. The cosine similarity is the cosine of the angle between the two arrows.

    It is computed in three steps. Multiply the two values of every dimension and add up these 128 products.
    Then divide the sum by the length of each arrow (the square root of the sum of its squared values).

    cosine similarity = (a₁·b₁ + a₂·b₂ + … + a₁₂₈·b₁₂₈) / (length of a × length of b)

    It is 1 if both arrows point in the same direction, close to 1 for pixels whose time series are alike,
    and lower for different ones (it can even be negative). The code cell below computes it for the two pixels you choose.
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
    #### 👩‍💻 Your turn

    ✏️ Task 2.2 Use the code cell and the table above.

    * (a) Which two pixels are most similar, which two are least similar? Does this match their NDVI time series from Part 1?
    * (b) Is a cosine similarity of 0.8 high or low? What do you need to compare it with?
    """)


@app.cell(hide_code=True)
def _(answers, mo):
    # Text boxes for your answers
    ans_22 = answers(("2.2a", "Most and least similar pair, and does it match the NDVI curves?"),
                     ("2.2b", "Is 0.8 high or low? What do you compare it with?"), rows=2)
    mo.vstack(list(ans_22.values()))
    return (ans_22,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.3 The embedding space

    Like your features in Part 1, the 128 dimensions span a space, now with 128 axes. The left plot shows the two directions
    in which the pixels differ most (the first two principal components of a PCA). The right plot shows the same pixels on the map.

    Pixels that behave alike through the year end up close to each other in this space, no matter where they are on the ground.
    Two meadows 3 km apart can be neighbours in the embedding space, while a meadow and the roof next to it are far apart.

    The orange circles mark the pixels closest to your chosen pixel in all 128 dimensions.
    The text below the figure says how far away they are on the ground and how many have the same land cover.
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
    _axes[1].imshow(true_colour(aoi), interpolation="nearest")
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
    ### 2.4 The embedding as a map

    Three representations of the same area, from left to right.

    * Sentinel-2 in true colour.
    * Engineered features as RGB, with red = NDVI amplitude, green = NDVI 90th percentile and blue = NDWI.
      You know what each colour means, because you chose the features.
    * Embedding as RGB. A PCA finds the three directions in which the 128 dimensions differ most, shown as red, green and blue.
      Same colour means similar embedding, but the colours themselves mean nothing.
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

    # fixed display ranges, so that water is clearly blue and built-up areas are dark
    _eng_rgb = np.zeros(_v.shape + (3,), np.float32)
    for _b, (_k, _lo, _hi) in enumerate([("NDVI amplitude (p90 - p10)", 0.05, 0.6),
                                         ("NDVI 90th percentile", 0.1, 0.8),
                                         ("NDWI median (water index)", -0.05, 0.2)]):
        _f = features_img[_k]
        _ok = np.isfinite(_f)
        _eng_rgb[..., _b][_ok] = np.clip((_f[_ok] - _lo) / (_hi - _lo), 0, 1)

    _fig, _axes = plt.subplots(1, 3, figsize=(15, 5.4))
    for _ax, _img, _title in zip(_axes, [true_colour(aoi), _eng_rgb, emb_rgb],
                                 ["Sentinel-2, true colour", "Engineered: R = NDVI amplitude, G = NDVI p90, B = NDWI",
                                  "Embedding: 3 principal components as RGB"]):
        _ax.imshow(_img, interpolation="nearest")
        _ax.set_title(_title, fontsize=11)
        _ax.axis("off")
    _fig.tight_layout()
    show(_fig, photo=True)
    return (emb_rgb,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### 👩‍💻 Your turn

    ✏️ Task 2.4

    * (a) Sentinel-2. Name three surfaces you can recognise. What helps you, colour, shape or context?
    * (b) Engineered RGB. Where are the yellow, green, blue and dark pixels? Which land cover do they show?
      What does it show that the true colour image does not?
    * (c) Embedding RGB. Find two places far apart with the same colour. Do they have the same land cover in the Sentinel-2 image?
      What can you say from an embedding colour, and what not? Keep in mind that the RGB shows only three directions out of 128 dimensions.
    """)


@app.cell(hide_code=True)
def _(answers, mo):
    # Text boxes for your answers
    ans_24 = answers(("2.4a", "Three surfaces in Sentinel-2 and what helps you"),
                     ("2.4b", "Yellow, green, blue and dark in the engineered RGB"),
                     ("2.4c", "Same colour in the embedding RGB, and what it tells you"))
    mo.vstack(list(ans_24.values()))
    return (ans_24,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 2.5 Classification accuracy

    The same classifier as in 1.3, with the same pixels and the same labels. Only the description changes.
    For a comparison with the same number of values, the third row squeezes the 128 embedding dimensions into 8 with a PCA.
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
    | Embedding, squeezed to 8 dimensions | the model | 8 | {acc_emb8:.0%} |
    | Embedding, all 128 dimensions | the model | 128 | {acc_emb128:.0%} |
    """)
    return (acc_emb128,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The embedding is a bit better than the eight features, but not by much. In our small area the land cover types differ mainly
    in how green they are and when, and a few indices already capture most of that.

    Embeddings help most when you have only few labels, when one description should serve many tasks or large areas,
    or when several sensors should be combined. They help less when a simple index already answers the question,
    when you need to explain a result, or when your area differs strongly from the data the model was trained on.

    /// admonition | Key message
        type: info

    No model can encode information that is not in its input data. An embedding can reorganise and compress what the satellite measured,
    and it can find patterns you did not think of. It cannot add information that was never observed,
    for example what happened while a pixel was hidden by clouds.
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
    ## Part 3 Spatial context (optional)

    Your engineered features and the TESSERA embedding are both computed from the time series of one single pixel.
    Neither of them looks at the pixels around it.

    ### 3.1 Shuffled pixels

    On the right, the same pixels are moved to random places. Each pixel keeps its whole year.
    A pixel-wise description does not change, every pixel gets the same features and the same embedding as before.
    For you as a human, fields, rivers, roads and villages are gone.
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
    ### 3.2 Spatial features

    If the neighbourhood tells us something about a pixel, a classifier should be able to guess its land cover from the neighbourhood alone.
    After shuffling, this should no longer work.

    We describe the neighbourhood with two features, computed in a window of 5 × 5 pixels (50 m × 50 m) around each pixel.

    * Neighbourhood greenness is the mean NDVI median in the window. High values mean the pixel is surrounded by vegetation,
      low values mean buildings, roads or water around it.
    * Neighbourhood variability is the standard deviation of the NDVI median in the window. This is a simple texture measure.
      A village is a patchwork and varies a lot, a forest or a lake is smooth.

    ▶ The first cell below shows the two features as maps. The second computes the accuracies for the real and the shuffled area.
    """)


@app.cell(hide_code=True)
def _(aoi, features_img, np, plt, show):
    # The two spatial features as maps (real area)
    from scipy.ndimage import uniform_filter

    def spatial_features(img, size=5):
        """Neighbourhood mean and standard deviation of an image in a window of size x size pixels."""
        filled = np.where(np.isfinite(img), img, np.nanmean(img))
        mean = uniform_filter(filled, size)
        sq = uniform_filter(filled ** 2, size)
        return mean, np.sqrt(np.maximum(sq - mean ** 2, 0))

    _m, _t = spatial_features(features_img["NDVI median"])
    _fig, _axes = plt.subplots(1, 2, figsize=(12, 5.3))
    for _ax, _img, _title, _cmap in zip(_axes, [_m, _t], ["Neighbourhood greenness (5 × 5 mean)", "Neighbourhood variability (5 × 5 std)"],
                                        ["YlGn", "magma"]):
        _im = _ax.imshow(np.where(aoi["valid"], _img, np.nan), cmap=_cmap, interpolation="nearest")
        _ax.set_title(_title)
        _ax.axis("off")
        _fig.colorbar(_im, ax=_ax, fraction=0.046, pad=0.03)
    _fig.tight_layout()
    show(_fig, photo=True)
    return (spatial_features,)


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
    spatial_features,
):
    # Spatial features in the real and in the shuffled area, and the accuracies
    _H, _W = aoi["valid"].shape
    _flat = sample["rows"] * _W + sample["cols"]
    _base = features_img["NDVI median"]
    _m_real, _t_real = spatial_features(_base)
    _perm = np.random.default_rng(42).permutation(_H * _W)
    _inv = np.argsort(_perm)                          # where each pixel ends up after shuffling
    _m_shuf, _t_shuf = spatial_features(_base.ravel()[_perm].reshape(_H, _W))
    _sp_real = np.column_stack([_m_real.ravel()[_flat], _t_real.ravel()[_flat]])
    _sp_shuf = np.column_stack([_m_shuf.ravel()[_inv[_flat]], _t_shuf.ravel()[_inv[_flat]]])
    _eng = feature_table(FEATURE_NAMES)
    _y = sample["label"]
    _rows = [
        ("Only the 2 spatial features", "the neighbourhood alone", knn_accuracy(_sp_real, _y), knn_accuracy(_sp_shuf, _y)),
        ("8 engineered features", "the pixel's own time series", acc_eight, acc_eight),
        ("8 engineered + 2 spatial features", "time series and neighbourhood", knn_accuracy(np.column_stack([_eng, _sp_real]), _y),
         knn_accuracy(np.column_stack([_eng, _sp_shuf]), _y)),
        ("Embedding", "the pixel's own time series", acc_emb128, acc_emb128),
    ]
    _chance = 1 / len(sample["classes"])
    mo.md("| Description | Information used | Accuracy, real area | Accuracy, shuffled area |\n|:---|:---|:---|:---|\n" +
          "\n".join(f"| {_n} | {_i} | {_a:.0%} | {_b:.0%} |" for _n, _i, _a, _b in _rows) +
          f"\n\nSame classifier as in 1.3. Guessing at random would give about {_chance:.0%}.")


@app.cell(hide_code=True)
def _(answers, mo):
    # Text box for your answer
    ans_32 = answers(("3.2", "What does the table show? Compare the real and the shuffled area in each row."), rows=4)
    mo.vstack(list(ans_32.values()))
    return (ans_32,)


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
    ## Part 4 Similarity search 👩‍💻

    A typical use of embeddings is similarity search. You point at one place, and the computer finds the places with the most similar description,
    without any labels. You compare two searches.

    * With engineered features, you choose which features count. The search finds the pixels with the smallest distance in your feature space.
    * With the embedding, the search finds the pixels with the highest cosine similarity.

    How to use the tool

    * Choose a place with the sliders for row and column. The small map shows your place (black cross).
    * Choose the engineered features for the search and the number of look-alikes.
    * Pixels closer than 50 m to your place are left out, because they usually belong to the same field or roof.

    ✏️ Tasks

    4.1 Compare the two searches for a meadow or field and for a place in the village.
    Which search finds more look-alikes with the same land cover, and whose NDVI curves follow yours more closely?

    4.2 In one sentence each, what is the strength of the embedding search, and what is the strength of the search with engineered features?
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
    ndvi,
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
        _ax.set_title(f"Look-alikes found with {_name}\n(circles, " + ("on the embedding map)" if _k else "on Sentinel-2)"))
        _ax.axis("off")
        _ax2 = _axes[1, _k]
        _ref_nd = np.where(aoi["masks"][:, _r0, _c0].astype(bool), ndvi(aoi["s2"][:, _r0, _c0]), np.nan)
        _diffs, _lo = [], 0.0
        for _r, _c in zip(_rows, _cols):
            _d, _n = ndvi_series(aoi, _r, _c)
            _ax2.plot(_d, _n, "-", color="#E08214", alpha=0.35, lw=1)
            _lo = min(_lo, float(np.min(_n)) if len(_n) else 0.0)
            _nd_l = np.where(aoi["masks"][:, _r, _c].astype(bool), ndvi(aoi["s2"][:, _r, _c]), np.nan)
            _diffs.append(np.nanmean(np.abs(_nd_l - _ref_nd)))
        _d, _n = ndvi_series(aoi, _r0, _c0)
        _ax2.plot(_d, _n, "o-", color="black", lw=2, ms=3, label="your place")
        _ax2.plot([], [], "-", color="#E08214", label="the look-alikes")
        _lo = min(_lo, float(np.min(_n)) if len(_n) else 0.0)
        _ax2.set(ylim=(min(-0.2, _lo - 0.05), 1.0), ylabel="NDVI",
                 title=f"NDVI time series, look-alikes found with {_name}")
        _ax2.set_xticks(*MONTH_TICKS)
        _ax2.legend(fontsize=9, frameon=False)
        _same = np.mean(_wc[_rows, _cols] == _wc[_r0, _c0])
        _dist = np.median(np.hypot(_rows - _r0, _cols - _c0)) * _px
        _summary.append(f"| {_name} | {_same:.0%} | {np.nanmean(_diffs):.2f} | {_dist:.0f} m |")
    _fig.tight_layout()
    _ref_class = WC_NAMES.get(int(_wc[_r0, _c0]), "?")
    mo.vstack([
        mo.md(f"Your place is {_ref_class} in the land cover map.\n\n"
              "| Search with | Same land cover as your place | NDVI difference to your place | Median distance from your place |\n|:---|:---|:---|:---|\n" + "\n".join(_summary)),
        show(_fig, photo=True),
    ])


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    How to read the result

    * The maps show where the look-alikes are, left from the search with engineered features, right from the search with the embedding.
    * The curves below are a check. Black is the NDVI time series of your place, every orange line is one look-alike.
      If the orange lines follow the black line, the search found pixels that behave like your place through the whole year.
    * If an orange line leaves the black line for a while, that look-alike behaves differently in that part of the year.
      This happens more often with engineered features. Features such as percentiles, median or amplitude summarise the whole year,
      but they do not say when something happens. A meadow that is cut in May and one that is cut in August can have almost the same features.
      The embedding keeps more of the timing, so its look-alikes follow the curve more closely.
    * The table gives the same check as numbers. "NDVI difference" is the average gap between the curves of the look-alikes and your curve
      (0 = identical curves, smaller is better).
    * Most engineered features are computed from the NDVI, so this check favours them a little.
    """)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Similarity map

    The search above shows only the closest pixels. The map below shows the cosine similarity of every pixel to your place.
    Bright pixels have an embedding close to yours, dark pixels a very different one.
    It updates when you move the sliders.
    """)


@app.cell(hide_code=True)
def _(aoi, mo, my_col, my_row, np, plt, show, true_colour, unit):
    # Cosine similarity of every pixel to your place
    _r0, _c0 = my_row.value, my_col.value
    mo.stop(not aoi["valid"][_r0, _c0], mo.md("This pixel has no data. Choose another place."))
    _emb = unit(np.nan_to_num(aoi["embeddings"]))
    _sim = _emb @ _emb[_r0, _c0]
    _sim = np.where(aoi["valid"], _sim, np.nan)
    _fig, _axes = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw=dict(width_ratios=[1, 1.2]))
    _axes[0].imshow(true_colour(aoi), interpolation="nearest")
    _axes[0].set_title("Sentinel-2, true colour")
    _im = _axes[1].imshow(_sim, cmap="magma", vmin=np.nanpercentile(_sim, 2), vmax=1, interpolation="nearest")
    _axes[1].set_title("Cosine similarity to your place")
    _fig.colorbar(_im, ax=_axes[1], fraction=0.046, pad=0.02)
    for _ax in _axes:
        _ax.scatter([_c0], [_r0], s=160, marker="x", c="#00BFFF", linewidths=3)
        _ax.axis("off")
    _fig.tight_layout()
    show(_fig, photo=True)


@app.cell(hide_code=True)
def _(answers, mo):
    # Text boxes for your answers
    ans_4 = answers(("4.1", "Meadow or field, and village. Which search finds more of the same land cover, whose curves follow yours more closely?"),
                    ("4.2", "Strength of the embedding search, strength of the search with engineered features"), rows=4)
    mo.vstack(list(ans_4.values()))
    return (ans_4,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 5 Wrap-up

    Fill in a few keywords for the discussion.
    """)


@app.cell(hide_code=True)
def _(answer_grid, grid_layout, mo):
    # Small table for keywords
    _rows = ["Who decides what matters?", "Does each number have a meaning?", "Can you explain a wrong result?",
             "Does it use the space around a pixel?", "When would you use it?"]
    _cols = ["Engineered features", "Embedding"]
    synthesis_table = answer_grid("Table 5", _rows, _cols, label="Engineered features vs. embedding")
    grid_layout(synthesis_table, "Table 5", _rows, _cols)
    return (synthesis_table,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Outlook

    Next time we stay with embeddings, but move from single pixels to whole maps and through time.
    You will group an area into map units without any labels, and compare the embeddings of 2018 and 2024
    in the Lesachtal in Carinthia, where the storm Vaia threw large areas of forest in October 2018.
    The guiding question is what a change in the embedding tells us, and what it does not.

    ## Your workbook

    Before you leave, download your workbook. It is one HTML page with all questions, your tables and your answers.
    ▶ Run the next two cells, click "Prepare my workbook" and then the download button. Colab forgets everything when the session ends.

    If you also want the whole notebook with all figures, run the last cell and click "Export the whole notebook".
    This runs the notebook once more in the background and takes about a minute. Your answers are included,
    the menus and sliders are shown with their starting values.
    """)


@app.cell(hide_code=True)
def _(mo):
    # Button to prepare your workbook
    prepare = mo.ui.run_button(label="Prepare my workbook")
    prepare
    return (prepare,)


@app.cell(hide_code=True)
def _(answers_text, mo, prepare, workbook_html):
    # Download buttons for your workbook (HTML) and your answers as plain text
    mo.stop(not prepare.value, mo.md("Click the button above. If you change answers afterwards, click it again."))
    mo.hstack([
        mo.download(data=workbook_html().encode("utf8"), filename="my_workbook.html", mimetype="text/html",
                    label="Download my workbook (HTML)"),
        mo.download(data=answers_text().encode("utf8"), filename="my_answers.md", mimetype="text/markdown",
                    label="Download my answers as text"),
    ], justify="start")


@app.cell(hide_code=True)
def _(mo):
    # Button to export the whole notebook with all figures as one HTML file
    export_all = mo.ui.run_button(label="Export the whole notebook")
    export_all
    return (export_all,)


@app.cell(hide_code=True)
def _(export_all, mo):
    # Runs the notebook once more in the background and offers the result for download
    import subprocess as _sp, sys as _sys, os as _os
    mo.stop(not export_all.value)
    try:
        _nb = __file__
    except NameError:
        _nb = "Embeddings_time_first_marimo.py"
    with mo.status.spinner(title="Exporting the notebook, this takes about a minute ..."):
        _res = _sp.run([_sys.executable, "-m", "marimo", "export", "html", _nb, "-o", "my_notebook.html", "-f"],
                       capture_output=True, text=True)
    mo.stop(not _os.path.exists("my_notebook.html"),
            mo.md("The export did not work. In Colab, go back to the launcher tab and run cell 3."))
    with open("my_notebook.html", "rb") as _f:
        _data = _f.read()
    mo.download(data=_data, filename="my_notebook.html", mimetype="text/html", label="Download the whole notebook (HTML)")


if __name__ == "__main__":
    app.run()
