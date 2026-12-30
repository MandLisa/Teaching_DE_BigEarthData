import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    app_title="Finding a cleared forest with embeddings",
    css_file="embeddings.css",
)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Hands-on: finding a cleared forest with embeddings
    ### Digital Earth: Big Earth Data Concepts, representation learning

    You work in the remote sensing team of an environmental agency. Since 2020, forest has been cleared in Grünheide near Berlin to build the Tesla factory. The press reports different areas. Your agency wants its own answer: **where, how much and when was forest cleared between 2019 and 2025?**

    (The agency is made up. The place, the data and the reported numbers are real.)

    **Last time** you used the cosine similarity to compare the embeddings of different land cover classes. **Today** you always stay at the same pixel and compare it with itself in another year.


    Run the cells from top to bottom with ▶ or Shift + Enter. ✏️ marks a task and 💬 a question. Work in pairs.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Setup

    Run the next cells. Loading the data takes two to four minutes. Go on when you see "All data loaded".
    """)
    return


@app.cell
def _():
    # The Python packages for this notebook
    import marimo as mo                               # the notebook with its menus and sliders
    import matplotlib.pyplot as plt                   # figures
    import numpy as np                                # calculations with arrays
    import planetary_computer                         # access to the Sentinel-2 archive
    from geotessera import GeoTesseraZarr             # downloads the TESSERA embeddings
    from odc.stac import load as load_images          # loads satellite images on the same grid as the embeddings
    from pystac_client import Client                  # searches for satellite images
    from sklearn.decomposition import PCA             # turns 128 dimensions into 3 colours
    return (Client, GeoTesseraZarr, PCA, load_images, mo, np, planetary_computer, plt,)


@app.cell(hide_code=True)
def _(mo, plt):
    # Helper functions for figures, menus and your answers
    import datetime
    import html
    import io
    import json
    import logging
    import os
    import warnings

    warnings.filterwarnings("ignore")
    for _name in ("matplotlib.font_manager", "geotessera"):
        logging.getLogger(_name).setLevel(logging.ERROR)
    plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 11,
                         "axes.titlesize": 12, "axes.labelsize": 11})
    ORANGE, BLUE = "#C8641E", "#0B3D61"


    def show(fig, dpi=130, photo=False):
        """Show a matplotlib figure."""
        _buf = io.BytesIO()
        if photo:
            fig.savefig(_buf, format="jpg", dpi=dpi, bbox_inches="tight", pil_kwargs={"quality": 92})
        else:
            fig.savefig(_buf, format="png", dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        return mo.image(_buf.getvalue())


    def mark(ax, row, col, colour="yellow"):
        """Mark a place on a map."""
        ax.plot(col, row, "s", ms=11, mfc="none", mec="black", mew=4)
        ax.plot(col, row, "s", ms=11, mfc="none", mec=colour, mew=2)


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
                f"<h1>My answers, finding a cleared forest with embeddings</h1>"
                f"<p>Digital Earth: Big Earth Data Concepts, saved {datetime.date.today():%d %B %Y}</p>"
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


    # ---- Your settings (menus and sliders), saved so that the exported notebook shows your figures ------------
    SETTINGS_FILE = "my_settings.json"
    try:
        with open(SETTINGS_FILE) as _f:
            SETTINGS = json.load(_f)
    except (OSError, ValueError):
        SETTINGS = {}


    def setting(key, default, allowed=None):
        """The last value of a menu or slider, or the default."""
        _v = SETTINGS.get(key, default)
        return _v if allowed is None or _v in allowed else default


    def store(key):
        """Function that saves a menu or slider when it is changed."""
        def _save(value):
            SETTINGS[key] = value
            with open(SETTINGS_FILE, "w") as _f:
                json.dump(SETTINGS, _f)
        return _save


    def year_menu(key, years, default, label):
        """Menu with years."""
        _names = [str(_y) for _y in years]
        return mo.ui.dropdown({str(_y): _y for _y in years}, value=str(setting(key, default, years)) if default in years else _names[0],
                              label=label, on_change=store(key))


    def choice(key, question, options):
        """A question with fixed answers."""
        WORKBOOK[key] = dict(kind="question", label=question)
        _old = SAVED_ANSWERS.get(key)
        return mo.ui.radio(options, value=_old if _old in options else None, label=f"💬 {key}  {question}",
                           on_change=lambda v: save_answer(key, v or ""))


    def feedback(radio, right, why):
        """Tell if the answer is right, and why."""
        mo.stop(radio.value is None, mo.md("Choose an answer."))
        return mo.md(("Yes. " if radio.value == right else f"Not quite. The right answer is “{right}”. ") + why)
    return (ANSWERS_FILE, BLUE, ORANGE, SAVED_ANSWERS, SETTINGS, SETTINGS_FILE, WORKBOOK, answer_grid, answers, answers_text, choice, datetime, feedback, grid_layout, html, io, json, logging, mark, os, save_answer, setting, show, store, warnings, workbook_html, year_menu,)


@app.cell
def _():
    # The place and the years
    CENTRE = (13.7909, 52.3956)      # longitude and latitude of the factory
    SIZE_KM = 4                      # our area is 4 km x 4 km
    YEARS = list(range(2018, 2026))  # 2018, 2019, ... 2025
    return (CENTRE, SIZE_KM, YEARS,)


@app.cell
def _(CENTRE, GeoTesseraZarr, SIZE_KM, YEARS, mo, np):
    # Download the TESSERA embeddings, one per pixel and year
    lon, lat = CENTRE
    half_lat = SIZE_KM / 2 / 111.2                        # half the size of the area in degrees (1 degree of latitude = 111.2 km)
    half_lon = half_lat / np.cos(np.radians(lat))         # degrees of longitude are shorter
    AREA = (lon - half_lon, lat - half_lat, lon + half_lon, lat + half_lat)      # west, south, east, north

    with mo.persistent_cache("embeddings"):               # keeps the data, so we download only once
        EMB = {}                                          # EMB[2019] will hold the embeddings of 2019
        for emb_year in YEARS:
            values, GRID, CRS = GeoTesseraZarr().read_region(AREA, year=emb_year)
            EMB[emb_year] = values.astype("float16")      # smaller numbers need less memory

    H, W, DIMENSIONS = EMB[2019].shape
    print(f"{len(EMB)} years, {H} x {W} pixels, {DIMENSIONS} dimensions per pixel")
    return (AREA, CRS, DIMENSIONS, EMB, GRID, H, W, emb_year, half_lat, half_lon, lat, lon, values,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The next cell loads one clear Sentinel-2 image per summer. The code is longer because it has to find days without clouds, so it is hidden.
    """)
    return


@app.cell(hide_code=True)
def _(AREA, CENTRE, CRS, Client, GRID, H, SIZE_KM, W, YEARS, json, load_images, mo, np, os, planetary_computer):
    # Load one clear Sentinel-2 image per year, and prepare the maps
    def _load_images(bbox, shape, transform, crs, name):
        """The clearest Sentinel-2 image of each summer, from the Microsoft Planetary Computer."""
        if os.path.exists(name):
            _f = np.load(name)
            return {int(k[1:]): _f[k] for k in _f.files if k.startswith("i")}, json.loads(str(_f["days"]))
        from affine import Affine
        from odc.geo.geobox import GeoBox
        _cat = Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=planetary_computer.sign_inplace)
        _box = GeoBox(shape, Affine(*transform), crs)       # the same 10 m grid as the embeddings
        _img, _days = {}, {}
        for _y in mo.status.progress_bar(YEARS, title="Loading the satellite images", remove_on_exit=True):
            try:
                _items = list(_cat.search(collections=["sentinel-2-l2a"], bbox=bbox, datetime=f"{_y}-06-01/{_y}-09-30",
                                          query={"eo:cloud_cover": {"lt": 60}}).items())
                _best = None
                for _it in sorted(_items, key=lambda i: i.properties["eo:cloud_cover"])[:6]:
                    _scl = load_images([_it], bands=["SCL"], geobox=_box, resampling="nearest")["SCL"].values[0]
                    _clear = np.isin(_scl, [4, 5, 6, 7]).mean()
                    if _best is None or _clear > _best[0]:
                        _best = (_clear, _it)
                    if _clear > 0.97:
                        break
                _ds = load_images([_best[1]], bands=["B04", "B03", "B02"], geobox=_box, resampling="nearest")
                _rgb = np.stack([_ds[_b].values[0] for _b in ("B04", "B03", "B02")], -1).astype(np.float32)
                _lo, _hi = np.percentile(_rgb[_rgb > 0], [1, 98])
                _img[_y] = (255 * np.clip((_rgb - _lo) / max(_hi - _lo, 1), 0, 1) ** 0.8).astype(np.uint8)
                _days[str(_y)] = f"{_best[1].datetime:%d %B %Y}"
            except Exception as _err:
                print(f"No satellite image for {_y} ({type(_err).__name__}). The embeddings still work.")
        if len(_img) == len(YEARS):                         # keep only a complete set
            np.savez(name, days=json.dumps(_days), **{f"i{_y}": _i for _y, _i in _img.items()})
        return _img, _days



    _transform = np.array(list(GRID)[:6], float)
    IMG, IMG_DAY = _load_images(AREA, (H, W), _transform, str(CRS), f"images_{CENTRE[0]}_{CENTRE[1]}_{SIZE_KM}_{YEARS[0]}_{YEARS[-1]}.npz")

    from matplotlib.path import Path as _Path
    from rasterio.warp import transform as _warp


    def _to_grid(points):
        """Longitude and latitude to column and row."""
        _x, _y = _warp("EPSG:4326", str(CRS), [_p[0] for _p in points], [_p[1] for _p in points])
        return [(_v - _transform[2]) / _transform[0] for _v in _x], [(_v - _transform[5]) / _transform[4] for _v in _y]


    # three places that we will look at more closely (row, column)
    _cols, _rows = _to_grid([CENTRE, (13.79811, 52.40224), (13.77976, 52.39544)])
    FACTORY, NORTH, FOREST = [(int(_r), int(_c)) for _r, _c in zip(_rows, _cols)]

    # the factory site, drawn by hand on a Sentinel-2 image, between motorway, railway and road
    _outline = [(13.78684, 52.40791), (13.80269, 52.40743), (13.81416, 52.40695), (13.81461, 52.40583), (13.81527, 52.40403),
                (13.81396, 52.40224), (13.80924, 52.40040), (13.80531, 52.39880), (13.80309, 52.39720), (13.80223, 52.39544),
                (13.80204, 52.39344), (13.79876, 52.39116), (13.79352, 52.39016), (13.78763, 52.38920), (13.78710, 52.39144)]
    _cols, _rows = _to_grid(_outline + _outline[:1])
    OUTLINE_COL, OUTLINE_ROW = [_c - 0.5 for _c in _cols], [_r - 0.5 for _r in _rows]
    _cc, _rr = np.meshgrid(np.arange(W), np.arange(H))
    SITE = _Path(list(zip(OUTLINE_COL, OUTLINE_ROW))).contains_points(np.c_[_cc.ravel(), _rr.ravel()]).reshape(H, W)      # True inside the site


    def photo(ax, year):
        """Draw the satellite image of one year."""
        if year in IMG:
            ax.imshow(IMG[year], interpolation="nearest")
        else:
            ax.set_facecolor("#EEEEEE")
            ax.set_xlim(0, W); ax.set_ylim(H, 0)
        ax.set_title(f"Sentinel-2, {IMG_DAY.get(str(year), str(year) + ' (no image)')}")


    def marked(ax, mask, year):
        """Show the marked pixels in yellow on a grey satellite image, with the outline of the site in blue."""
        _grey = IMG[year].mean(-1) / 255 if year in IMG else np.full((H, W), 0.5)
        _show = np.repeat((0.25 + 0.6 * _grey)[..., None], 3, -1)
        _show[mask] = [1.0, 0.85, 0.1]
        ax.imshow(_show, interpolation="nearest")
        ax.plot(OUTLINE_COL, OUTLINE_ROW, color="#00BFFF", lw=2)
        ax.axis("off")


    mo.md("**All data loaded.**")
    return (FACTORY, FOREST, IMG, IMG_DAY, NORTH, OUTLINE_COL, OUTLINE_ROW, SITE, marked, photo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    You have two datasets.

    * **TESSERA embeddings**, one per pixel and year. Each one covers a whole calendar year, from January to December.
    * **Sentinel-2**, one clear summer day per year. We use it to check what is really there.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 1 What do we see?

    ✏️ Move the slider through the years. When does the forest disappear in the image, and when in the embedding?

    The colours work like last time. They have no meaning of their own, but similar colours stand for similar embeddings.
    """)
    return


@app.cell(hide_code=True)
def _(EMB, H, PCA, W, YEARS, mo, np, setting, store):
    # Colours for the embeddings, the same for all years
    _all = np.concatenate([EMB[_y].reshape(-1, 128)[::23] for _y in YEARS]).astype(np.float32)
    _all = _all[np.isfinite(_all).all(-1)]
    _pca = PCA(3, random_state=0).fit(_all)
    _lo, _hi = np.percentile(_pca.transform(_all), [2, 98], axis=0)
    EMB_RGB = {}
    for _y in YEARS:
        _ok = np.isfinite(EMB[_y]).all(-1)
        _rgb = np.ones((H, W, 3), np.float32)
        _rgb[_ok] = np.clip((_pca.transform(EMB[_y][_ok].astype(np.float32)) - _lo) / (_hi - _lo), 0, 1)
        EMB_RGB[_y] = _rgb
    look_year = mo.ui.slider(steps=YEARS, value=setting("look_year", YEARS[0], YEARS), label=f"{YEARS[0]} to {YEARS[-1]}", on_change=store("look_year"))
    look_year
    return (EMB_RGB, look_year,)


@app.cell(hide_code=True)
def _(EMB_RGB, look_year, photo, plt, show):
    # Satellite image and embedding of the chosen year
    _fig, _ax = plt.subplots(1, 2, figsize=(13, 6.4))
    photo(_ax[0], look_year.value)
    _ax[1].imshow(EMB_RGB[look_year.value], interpolation="nearest")
    _ax[1].set_title(f"TESSERA embedding {look_year.value}, 128 dimensions shown as 3 colours")
    for _a in _ax:
        _a.axis("off")
    _fig.tight_layout()
    show(_fig, photo=True)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 2 How do we measure change?

    We start with one pixel and two years.

    ✏️ Start with a forest that was not cut. Then switch to the factory. How do the two rows change?
    """)
    return


@app.cell(hide_code=True)
def _(FACTORY, FOREST, YEARS, mo, setting, store, year_menu):
    # Menus for the pixel and the two years
    PIXELS = {"a forest that was not cut": FOREST, "the factory": FACTORY}
    pixel = mo.ui.dropdown(list(PIXELS), value=setting("pixel", list(PIXELS)[0], list(PIXELS)), label="pixel", on_change=store("pixel"))
    year_1 = year_menu("year_1", YEARS, 2019, "year 1")
    year_2 = year_menu("year_2", YEARS, 2020, "year 2")
    mo.hstack([pixel, year_1, year_2], justify="start", gap=2)
    return (PIXELS, pixel, year_1, year_2,)


@app.cell(hide_code=True)
def _(BLUE, EMB, IMG, ORANGE, PIXELS, mark, np, pixel, plt, show, year_1, year_2):
    # The pixel in the satellite image, and its two embeddings
    _r, _c = PIXELS[pixel.value]
    _e = [EMB[_y][_r, _c].astype(float) for _y in (year_1.value, year_2.value)]
    _m = np.abs(_e).max()
    _fig, _ax = plt.subplots(2, 2, figsize=(14, 4.2), layout="constrained", gridspec_kw=dict(width_ratios=[1, 6.5]))
    for _k, (_y, _colour) in enumerate(((year_1.value, BLUE), (year_2.value, ORANGE))):
        if _y in IMG:
            _ax[_k, 0].imshow(IMG[_y][_r - 30:_r + 31, _c - 30:_c + 31], interpolation="nearest")
            mark(_ax[_k, 0], 30, 30)
        _ax[_k, 0].axis("off")
        _im = _ax[_k, 1].imshow(_e[_k][None], cmap="RdBu_r", vmin=-_m, vmax=_m, aspect="auto", interpolation="nearest")
        _ax[_k, 1].set_yticks([])
        _ax[_k, 1].set_xticks([0, 31, 63, 95, 127], [1, 32, 64, 96, 128])
        _ax[_k, 1].set_title(f"Embedding of this pixel in {_y}", color=_colour, loc="left")
    _ax[1, 1].set_xlabel("dimension")
    _fig.colorbar(_im, ax=_ax[:, 1], label="value")
    show(_fig)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Each row shows the 128 dimensions of this pixel in one year. If nothing changed, both rows look almost the same.

    ### From similarity to difference

    You know the cosine similarity from last time. It is high when two embeddings are alike. Now we look for change, so we turn it around.

    > **difference = 1 - cosine similarity**
    >
    > **low** = little has changed, **high** = a lot has changed
    """)
    return


@app.cell
def _(EMB, PIXELS, np, pixel, year_1, year_2):
    # Cosine similarity and difference for the pixel and the years you chose
    a = EMB[year_1.value][PIXELS[pixel.value]].astype(float)          # the 128 dimensions in year 1
    b = EMB[year_2.value][PIXELS[pixel.value]].astype(float)          # the 128 dimensions in year 2

    dot_product = (a * b).sum()
    similarity = dot_product / (np.linalg.norm(a) * np.linalg.norm(b))
    change = 1 - similarity

    print("cosine similarity:", round(similarity, 2))
    print("difference:       ", round(change, 2))
    return (a, b, change, dot_product, similarity,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Similarity is an angle

    You can think of an embedding as an **arrow**. An arrow with two dimensions is easy to draw, the first value goes to the right and the second one goes up. Our arrows have 128 dimensions. We cannot draw them, but the maths is the same, and two arrows always have an angle between them.

    * If both arrows point in the same direction, the embeddings have the same pattern. The angle is 0°.
    * The more the patterns differ, the larger the angle.

    The **cosine similarity** is the cosine of this angle. We calculated it above from the 128 dimensions, so we also know the angle.

    The figure on the left shows the angle for your pixel. The curves on the right are the same for all pixels. They show the cosine for every angle from 0° to 180° (green), and 1 minus this value (black). The two dots are your pixel.
    """)
    return


@app.cell(hide_code=True)
def _(BLUE, ORANGE, change, np, plt, show, similarity, year_1, year_2):
    # The angle between the two embeddings, and what it means for similarity and difference
    _deg = np.degrees(np.arccos(np.clip(similarity, -1, 1)))
    _t = np.radians(_deg)
    _fig, _ax = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw=dict(width_ratios=[1, 1.35]), layout="constrained")
    _arc = np.linspace(0, _t, 60)
    _ax[0].plot(0.35 * np.cos(_arc), 0.35 * np.sin(_arc), color="0.5", lw=1.5)
    for _v, _colour in (((1, 0), BLUE), ((np.cos(_t), np.sin(_t)), ORANGE)):
        _ax[0].annotate("", xy=_v, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", lw=3, color=_colour, shrinkA=0, shrinkB=0, mutation_scale=18))
    _ax[0].text(1, -0.09, f"embedding {year_1.value}", color=BLUE, ha="center", va="top")
    _ax[0].text(np.cos(_t), np.sin(_t) + 0.09, f"embedding {year_2.value}", color=ORANGE, ha="center", va="bottom")
    _ax[0].set_title(f"Angle between the two embeddings: {_deg:.0f}°")
    _ax[0].set_xlim(-1.5, 1.5); _ax[0].set_ylim(-0.35, 1.35); _ax[0].set_aspect("equal"); _ax[0].axis("off")
    _w = np.arange(0, 181)
    for _curve, _value, _colour, _name in ((np.cos(np.radians(_w)), similarity, "#5B8E7D", "cosine similarity"), (1 - np.cos(np.radians(_w)), change, "0.25", "difference")):
        _ax[1].plot(_w, _curve, color=_colour, lw=2.5)
        _ax[1].text(184, _curve[-1], _name, color=_colour, va="center")
        _ax[1].plot(_deg, _value, "o", ms=9, color=_colour)
        _up = _value >= max(similarity, change)
        _ax[1].annotate(f"{_value:.2f}", (_deg, _value), xytext=(0, 9 if _up else -9), textcoords="offset points", ha="center", va="bottom" if _up else "top", color=_colour, fontweight="bold")
    _ax[1].axvline(_deg, color="0.6", lw=1, ls=":")
    _ax[1].axhline(0, color="0.85", lw=1, zorder=0)
    _ax[1].set_xticks([0, 45, 90, 135, 180]); _ax[1].set_xlim(-5, 235); _ax[1].set_ylim(-1.15, 2.3)
    _ax[1].set_xlabel("angle in degrees"); _ax[1].set_title("The larger the angle, the larger the difference")
    show(_fig)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    | Angle | Cosine similarity | Difference | Meaning |
    |:---|:---|:---|:---|
    | 0° | 1 | 0 | the two embeddings are the same, nothing changed |
    | 90° | 0 | 1 | the two embeddings have nothing in common |
    | 180° | -1 | 2 | every dimension has the opposite sign. You will hardly see this in real data. Even when a forest becomes a factory, some dimensions stay similar |
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 3 Where was forest cleared, and how much?

    ### 3.1 The change map

    Now we do the same calculation for every pixel and every pair of years.
    """)
    return


@app.cell
def _(EMB, YEARS, np):
    # The difference between two embeddings, for all pixels at once
    def difference(a, b):
        a, b = a.astype("float32"), b.astype("float32")
        similarity = (a * b).sum(axis=-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))      # axis=-1: over the 128 dimensions
        return 1 - similarity


    DIFF = {}                                             # DIFF[(2019, 2021)] will be the map of differences from 2019 to 2021
    for first in YEARS:
        for second in YEARS:
            if first < second:
                DIFF[(first, second)] = difference(EMB[first], EMB[second])
    return (DIFF, difference, first, second,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ✏️ Task 3.1 Start with 2018 and 2019. Nothing was cleared in these years. What does the map look like? Then compare 2019 with 2021.

    The blue line shows the factory site. It helps you to find the same place in all images. Later, we only count hectares inside this line, because other places change for other reasons.
    """)
    return


@app.cell(hide_code=True)
def _(YEARS, mo, year_menu):
    # Menus for the two years
    year_a = year_menu("year_a", YEARS[:-1], 2018, "from")
    year_b = year_menu("year_b", YEARS[1:], 2019, "to")
    mo.hstack([year_a, year_b], justify="start", gap=2)
    return (year_a, year_b,)


@app.cell(hide_code=True)
def _(DIFF, EMB_RGB, OUTLINE_COL, OUTLINE_ROW, mo, photo, plt, show, year_a, year_b):
    # Satellite images, embeddings and the difference between the two years
    mo.stop(year_a.value >= year_b.value, mo.md("The second year must be later than the first year."))
    _fig, _ax = plt.subplot_mosaic([["s1", "s2", "d"], ["e1", "e2", "d"]], figsize=(15, 7.6), width_ratios=[1, 1, 2.05], layout="constrained")
    for _k, _y in (("1", year_a.value), ("2", year_b.value)):
        photo(_ax["s" + _k], _y)
        _ax["e" + _k].imshow(EMB_RGB[_y], interpolation="nearest"); _ax["e" + _k].set_title(f"Embedding {_y}")
    _im = _ax["d"].imshow(DIFF[(year_a.value, year_b.value)], cmap="magma", vmin=0, vmax=0.8, interpolation="nearest")
    _ax["d"].set_title(f"Difference of the embeddings, {year_a.value} to {year_b.value}", fontsize=14)
    for _a in _ax.values():
        _a.plot(OUTLINE_COL, OUTLINE_ROW, color="#00BFFF", lw=1.5); _a.axis("off")
    _fig.colorbar(_im, ax=_ax["d"], shrink=0.75, extend="max").set_label("low = similar, high = different")
    show(_fig, photo=True)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.2 From a difference to a yes or no

    To count hectares, we have to decide for every pixel if it changed or not. The **threshold** is the line between yes and no.

    | Threshold | What happens |
    |:---|:---|
    | too low | normal differences between two years are marked as well |
    | too high | parts of the clearing are missing |

    There are three common ways to choose it.

    * **By eye.** You try values until the map looks right. This is quick, but another person will choose another value.
    * **With a known number.** You take the value that fits a reported area best. This is what you do now.
    * **Automatically.** Otsu's method tries every possible threshold. Each one splits the pixels into two groups. The method takes the threshold where the values within each group are most alike. This works well if there really are two groups, here forest that stayed and forest that was cut.

    The Ministry of the Environment of Brandenburg reported **164 ha** of cleared forest by March 2022. The 2021 embedding covers this.

    ✏️ Task 3.2 Move the slider until your map shows about 164 ha for 2021. How close is your threshold to the automatic one?
    """)
    return


@app.cell(hide_code=True)
def _(mo, setting, store):
    # Slider for the threshold
    site_threshold = mo.ui.slider(0.04, 1.0, step=0.02, value=setting("site_threshold", 0.2), label="threshold", show_value=True, full_width=True, on_change=store("site_threshold"))
    site_threshold
    return (site_threshold,)


@app.cell
def _(DIFF, SITE, site_threshold):
    # From differences to hectares
    threshold = site_threshold.value
    changed = DIFF[(2019, 2021)] > threshold              # True or False for every pixel
    hectares = (changed & SITE).sum() / 100               # a pixel is 10 m x 10 m, so 100 pixels are 1 hectare

    print(f"cleared until 2021: {hectares:.0f} ha")
    return (changed, hectares, threshold,)


@app.cell(hide_code=True)
def _(DIFF, ORANGE, SITE, marked, mo, np, plt, show, site_threshold):
    # Your map for 2021, your threshold and the automatic one
    def otsu(values):
        """The threshold that separates the values best into two groups (Otsu's method)."""
        _n, _edges = np.histogram(values, 200)
        _x = (_edges[:-1] + _edges[1:]) / 2
        _low = np.cumsum(_n); _high = _n.sum() - _low                      # size of the two groups
        _sum = np.cumsum(_n * _x)
        _ok = (_low > 0) & (_high > 0)
        _gap = _sum[_ok] / _low[_ok] - (_sum[-1] - _sum[_ok]) / _high[_ok]   # distance between the two means
        return float(_edges[1:][_ok][np.argmax(_low[_ok] * _high[_ok] * _gap ** 2)])


    _d = np.nan_to_num(DIFF[(2019, 2021)])
    _auto = otsu(_d[SITE])
    _ha = lambda _limit: ((_d > _limit) & SITE).sum() / 100
    _fig, _ax = plt.subplots(1, 2, figsize=(14, 5.4), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1.3]))
    marked(_ax[0], (_d > site_threshold.value) & SITE, 2021)
    _ax[0].set_title("Yellow: changed between 2019 and 2021")
    _ax[1].hist(_d[SITE], bins=np.arange(0, 1.32, 0.02), color="#8FA3B0")
    _ax[1].axvline(site_threshold.value, color=ORANGE, lw=3, label=f"your threshold ({site_threshold.value:.2f})")
    _ax[1].axvline(_auto, color="k", lw=2, ls="--", label=f"automatic, Otsu ({_auto:.2f})")
    _top = _ax[1].get_ylim()[1]
    _ax[1].set_ylim(0, 1.2 * _top)
    _ax[1].text(site_threshold.value - 0.02, 1.15 * _top, "not changed", ha="right", va="top", color="0.35")
    _ax[1].text(site_threshold.value + 0.02, 1.15 * _top, "changed", ha="left", va="top", color=ORANGE, bbox=dict(fc="white", ec="none", pad=1.5))
    _ax[1].set_xlim(-0.15, 1.3); _ax[1].set_xlabel("difference between 2019 and 2021"); _ax[1].set_ylabel("number of pixels inside the site")
    _ax[1].legend(frameon=False, loc="center right")
    mo.vstack([show(_fig, photo=True),
               mo.md(f"| | threshold | cleared until 2021 |\n|:---|:---|:---|\n| your map | {site_threshold.value:.2f} | **{_ha(site_threshold.value):.0f} ha** |\n| automatic | {_auto:.2f} | {_ha(_auto):.0f} ha |\n| reported | | 164 ha |")])
    return (otsu,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.3 Does your threshold find the next clearing?

    Your threshold fits 2021, because you chose it that way. But does it also work for a clearing that you did not use? In October 2022, more forest was cut. If your threshold is good, your map finds this part, too.

    ✏️ Task 3.3

    1. Do not change the threshold.
    2. Look at the orange line. How many hectares were added between 2021 and 2023?
    3. Turn on the switch. Now you see what the press reported. Compare it with your numbers.
    """)
    return


@app.cell(hide_code=True)
def _(mo, setting, store):
    # Switch for the other reported numbers
    show_reported = mo.ui.switch(value=setting("show_reported", False), label="Show the reported numbers", on_change=store("show_reported"))
    show_reported
    return (show_reported,)


@app.cell(hide_code=True)
def _(DIFF, ORANGE, SITE, YEARS, mo, plt, show, show_reported, threshold):
    # Your area for every year, compared with the reported numbers
    _later = [_y for _y in YEARS if _y >= 2020]
    _area = [((DIFF[(2019, _y)] > threshold) & SITE).sum() / 100 for _y in _later]
    _whole = SITE.sum() / 100
    _fig, _ax = plt.subplots(figsize=(11, 5))
    _ax.plot(_later, _area, "o-", color=ORANGE, lw=2.5, ms=7)
    for _x, _v in zip(_later, _area):
        _ax.annotate(f"{_v:.0f}", (_x, _v), xytext=(-4, 9), textcoords="offset points", ha="right", color=ORANGE, fontweight="bold")
    _ax.text(2025.12, _area[-1] - 12, "your map", color=ORANGE, fontweight="bold", va="center")
    _ax.axhline(_whole, color="0.6", ls=":", lw=1.5)
    _ax.text(2019.75, _whole + 5, f"the whole site has {_whole:.0f} ha", color="0.4", fontsize=10)
    _known = [(2021, 164, "164 ha, ministry\n(used for your threshold)", "k")]
    if show_reported.value:
        _known += [(2020, 92, "92 ha, Tagesspiegel", "white"), (2023, 234, "234 ha, dpa", "white"), (2023, 329, "329 ha, Kayrros", "white")]
    for _x, _v, _name, _fill in _known:
        _ax.plot(_x, _v, "s", ms=9, mfc=_fill, mec="k", mew=2, zorder=5)
        _ax.annotate(_name, (_x, _v), xytext=(11, -4), textcoords="offset points", va="top" if _v < 300 else "center", fontsize=10)
    _ax.set_xlim(2019.7, 2025.95); _ax.set_ylim(0, 370); _ax.set_xticks(_later)
    _ax.set_ylabel("cleared area in ha"); _ax.set_title("Cleared since 2019, inside the site")
    _fig.tight_layout()
    _table = """
    | Reported area | Source |
    |:---|:---|
    | 92 ha released for clearing in February 2020 | Tagesspiegel |
    | 70 ha more from October 2022. Together with the 164 ha before, this makes 234 ha | dpa, sum by us |
    | 329 ha cleared between March 2020 and May 2023 | Kayrros, a company that analyses satellite images, in The Guardian |
    """
    mo.vstack([show(_fig)] + ([mo.md(_table)] if show_reported.value else []))
    return


@app.cell(hide_code=True)
def _(answers, mo):
    # Text box for your answer
    ans_31 = answers(("3.1", "Discuss with your neighbour for five minutes. The embeddings only tell you that a pixel looks different over the whole year. What could make your area larger or smaller than the forest that was really cut? And why could Kayrros get 329 ha?"), rows=5)
    mo.vstack(list(ans_31.values()))
    return (ans_31,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.4 How much does the result depend on the threshold?

    Between 2018 and 2019, nothing was cleared for the factory. If a map marks pixels inside the site in these years, they are **false positives**.

    ✏️ Task 3.4 Here is a second slider, only for this test. It starts with a low threshold.

    1. How many hectares are false positives?
    2. Move the slider to the right until they are gone.
    3. Look at the orange curve. Between which thresholds does the cleared area hardly change?
    """)
    return


@app.cell(hide_code=True)
def _(mo, setting, store):
    # Slider for the test
    test_threshold = mo.ui.slider(0.04, 1.0, step=0.02, value=setting("test_threshold", 0.1), label="threshold for this test", show_value=True, full_width=True, on_change=store("test_threshold"))
    test_threshold
    return (test_threshold,)


@app.cell(hide_code=True)
def _(BLUE, DIFF, ORANGE, SITE, marked, np, plt, show, test_threshold, threshold):
    # The same threshold for a year without clearing and for the years with clearing
    _quiet, _real = DIFF[(2018, 2019)], DIFF[(2019, 2021)]
    _limit = test_threshold.value
    _fig, _ax = plt.subplots(1, 3, figsize=(15.5, 5), layout="constrained", gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
    for _a, _d, _year, _title in ((_ax[0], _quiet, 2019, "2018 to 2019, false positives"), (_ax[1], _real, 2021, "2019 to 2021, clearing")):
        marked(_a, (_d > _limit) & SITE, _year); _a.set_title(f"{_title}: {((_d > _limit) & SITE).sum() / 100:.0f} ha")
    _t = np.arange(0.04, 1.01, 0.02)
    for _d, _colour, _name in ((_real, ORANGE, "2019 to 2021, clearing"), (_quiet, "0.45", "2018 to 2019, false positives")):
        _ax[2].plot(_t, [((_d > _x) & SITE).sum() / 100 for _x in _t], color=_colour, lw=2.5, label=_name)
    _ax[2].axvline(_limit, color=BLUE, lw=1.5, ls="--", label="threshold for this test")
    _ax[2].axvline(threshold, color="k", lw=1.5, ls=":", label="your threshold from 3.2")
    _ax[2].set_xlabel("threshold"); _ax[2].set_ylabel("marked area in ha"); _ax[2].set_title("What the threshold does"); _ax[2].legend(frameon=False, fontsize=9.5)
    show(_fig, photo=True)
    return


@app.cell(hide_code=True)
def _(answers, mo):
    # Text box for your answer
    ans_32 = answers(("3.2", "Is your threshold from 3.2 a safe choice? Use both curves. And why are the embeddings of 2018 and 2019 not exactly the same, although nothing was cleared?"))
    mo.vstack(list(ans_32.values()))
    return (ans_32,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 4 When was it cleared?

    ### 4.1 Three places, three curves

    2019 is the last year before the clearing, so we compare every year with 2019. Each curve belongs to one place. One place was cleared at the beginning of 2020, one at the end of 2022, and one is still forest today.

    ✏️ Task 4.1 Which curve is which? Choose first, then turn on the switch.
    """)
    return


@app.cell(hide_code=True)
def _(BLUE, DIFF, FACTORY, FOREST, NORTH, ORANGE, YEARS, np, plt, show):
    # Three places and their curves
    THREE = {"A": NORTH, "B": FOREST, "C": FACTORY}
    _years = [_y for _y in YEARS if _y >= 2019]
    _fig, _ax = plt.subplots(figsize=(10, 4))
    for (_name, (_r, _c)), _colour in zip(THREE.items(), ("#5B8E7D", BLUE, ORANGE)):
        _line = [0] + [float(np.nanmean(DIFF[(2019, _y)][_r - 1:_r + 2, _c - 1:_c + 2])) for _y in _years[1:]]      # mean of 3 x 3 pixels
        _ax.plot(_years, _line, "o-", color=_colour, lw=2.5)
        _ax.text(_years[-1] + 0.1, _line[-1], _name, color=_colour, fontsize=15, fontweight="bold", va="center")
    _ax.set_ylim(bottom=0); _ax.set_xticks(_years); _ax.set_ylabel("difference from 2019")
    _fig.tight_layout()
    show(_fig)
    return (THREE,)


@app.cell(hide_code=True)
def _(mo, setting, store):
    # Menus for your guesses and the switch that shows the answers
    _kinds = ["cleared at the beginning of 2020", "cleared at the end of 2022", "still forest"]
    guess = mo.ui.array([mo.ui.dropdown(_kinds, value=setting(f"guess_{_k}", None, _kinds), label=_k, on_change=store(f"guess_{_k}")) for _k in "ABC"])
    show_three = mo.ui.switch(value=setting("show_three", False), label="Show the places", on_change=store("show_three"))
    mo.vstack([mo.hstack(list(guess), justify="start", gap=2), show_three])
    return (guess, show_three,)


@app.cell(hide_code=True)
def _(IMG, THREE, YEARS, guess, mark, mo, plt, show, show_three):
    # The three places in the satellite images
    mo.stop(not show_three.value)
    _years = [_y for _y in YEARS if _y >= 2019]
    _fig, _ax = plt.subplots(3, len(_years), figsize=(2 * len(_years), 6.6), layout="constrained")
    for _line, (_name, (_r, _c)) in zip(_ax, THREE.items()):
        for _a, _y in zip(_line, _years):
            if _y in IMG:
                _a.imshow(IMG[_y][_r - 30:_r + 31, _c - 30:_c + 31], interpolation="nearest")
                mark(_a, 30, 30)
            _a.set_title(f"{_name}  {_y}", fontsize=11); _a.axis("off")
    _hits = sum(_g == _t for _g, _t in zip(guess.value, ["cleared at the end of 2022", "still forest", "cleared at the beginning of 2020"]))
    mo.vstack([mo.md((f"You have {_hits} of 3 right. " if all(guess.value) else "") + "A was cleared at the end of 2022, B is still forest, and C is the factory, cleared at the beginning of 2020."),
               show(_fig, photo=True),
               mo.md("**A clearing looks like a step.** The curve goes up and stays up. The forest stays low, but not at 0, because the weather and the number of clear days are different every year.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.2 From the curve to the year

    An embedding covers a whole year, from January to December. This matters for the question when something happened.
    """)
    return


@app.cell(hide_code=True)
def _(choice):
    # Question with fixed answers
    q_41 = choice("4.1", "In the north of the site, the clearing started in October 2022. Which is the first embedding that should look very different?", ["2021", "2022", "2023"])
    q_41
    return (q_41,)


@app.cell(hide_code=True)
def _(feedback, q_41):
    # Feedback
    feedback(q_41, "2023", "In 2022, the model saw forest for nine months and bare ground only at the end. In 2023, it saw no forest at all. So 2022 may change a little, and 2023 a lot. "
             "The factory was cleared in February 2020, so there the change is already strong in 2020.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    **Can we find the month, too?** Not with these embeddings, because there is only one per year. The embedding tells you where to look and in which year. For the month, you would then look at single satellite images.

    ✏️ Task 4.2 Choose a place. In which year does the forest disappear in the small images? Then look at figure B. Is the tallest orange bar in the same year?
    """)
    return


@app.cell(hide_code=True)
def _(mo, setting, store):
    # Menu for the place
    _names = ["the factory", "the north of the site", "a forest that was not cut", "my own place"]
    place = mo.ui.dropdown(_names, value=setting("place", _names[0], _names), label="place", on_change=store("place"))
    place
    return (place,)


@app.cell(hide_code=True)
def _(FACTORY, H, W, mo, place, setting, store):
    # Sliders for your own place
    row = mo.ui.slider(1, H - 2, value=setting("row", FACTORY[0]), label="row", show_value=True, full_width=True, on_change=store("row"))
    col = mo.ui.slider(1, W - 2, value=setting("col", FACTORY[1]), label="column", show_value=True, full_width=True, on_change=store("col"))
    mo.vstack([row, col]) if place.value == "my own place" else None
    return (col, row,)


@app.cell(hide_code=True)
def _(FACTORY, FOREST, IMG, NORTH, YEARS, col, mark, mo, photo, place, plt, row, show):
    # The place on the map, and a closer look at every year
    SPOT = {"the factory": FACTORY, "the north of the site": NORTH, "a forest that was not cut": FOREST}.get(place.value, (row.value, col.value))
    _years = [_y for _y in YEARS if _y >= 2019]
    _r, _c = SPOT
    _r0, _c0 = max(_r - 30, 0), max(_c - 30, 0)
    _fig, _ax = plt.subplots(1, len(_years) + 1, figsize=(15.5, 3), layout="constrained", gridspec_kw=dict(width_ratios=[1.5] + [1] * len(_years)))
    photo(_ax[0], YEARS[-1]); _ax[0].set_title("the place on the map", fontsize=11)
    mark(_ax[0], _r, _c)
    if place.value == "my own place":
        _ax[0].set_xlabel("column", fontsize=9); _ax[0].set_ylabel("row", fontsize=9); _ax[0].tick_params(labelsize=8)
    else:
        _ax[0].axis("off")
    for _a, _y in zip(_ax[1:], _years):
        if _y in IMG:
            _a.imshow(IMG[_y][_r0:_r + 31, _c0:_c + 31], interpolation="nearest")
            mark(_a, _r - _r0, _c - _c0)
        _a.set_title(_y); _a.axis("off")
    mo.vstack([show(_fig, photo=True), mo.md("Patch size 600 × 600 m.")])
    return (SPOT,)


@app.cell(hide_code=True)
def _(DIFF, ORANGE, SITE, SPOT, YEARS, mo, np, plt, show):
    # The two figures for this place
    _win = (slice(max(SPOT[0] - 1, 0), SPOT[0] + 2), slice(max(SPOT[1] - 1, 0), SPOT[1] + 2))      # mean of 3 x 3 pixels
    _years = [_y for _y in YEARS if _y >= 2019]
    _pairs = list(zip(_years, _years[1:]))
    _place = [0.0] + [float(np.nanmean(DIFF[(2019, _y)][_win])) for _y in _years[1:]]
    _step = [float(np.nanmean(DIFF[_p][_win])) for _p in _pairs]
    mo.stop(not np.isfinite(_place + _step).all(), mo.md("This place has no data (for example water). Choose another place."))
    _rest = [0.0] + [float(np.nanmedian(DIFF[(2019, _y)][~SITE])) for _y in _years[1:]]
    _rest_step = [float(np.nanmedian(DIFF[_p][~SITE])) for _p in _pairs]
    _fig, _ax = plt.subplots(1, 2, figsize=(14, 4.4))
    _ax[0].plot(_years, _place, "o-", color=ORANGE, lw=2.5, label="this place")
    _ax[0].plot(_years, _rest, "o-", color="0.6", lw=2, label="outside the site (median)")
    _ax[0].set_title("A  Compared with 2019"); _ax[0].set_ylabel("difference")
    _x = np.array(_years[1:])
    _ax[1].bar(_x - 0.2, _step, 0.4, color=ORANGE, label="this place")
    _ax[1].bar(_x + 0.2, _rest_step, 0.4, color="0.7", label="outside the site (median)")
    _ax[1].set_title("B  Compared with the year before"); _ax[1].set_xticks(_x)
    _ax[0].set_xticks(_years)
    for _a in _ax:
        _a.legend(frameon=False, fontsize=10); _a.set_ylim(0, max(0.5, 1.25 * max(_place + _step)))
    _fig.tight_layout()
    show(_fig)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    * **Figure A** always compares with 2019. It shows if the change stays.
    * **Figure B** compares each year with the year before. The tallest bar is the year of the change.
    * **Grey** shows how much a normal pixel outside the factory site changes. The factory is not included.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.3 A map of the clearing years

    Now we find the year for every pixel of the site, with a simple rule.

    > The clearing year of a pixel is the **first year in which its difference from 2019 is above your threshold**.
    """)
    return


@app.cell
def _(DIFF, H, SITE, W, np, threshold):
    # The clearing year of every pixel
    CLEARED = np.zeros((H, W), int)                                  # 0 = not cleared
    for clearing_year in [2025, 2024, 2023, 2022, 2021, 2020]:       # backwards, so that the first year is written last and stays
        above = DIFF[(2019, clearing_year)] > threshold
        CLEARED[above & SITE] = clearing_year
    return (CLEARED, above, clearing_year,)


@app.cell(hide_code=True)
def _(CLEARED, DIFF, NORTH, YEARS, mo, threshold):
    # The rule for one pixel in the north of the site
    _later = [_y for _y in YEARS if _y >= 2020]
    _values = [float(DIFF[(2019, _y)][NORTH]) for _y in _later]
    _bold = lambda _y, _s: f"**{_s}**" if _y == CLEARED[NORTH] else _s
    _text = f"The first value above your threshold of {threshold:.2f} is in **{CLEARED[NORTH]}**. So this is its clearing year." if CLEARED[NORTH] else "No value is above your threshold, so this pixel counts as not cleared."
    mo.md("Example for one pixel in the north of the site\n\n| | " + " | ".join(str(_y) for _y in _later) + " |\n|:---|" + ":---|" * len(_later)
          + "\n| difference from 2019 | " + " | ".join(_bold(_y, f"{_v:.2f}") for _y, _v in zip(_later, _values)) + " |\n\n" + _text)
    return


@app.cell(hide_code=True)
def _(CLEARED, H, IMG, OUTLINE_COL, OUTLINE_ROW, W, YEARS, np, plt, show):
    # Map of the clearing years
    from matplotlib.patches import Patch
    _later = [_y for _y in YEARS if _y >= 2020]
    YEAR_COLOUR = dict(zip(_later, ["#7B3294", "#D7301F", "#1B9E77", "#FDAE61", "#4393C3", "#FFFF99"]))
    _grey = IMG[YEARS[-1]].mean(-1) / 255 if YEARS[-1] in IMG else np.full((H, W), 0.5)
    _map = np.repeat((0.25 + 0.6 * _grey)[..., None], 3, -1)
    for _y, _colour in YEAR_COLOUR.items():
        _map[CLEARED == _y] = [int(_colour[_i:_i + 2], 16) / 255 for _i in (1, 3, 5)]
    _fig, _ax = plt.subplots(figsize=(9.5, 6), layout="constrained")
    _ax.imshow(_map, interpolation="nearest"); _ax.plot(OUTLINE_COL, OUTLINE_ROW, color="#00BFFF", lw=1.5); _ax.axis("off")
    _ax.legend(handles=[Patch(color=_colour, label=f"{_y}  ({(CLEARED == _y).sum() / 100:.0f} ha)") for _y, _colour in YEAR_COLOUR.items()],
               loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, title="clearing year")
    show(_fig, photo=True)
    return (Patch, YEAR_COLOUR,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Check your map with the satellite images. The coloured line in each image surrounds the pixels that your map marks as cleared in this year.
    """)
    return


@app.cell(hide_code=True)
def _(CLEARED, IMG, IMG_DAY, OUTLINE_COL, OUTLINE_ROW, YEAR_COLOUR, plt, show):
    # The satellite images as a reference
    _box = (slice(max(int(min(OUTLINE_ROW)) - 15, 0), int(max(OUTLINE_ROW)) + 15), slice(max(int(min(OUTLINE_COL)) - 15, 0), int(max(OUTLINE_COL)) + 15))
    _fig, _ax = plt.subplots(2, 3, figsize=(13, 9.2), layout="constrained")
    for _a, (_y, _colour) in zip(_ax.flat, YEAR_COLOUR.items()):
        if _y in IMG:
            _a.imshow(IMG[_y][_box], interpolation="nearest")
        _new = (CLEARED == _y)[_box]
        if _new.sum() >= 100:                                        # only areas of at least 1 hectare in total
            _a.contour(_new, levels=[0.5], colors=[_colour], linewidths=1.8)
        _a.set_title(f"{IMG_DAY.get(str(_y), _y)}, {_new.sum() / 100:.0f} ha new"); _a.axis("off")
    show(_fig, photo=True)
    return


@app.cell(hide_code=True)
def _(answers, mo):
    # Text box for your answer
    ans_4 = answers(("4.2", "In which order was the site cleared? The reported dates are February 2020, the end of 2020 and October 2022. Does your map fit?"))
    mo.vstack(list(ans_4.values()))
    return (ans_4,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.4 Time-lapse of forest clearing and construction, 2018 to 2025

    The bars show the cleared area with your threshold from 3.2.

    ✏️ Watch it twice, first the site and then only the area around it. Where do the colours change although nothing was built?

    There is one image and one embedding per year. In between, the two years are blended.
    """)
    return


@app.cell(hide_code=True)
def _(mo, setting, store):
    # Menus for the time-lapse
    film_right = mo.ui.dropdown(["embedding", "cleared area, by year"], value=setting("film_right", "embedding", ["embedding", "cleared area, by year"]), label="right side", on_change=store("film_right"))
    film_zoom = mo.ui.dropdown(["wide view", "close to the site"], value=setting("film_zoom", "wide view", ["wide view", "close to the site"]), label="view", on_change=store("film_zoom"))
    mo.hstack([film_right, film_zoom], justify="start", gap=2)
    return (film_right, film_zoom,)


@app.cell(hide_code=True)
def _(DIFF, EMB_RGB, H, IMG, IMG_DAY, OUTLINE_COL, OUTLINE_ROW, SITE, W, YEARS, YEAR_COLOUR, film_right, film_zoom, io, mo, np, plt, threshold):
    # Make the time-lapse
    import base64 as _b64
    import subprocess as _sp
    from shutil import which as _which
    from matplotlib import font_manager as _fm
    from PIL import Image as _Image, ImageDraw as _Draw, ImageFilter as _Filter, ImageFont as _Font

    _base = 2019                                       # the last year before the clearing
    _font = {_s: _Font.truetype(_fm.findfont(_fm.FontProperties(family="DejaVu Sans", weight="bold" if _s > 40 else "normal")), _s) for _s in (24, 28, 62)}
    _P, _PH, _G, _TOP, _LOW = 960, 720, 36, 130, 150                        # size of one picture, gap, space above and below
    _WIDE, _HIGH = 2 * _P + 3 * _G, _TOP + _PH + _LOW
    _INK, _DIM, _BACK, _HOT = (240, 240, 240), (150, 158, 168), (16, 20, 26), (255, 140, 40)

    # the part of the map that is shown, always 4 : 3 with the site in the middle
    _nc = W if film_zoom.value == "wide view" else int(0.7 * W)
    _nr = min(H, _nc * 3 // 4)
    _r0 = int(np.clip(np.mean([min(OUTLINE_ROW), max(OUTLINE_ROW)]) - _nr / 2, 0, H - _nr))
    _c0 = int(np.clip(np.mean([min(OUTLINE_COL), max(OUTLINE_COL)]) - _nc / 2, 0, W - _nc))
    _cut = lambda _x: _x[_r0:_r0 + _nr, _c0:_c0 + _nc]

    # changed area inside the site, and the first year in which every pixel is marked
    _mark = {_y: (DIFF[(_base, _y)] > threshold) & SITE if _y > _base else np.zeros((H, W), bool) for _y in YEARS}
    _ha = {_y: float(_m.sum() / 100) for _y, _m in _mark.items()}
    _first = np.zeros((H, W), int)
    for _y in YEARS[::-1]:
        _first[_mark[_y]] = _y
    _later = [_y for _y in YEARS if _y > _base]
    _tone = {_y: (np.array(plt.get_cmap("plasma")(0.5)[:3]) * 0 + [int(YEAR_COLOUR[_y][_k:_k + 2], 16) for _k in (1, 3, 5)]) for _i, _y in enumerate(_later)}


    def _sides(year):
        """Left and right picture of one year."""
        _sat = IMG.get(year, np.full((H, W, 3), 70, np.uint8))
        if film_right.value == "embedding":
            _right = (EMB_RGB[year] * 255).astype(np.uint8)
        else:
            _grey = IMG[_base] if _base in IMG else np.full((H, W, 3), 90, np.uint8)
            _right = np.repeat((20 + 0.45 * _grey.mean(-1))[..., None], 3, -1)
            for _y in _later:
                if _y <= year:
                    _right[(_first == _y) & _mark[year]] = _tone[_y]
            _right = _right.astype(np.uint8)
        return [_Image.fromarray(_cut(_x)).resize((_P, _PH), _Image.LANCZOS).filter(_Filter.UnsharpMask(2, 50, 0)) for _x in (_sat, _right)]


    _PIC = {_y: _sides(_y) for _y in YEARS}
    _top_ha = max(max(_ha.values()), 1)


    def _frame(year, after, t):
        """One picture of the film. t goes from 0 (year) to 1 (the year after it)."""
        _f = _Image.new("RGB", (_WIDE, _HIGH), _BACK); _d = _Draw.Draw(_f)
        for _i, _x in enumerate((_G, 2 * _G + _P)):
            _f.paste(_Image.blend(_PIC[year][_i], _PIC[after][_i], t) if t else _PIC[year][_i], (_x, _TOP))
        _now = after if t > 0.5 else year
        _d.text((_G, 12), str(_now), font=_font[62], fill=_INK)
        _d.text((_G, 88), f"Sentinel-2, {IMG_DAY.get(str(_now), 'no image')}", font=_font[28], fill=_DIM)
        _d.text((2 * _G + _P, 88), "TESSERA embedding" if film_right.value == "embedding" else "cleared area, colour = first year", font=_font[28], fill=_DIM)
        _d.text((_WIDE - _G, 32), f"{(1 - t) * _ha[year] + t * _ha[after]:.0f} ha cleared since {_base}", font=_font[28], fill=_HOT, anchor="ra")
        _step, _y0 = (_WIDE - 2 * _G) / len(YEARS), _HIGH - 46      # the bars
        for _i, _y in enumerate(YEARS):
            _x = _G + _i * _step
            _grow = 1 if _y <= year else t if _y == after else 0
            _h = 82 * _ha[_y] / _top_ha * _grow
            _colour = (50, 56, 64) if not _grow else _HOT if _y == _now else (120, 78, 40)
            if film_right.value != "embedding" and _grow and _y in _tone:
                _colour = tuple(int(_v) for _v in _tone[_y])     # the bars are the legend of the map
            _d.rectangle((_x + 6, _y0 - _h - 3, _x + _step - 6, _y0), fill=_colour)
            _d.text((_x + _step / 2, _y0 + 8), str(_y), font=_font[24], fill=_INK if _y == _now else _DIM, anchor="ma")
        return _f


    _film, _time = [], []
    for _i, _y in enumerate(YEARS):
        _film.append(_frame(_y, _y, 0)); _time.append(2600 if _i == len(YEARS) - 1 else 1200)
        if _i < len(YEARS) - 1:
            for _t in (0.2, 0.4, 0.6, 0.8):
                _film.append(_frame(_y, YEARS[_i + 1], _t)); _time.append(80)


    def _small(width):
        """The pictures of the time-lapse in a smaller size."""
        return [_x.resize((width, round(width * _HIGH / _WIDE)), _Image.LANCZOS) for _x in _film]


    def _gif():
        """The time-lapse as GIF, made when you click the button."""
        _s = [_x.quantize(256, method=_Image.Quantize.MEDIANCUT, dither=_Image.Dither.NONE) for _x in _small(1440)]
        _out = io.BytesIO()
        _s[0].save(_out, "GIF", save_all=True, append_images=_s[1:], duration=_time, loop=0, disposal=1)
        return _out.getvalue()


    def _mp4():
        """The time-lapse as video in full size, made when you click the button."""
        _run = _sp.Popen([_ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{_WIDE}x{_HIGH}", "-r", "25", "-i", "-",
                          "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "time_lapse.mp4"], stdin=_sp.PIPE)
        for _x, _ms in zip(_film, _time):
            _run.stdin.write(_x.tobytes() * round(_ms / 40))         # 25 pictures per second
        _run.stdin.close(); _run.wait()
        with open("time_lapse.mp4", "rb") as _f:
            return _f.read()


    _buf, _show = io.BytesIO(), _small(1600)
    _show[0].save(_buf, "WEBP", save_all=True, append_images=_show[1:], duration=_time, loop=0, quality=76, method=3)   # version for the notebook
    _ffmpeg = _which("ffmpeg")
    _buttons = [mo.download(data=_gif, filename="gruenheide_2018_2025.gif", mimetype="image/gif", label="Download as GIF")]
    if _ffmpeg:
        _buttons.insert(0, mo.download(data=_mp4, filename="gruenheide_2018_2025.mp4", mimetype="video/mp4", label="Download as video (MP4, best quality)"))
    mo.vstack([mo.Html(f'<img alt="Time-lapse of the factory site from {YEARS[0]} to {YEARS[-1]}" style="display:block;margin:auto;max-width:100%;max-height:80vh" src="data:image/webp;base64,{_b64.b64encode(_buf.getvalue()).decode()}">'),
               mo.hstack(_buttons, justify="start", gap=1)])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    If the colours of the whole map shift a little in one year, this is probably not a change on the ground. It can come from the weather or from the satellites. For example, the radar satellite Sentinel-1B failed in December 2021, so TESSERA had fewer radar images for the following years.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What to remember

    * The difference between two embeddings shows **that** a place changed, not **what** happened. That it was forest, you know from the images.
    * Every map in hectares depends on a threshold. Test it with a clearing you did not use, and with years without change.
    * A clearing is a step in the curve. The first year above your threshold is the clearing year. For the month, you need single images.

    In the assignment, you do the same for a change of your choice.

    ## Export your notebook

    Click the button to save everything as one HTML file, with your figures and answers. This takes about a minute. Do it before you close Colab, because everything is deleted when the session ends.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    # Button for the export
    export_all = mo.ui.run_button(label="Export my notebook")
    export_all
    return (export_all,)


@app.cell(hide_code=True)
def _(export_all, mo, os, workbook_html):
    # Run the notebook once more with your settings and answers, and offer it for download
    import subprocess as _sp
    import sys as _sys
    mo.stop(not export_all.value, mo.md("If you change something afterwards, click the button again."))
    try:
        _nb = __file__
    except NameError:
        _nb = "TESSERA_change_marimo.py"
    if os.path.exists("my_notebook.html"):
        os.remove("my_notebook.html")
    with mo.status.spinner(title="Exporting the notebook, this takes about a minute ..."):
        _res = _sp.run([_sys.executable, "-m", "marimo", "export", "html", _nb, "-o", "my_notebook.html", "-f"], capture_output=True, text=True)
    if os.path.exists("my_notebook.html"):
        with open("my_notebook.html", "rb") as _f:
            _out = mo.download(data=_f.read(), filename="my_notebook.html", mimetype="text/html", label="Download my notebook (HTML)")
    else:
        _out = mo.vstack([mo.md("The export did not work. You can still download your answers without figures, or run cell 3 in the Colab launcher tab."),
                          mo.download(data=workbook_html().encode("utf8"), filename="my_answers.html", mimetype="text/html", label="Download my answers (HTML)")])
    _out
    return


if __name__ == "__main__":
    app.run()
