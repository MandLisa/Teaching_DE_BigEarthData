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

    In Grünheide, east of Berlin, about 300 ha of pine forest were set aside for a car factory. The first trees were felled in February 2020, more followed at the end of 2020 and in autumn 2022.
    Because the dates and areas were reported, this is a good place to test how much of the story we can read from embeddings, and where they mislead us.

    | Part | Content | Time |
    |:---|:---|:---|
    | 1 | Grünheide from 2018 to 2025 in images and embeddings | 5 min |
    | 2 | Measuring change with the cosine similarity | 10 min |
    | 3 | Mapping the cleared area and checking it against reported numbers | 20 min |
    | 4 | Dating the clearing with a time series | 15 min |
    | 5 | Changes caused by the satellites, not by the ground | 5 min |

    Run the cells from top to bottom with ▶ or Shift + Enter. Most code is folded, and the first line tells you what a cell does. Click the eye symbol if you want to see the rest.
    ✏️ marks a task and 💬 a question. In pairs, you have about 55 minutes. Tasks marked with ⏱️ are extra, do them if you have time. At the end you can export the whole notebook with your figures and answers.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Setup

    Run the next three cells. Loading the data takes two to four minutes, and you can go on when you see "Data loaded".
    """)
    return


@app.cell(hide_code=True)
def _():
    # Load the Python packages and our helper functions
    import datetime
    import html
    import io
    import json
    import logging
    import os
    import warnings

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from sklearn.decomposition import PCA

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


    def difference(a, b):
        """How different are two embeddings? 0 = the same, larger = more different (1 - cosine similarity)."""
        a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
        return 1 - (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1))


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
    return (ANSWERS_FILE, BLUE, ORANGE, PCA, SAVED_ANSWERS, SETTINGS, SETTINGS_FILE, WORKBOOK, answer_grid, answers, answers_text, choice, datetime, difference, feedback, grid_layout, html, io, json, logging, mark, mo, np, os, plt, save_answer, setting, show, store, warnings, workbook_html, year_menu,)


@app.cell
def _():
    # The place and the years
    CENTRE = (13.7909, 52.3956)      # longitude, latitude
    SIZE_KM = 4                      # the area is 4 km x 4 km
    YEARS = list(range(2018, 2026))  # 2018 to 2025
    EVENT_YEAR = 2020                # year of the event, from the news
    return (CENTRE, EVENT_YEAR, SIZE_KM, YEARS,)


@app.cell(hide_code=True)
def _(CENTRE, SIZE_KM, YEARS, difference, json, mo, np, os):
    # Load the TESSERA embeddings and one clear Sentinel-2 image per year
    def _load_embeddings(bbox, name):
        """Ready-made embeddings from the public TESSERA archive, stored on disk after the first download."""
        if os.path.exists(name):
            _f = np.load(name)
            return {int(k[1:]): _f[k] for k in _f.files if k.startswith("e")}, _f["transform"], str(_f["crs"])
        from geotessera import GeoTesseraZarr
        _gt, _emb = GeoTesseraZarr(), {}
        for _y in mo.status.progress_bar(YEARS, title="Loading the embeddings", remove_on_exit=True):
            _e, _t, _crs = _gt.read_region(bbox, year=_y)
            _emb[_y] = _e.astype(np.float16)
        _t = np.array(list(_t)[:6], float)
        np.savez(name, transform=_t, crs=str(_crs), **{f"e{_y}": _e for _y, _e in _emb.items()})
        return _emb, _t, str(_crs)


    def _load_images(bbox, shape, transform, crs, name):
        """The clearest Sentinel-2 image of each summer, from the Microsoft Planetary Computer."""
        if os.path.exists(name):
            _f = np.load(name)
            return {int(k[1:]): _f[k] for k in _f.files if k.startswith("i")}, json.loads(str(_f["days"]))
        import planetary_computer
        from affine import Affine
        from odc.geo.geobox import GeoBox
        from odc.stac import load
        from pystac_client import Client
        _cat = Client.open("https://planetarycomputer.microsoft.com/api/stac/v1", modifier=planetary_computer.sign_inplace)
        _box = GeoBox(shape, Affine(*transform), crs)       # the same 10 m grid as the embeddings
        _img, _days = {}, {}
        for _y in mo.status.progress_bar(YEARS, title="Loading the satellite images", remove_on_exit=True):
            try:
                _items = list(_cat.search(collections=["sentinel-2-l2a"], bbox=bbox, datetime=f"{_y}-06-01/{_y}-09-30",
                                          query={"eo:cloud_cover": {"lt": 60}}).items())
                _best = None
                for _it in sorted(_items, key=lambda i: i.properties["eo:cloud_cover"])[:6]:
                    _scl = load([_it], bands=["SCL"], geobox=_box, resampling="nearest")["SCL"].values[0]
                    _clear = np.isin(_scl, [4, 5, 6, 7]).mean()
                    if _best is None or _clear > _best[0]:
                        _best = (_clear, _it)
                    if _clear > 0.97:
                        break
                _ds = load([_best[1]], bands=["B04", "B03", "B02"], geobox=_box, resampling="nearest")
                _rgb = np.stack([_ds[_b].values[0] for _b in ("B04", "B03", "B02")], -1).astype(np.float32)
                _lo, _hi = np.percentile(_rgb[_rgb > 0], [1, 98])
                _img[_y] = (255 * np.clip((_rgb - _lo) / max(_hi - _lo, 1), 0, 1) ** 0.8).astype(np.uint8)
                _days[str(_y)] = f"{_best[1].datetime:%d %B %Y}"
            except Exception as _err:
                print(f"No satellite image for {_y} ({type(_err).__name__}). The embeddings still work.")
        if len(_img) == len(YEARS):                         # keep only a complete set
            np.savez(name, days=json.dumps(_days), **{f"i{_y}": _i for _y, _i in _img.items()})
        return _img, _days


    _dy = SIZE_KM / 2 / 111.2
    _dx = _dy / np.cos(np.radians(CENTRE[1]))
    _bbox = (CENTRE[0] - _dx, CENTRE[1] - _dy, CENTRE[0] + _dx, CENTRE[1] + _dy)
    _tag = f"{CENTRE[0]}_{CENTRE[1]}_{SIZE_KM}_{YEARS[0]}_{YEARS[-1]}"
    EMB, _transform, _crs = _load_embeddings(_bbox, f"embeddings_{_tag}.npz")
    _empty = [_y for _y in YEARS if np.isfinite(EMB[_y]).all(-1).mean() < 0.5]
    mo.stop(bool(_empty), mo.md(f"There are no embeddings here for {_empty}. Choose other years or another place in the cell above."))
    H, W = EMB[YEARS[0]].shape[:2]
    IMG, IMG_DAY = _load_images(_bbox, (H, W), _transform, _crs, f"images_{_tag}.npz")

    # the centre of the area as row and column
    from rasterio.warp import transform as _warp
    _x, _y0 = _warp("EPSG:4326", _crs, [CENTRE[0]], [CENTRE[1]])
    CENTRE_COL = int((_x[0] - _transform[2]) / _transform[0])
    CENTRE_ROW = int((_y0[0] - _transform[5]) / _transform[4])

    DIFF = {(_a, _b): difference(EMB[_a], EMB[_b]) for _i, _a in enumerate(YEARS) for _b in YEARS[_i + 1:]}   # every pair of years


    def photo(ax, year):
        """Draw the satellite image of one year."""
        if year in IMG:
            ax.imshow(IMG[year], interpolation="nearest")
        else:
            ax.set_facecolor("#EEEEEE")
            ax.set_xlim(0, W); ax.set_ylim(H, 0)
        ax.set_title(f"Sentinel-2, {IMG_DAY.get(str(year), str(year) + ' (no image)')}")


    mo.md(f"Data loaded: {len(YEARS)} years, {H} × {W} pixels of 10 m, 128 numbers per pixel and year.")
    return (CENTRE_COL, CENTRE_ROW, DIFF, EMB, H, IMG, IMG_DAY, W, photo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## The data

    | Dataset | Content | Purpose |
    |:---|:---|:---|
    | TESSERA embeddings, 2018 to 2025 | 128 values per 10 m pixel and year, computed by the foundation model TESSERA from the cloud-free Sentinel-2 observations and the Sentinel-1 radar observations of that year | finding change |
    | Sentinel-2, one clear summer day per year | true colour image | checking what is really there |

    An embedding is the representation that the model has learned for a pixel. Others have already run TESSERA for the whole world (this was step 2, inference, in the lecture), so we only download our area and do not run the model ourselves.
    Each embedding covers one calendar year, from January to December. This will matter in Part 4, when we try to date the clearing.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 1 Grünheide from 2018 to 2025 in images and embeddings

    ✏️ Move the slider through the years and compare the satellite image with the embedding.

    To display an embedding as an image, the 128 dimensions are reduced to three with a PCA and shown as red, green and blue. The PCA is the same for all years, so a pixel that keeps its colour also kept a similar embedding.
    The colours have no meaning of their own. Green does not stand for vegetation here.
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
    _ax[1].set_title(f"TESSERA embedding {look_year.value}, 128 numbers shown as 3 colours")
    for _a in _ax:
        _a.axis("off")
    _fig.tight_layout()
    show(_fig, photo=True)
    return


@app.cell(hide_code=True)
def _(answers, mo):
    # Text boxes for your answers
    ans_1 = answers(("1.1", "In which years does the site change in the satellite image, and in which years in the embedding?"),
                    ("1.2", "Find a place whose colour changes in the embedding although the satellite image looks the same. What could be the reason?"))
    mo.vstack(list(ans_1.values()))
    return (ans_1,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 2 Measuring change with the cosine similarity

    Before we map change for the whole area, we look at a single pixel and compare its embeddings of two years.

    ✏️ Compare the pixel at the factory with a pixel that stayed almost the same. For the second one, the notebook picked the pixel whose embedding changed least over all years.
    """)
    return


@app.cell(hide_code=True)
def _(CENTRE_COL, CENTRE_ROW, DIFF, YEARS, mo, np, setting, store, year_menu):
    # Menus for the pixel and the two years
    _worst = np.max([np.nan_to_num(DIFF[(YEARS[0], _y)], nan=9) for _y in YEARS[1:]], axis=0)
    _worst[:30], _worst[-30:], _worst[:, :30], _worst[:, -30:] = 9, 9, 9, 9
    PIXELS = {"the factory (middle of the map)": (CENTRE_ROW, CENTRE_COL),
              "a place that stayed similar": tuple(int(_v) for _v in np.unravel_index(_worst.argmin(), _worst.shape))}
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
    Each row shows the 128 values of this pixel for one year. For a pixel that did not change, the two rows have nearly the same pattern of red and blue.

    ### From two rows of 128 values to one number

    An embedding can be read as a vector, which is an arrow from the origin to a point. With two dimensions, you could draw this arrow in an x-y plot. Ours has 128 dimensions, but the idea is the same.
    One arrow is the complete embedding of the pixel in one year, and the angle between two arrows tells us how much their patterns differ.

    The cosine of this angle is called cosine similarity. It is calculated from the dot product of the two embeddings (multiply the values dimension by dimension and add them up), divided by the lengths of the two vectors.
    Dividing by the length means that only the pattern counts. An embedding with the same pattern but stronger values gets the same result.

    Cosine similarity is high when little has changed. For a change map it is more practical to have high values where a lot has changed, so we use

    difference = 1 - cosine similarity
    """)
    return


@app.cell
def _(EMB, PIXELS, np, pixel, year_1, year_2):
    # Cosine similarity and difference for the pixel and the years you chose
    a = EMB[year_1.value][PIXELS[pixel.value]].astype(float)          # the 128 values of year 1
    b = EMB[year_2.value][PIXELS[pixel.value]].astype(float)          # the 128 values of year 2

    dot_product = (a * b).sum()
    similarity = dot_product / (np.linalg.norm(a) * np.linalg.norm(b))
    change = 1 - similarity

    print("cosine similarity:", round(similarity, 2))
    print("difference:       ", round(change, 2))
    return (a, b, change, dot_product, similarity,)


@app.cell(hide_code=True)
def _(BLUE, EMB, ORANGE, change, difference, mo, np, plt, show, similarity, year_1, year_2):
    # The angle between your two embeddings, and what it means for similarity and difference
    _deg = np.degrees(np.arccos(np.clip(similarity, -1, 1)))
    _t = np.radians(_deg)
    _fig, _ax = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw=dict(width_ratios=[1, 1.35]), layout="constrained")
    _arc = np.linspace(0, _t, 60)
    _ax[0].plot(0.35 * np.cos(_arc), 0.35 * np.sin(_arc), color="0.5", lw=1.5)
    for _v, _colour in (((1, 0), BLUE), ((np.cos(_t), np.sin(_t)), ORANGE)):
        _ax[0].annotate("", xy=_v, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", lw=3, color=_colour, shrinkA=0, shrinkB=0, mutation_scale=18))
    _ax[0].text(1, -0.09, f"embedding {year_1.value}", color=BLUE, ha="center", va="top")
    _ax[0].text(np.cos(_t), np.sin(_t) + 0.09, f"embedding {year_2.value}", color=ORANGE, ha="center", va="bottom")
    _ax[0].set_title(f"Angle between the two embeddings: {_deg:.0f}°")
    _ax[0].set_xlim(-1.5, 1.5); _ax[0].set_ylim(-0.35, 1.35); _ax[0].set_aspect("equal"); _ax[0].axis("off")
    # for comparison, the angles between 5,000 random pairs of different pixels in the same year
    _rng = np.random.default_rng(1)
    _flat = EMB[year_1.value].reshape(-1, 128)
    _flat = _flat[np.isfinite(_flat).all(-1)]
    _pairs = _flat[_rng.integers(0, len(_flat), (2, 5000))].astype(np.float32)
    _angles = np.degrees(np.arccos(np.clip(1 - difference(_pairs[0], _pairs[1]), -1, 1)))
    _low, _mid, _high = np.percentile(_angles, [5, 50, 95])
    _ax[1].axvspan(_low, _high, color="#E9C46A", alpha=0.25, lw=0, zorder=0)
    _ax[1].text((_low + _high) / 2, 2.27, "two random places", color="#8A6D1D", ha="center", va="top", fontsize=9.5)
    _w = np.arange(0, 181)
    _ax[1].plot(_w, np.cos(np.radians(_w)), color="#5B8E7D", lw=2.5)
    _ax[1].plot(_w, 1 - np.cos(np.radians(_w)), color="0.25", lw=2.5)
    _ax[1].text(182, -1, "cosine similarity", color="#5B8E7D", va="center")
    _ax[1].text(182, 2, "difference\n= 1 - similarity", color="0.25", va="center")
    _ax[1].axhline(0, color="0.85", lw=1, zorder=0)
    _ax[1].axvline(_deg, color="0.6", lw=1, ls=":")
    for _v, _colour, _off, _ha in ((similarity, "#5B8E7D", 9, "left"), (change, "0.25", -9, "right")):
        _ax[1].plot(_deg, _v, "o", ms=9, color=_colour)
        _ax[1].annotate(f"{_v:.2f}", (_deg, _v), xytext=(_off, 7), textcoords="offset points", ha=_ha, color=_colour, fontweight="bold")
    _ax[1].set_xticks([0, 45, 90, 135, 180]); _ax[1].set_xlim(-22, 235); _ax[1].set_ylim(-1.15, 2.3)
    _ax[1].set_xlabel("angle in degrees"); _ax[1].set_title("Angle, cosine similarity and difference")
    mo.vstack([show(_fig), mo.md(f"The angle for your pixel is {_deg:.0f}°. For comparison, two random places in this map have a typical angle of {_mid:.0f}° in {year_1.value}, "
                                 f"and 9 out of 10 pairs lie between {_low:.0f}° and {_high:.0f}° (yellow area). The largest angle among 5,000 pairs is {_angles.max():.0f}°.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The left figure shows the true angle between the two embeddings, calculated in all 128 dimensions. The right figure translates this angle into cosine similarity and difference. The two curves mirror each other because the difference is 1 minus the similarity.

    | Angle | Cosine similarity | Difference | Meaning |
    |:---|:---|:---|:---|
    | 0° | 1 | 0 | same pattern |
    | 90° | 0 | 1 | the two patterns are unrelated |
    | 180° | -1 | 2 | every value has the opposite sign |

    #### Why is the angle not close to 180° when a forest becomes a building site?

    For us, forest and building site are opposites. For an embedding, 180° would mean something much more specific, namely that every one of the 128 values changes its sign.
    Look at the two rows again. Some dimensions switch from red to blue, others keep their colour, and many change only a little. Agreement and disagreement partly cancel each other out, which leads to angles below or around 90°.

    So 180° is not a useful reference for "completely changed". It makes more sense to compare the angle with that of two random places in the map, which is the yellow area in the figure.
    """)
    return


@app.cell(hide_code=True)
def _(choice):
    # Question with fixed answers
    q_21 = choice("2.1", "The embedding of a pixel is exactly the same in 2019 and 2020. What is the difference?", ["0", "1", "128"])
    q_21
    return (q_21,)


@app.cell(hide_code=True)
def _(feedback, q_21):
    # Feedback
    feedback(q_21, "0", "The angle is 0, the cosine similarity is 1, and 1 - 1 = 0. With real data this practically never happens, because weather and cloud-free days differ from year to year.")
    return


@app.cell(hide_code=True)
def _(choice):
    # Question with fixed answers
    q_22 = choice("2.2", "The difference of a pixel between two years is 0.8. What can we conclude?",
                  ["The forest was cut", "The two years look different to the model, but the cause is open", "80 % of the pixel changed"])
    q_22
    return (q_22,)


@app.cell(hide_code=True)
def _(feedback, q_22):
    # Feedback
    feedback(q_22, "The two years look different to the model, but the cause is open",
             "The value is not a percentage, and it does not name a cause. To find out what happened, we need a second, independent source of evidence, for example a satellite image, a map or a news report.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 3 Mapping the cleared area and checking it against reported numbers

    ### 3.1 Change map for two years

    The figure below repeats the calculation from Part 2 for every pixel. The upper row shows the two satellite images and the difference of the embeddings, the lower row the two embeddings and all pixels above your threshold.

    ✏️ Task 3.1 Start with 2018 and 2019, when no trees had been felled for the factory yet. Where is the difference high anyway?

    ✏️ Task 3.2 Change to 2019 and 2020. Raise the threshold until the building site stands out and most of the pixels from Task 3.1 disappear.
    """)
    return


@app.cell(hide_code=True)
def _(YEARS, mo, setting, store, year_menu):
    # Menus for the two years and the threshold
    year_a = year_menu("year_a", YEARS[:-1], YEARS[0], "from")
    year_b = year_menu("year_b", YEARS[1:], YEARS[1], "to")
    threshold = mo.ui.slider(0.05, 1.0, step=0.05, value=setting("threshold", 0.2), label="threshold", show_value=True, on_change=store("threshold"))
    mo.hstack([year_a, year_b, threshold], justify="start", gap=2)
    return (threshold, year_a, year_b,)


@app.cell(hide_code=True)
def _(DIFF, EMB_RGB, H, IMG, W, mo, np, photo, plt, show, threshold, year_a, year_b):
    # Satellite images, embeddings and change map for the two years
    mo.stop(year_a.value >= year_b.value, mo.md("The second year must be later than the first year."))
    _d = DIFF[(year_a.value, year_b.value)]
    _changed = np.nan_to_num(_d) > threshold.value
    _fig, _ax = plt.subplots(2, 3, figsize=(14, 8.9), layout="constrained")
    for _k, _y in enumerate((year_a.value, year_b.value)):
        photo(_ax[0, _k], _y)
        _ax[1, _k].imshow(EMB_RGB[_y], interpolation="nearest")
        _ax[1, _k].set_title(f"Embedding {_y}")
    _im = _ax[0, 2].imshow(_d, cmap="magma", vmin=0, vmax=0.8, interpolation="nearest")
    _ax[0, 2].set_title("Difference of the embeddings")
    _fig.colorbar(_im, ax=_ax[0, 2], shrink=0.85, extend="max").set_label("low = similar, high = different")
    _back = IMG[year_b.value].mean(-1) / 255 if year_b.value in IMG else np.full((H, W), 0.5)
    _over = np.repeat((0.25 + 0.6 * _back)[..., None], 3, -1)
    _over[_changed] = [1.0, 0.85, 0.1]
    _ax[1, 2].imshow(_over, interpolation="nearest")
    _ax[1, 2].set_title(f"Yellow: difference above {threshold.value:.2f}")
    for _a in _ax.ravel():
        _a.tick_params(labelsize=8)
    for _a in _ax[1]:
        _a.set_xlabel("column", fontsize=9)
    for _a in _ax[:, 0]:
        _a.set_ylabel("row", fontsize=9)
    mo.vstack([show(_fig, photo=True), mo.md(f"Above the threshold are {_changed.sum() / 100:.0f} ha of {H * W / 100:.0f} ha (one pixel is 0.01 ha).")])
    return


@app.cell(hide_code=True)
def _(answers, mo):
    # Text boxes for your answers
    ans_31 = answers(("3.1", "Where is the difference high between 2018 and 2019, and what could be the reason?"),
                     ("3.2", "Which threshold did you choose for 2019 to 2020, and what did you base your choice on?"))
    mo.vstack(list(ans_31.values()))
    return (ans_31,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.2 How many hectares were cleared?

    A map can look convincing and still be wrong, so we compare it with numbers that were reported by others.

    | Reported area | Source | First embedding that covers it |
    |:---|:---|:---|
    | 92 ha released for clearing in February 2020 | Tagesspiegel | 2020 |
    | 164 ha cleared in total by March 2022, including a second phase at the end of 2020 | Ministry of the Environment of Brandenburg | 2021 |
    | 70 ha more from the end of October 2022, about 234 ha in total | dpa, own sum | 2023 |
    | 329 ha cleared between March 2020 and May 2023 | Kayrros, a company that analysed satellite images, in The Guardian | 2023 |

    The last two rows cover almost the same period and still differ by nearly 100 ha. You can use your own map to form an opinion about this.

    ✏️ Task 3.3 Work in three steps.

    1. Delineate. Use the row and column sliders to draw a box around the site. Use the images from 3.1 to find its borders. Fields and villages outside the box no longer count.
    2. Calibrate. Choose the threshold so that the area in 2021 comes as close as possible to 164 ha.
    3. Test. Keep the box and the threshold, and write down what you expect for 2023. Then switch on the other reported numbers and compare. This is the real test, because these numbers were not used to choose the threshold.
    """)
    return


@app.cell(hide_code=True)
def _(H, W, mo, setting, store):
    # Sliders for the box around the site and the threshold
    box_rows = mo.ui.range_slider(0, H, step=5, value=[max(0, min(_v, H // 5 * 5)) for _v in setting("box_rows", [0, H // 5 * 5])], label="rows", show_value=True, full_width=True, on_change=store("box_rows"))
    box_cols = mo.ui.range_slider(0, W, step=5, value=[max(0, min(_v, W // 5 * 5)) for _v in setting("box_cols", [0, W // 5 * 5])], label="columns", show_value=True, full_width=True, on_change=store("box_cols"))
    site_threshold = mo.ui.slider(0.04, 1.0, step=0.02, value=setting("site_threshold", 0.2), label="threshold", show_value=True, full_width=True, on_change=store("site_threshold"))
    show_reported = mo.ui.switch(value=setting("show_reported", False), label="Show the other reported numbers", on_change=store("show_reported"))
    mo.vstack([box_rows, box_cols, site_threshold, show_reported])
    return (box_cols, box_rows, show_reported, site_threshold,)


@app.cell(hide_code=True)
def _(BLUE, DIFF, EVENT_YEAR, H, IMG, ORANGE, W, YEARS, box_cols, box_rows, mo, np, plt, show, show_reported, site_threshold):
    # Cleared area inside the box, compared with the reported numbers
    _base = EVENT_YEAR - 1                                   # the last year before the clearing
    _later = [_y for _y in YEARS if _y > _base]
    _cal = _base + 2                                         # 2021, the year used for the calibration
    _box = np.zeros((H, W), bool)
    _box[box_rows.value[0]:box_rows.value[1], box_cols.value[0]:box_cols.value[1]] = True
    _area = {_y: float(((np.nan_to_num(DIFF[(_base, _y)]) > site_threshold.value) & _box).sum() / 100) for _y in _later}

    _fig, _ax = plt.subplots(1, 3, figsize=(15, 4.9), layout="constrained", gridspec_kw=dict(width_ratios=[1.05, 1, 1.15]))
    _back = IMG[_cal].mean(-1) / 255 if _cal in IMG else np.full((H, W), 0.5)
    _over = np.repeat((0.25 + 0.6 * _back)[..., None], 3, -1)
    _over[(np.nan_to_num(DIFF[(_base, _cal)]) > site_threshold.value) & _box] = [1.0, 0.85, 0.1]
    _ax[0].imshow(_over, interpolation="nearest")
    _ax[0].add_patch(plt.Rectangle((box_cols.value[0] - 0.5, box_rows.value[0] - 0.5), box_cols.value[1] - box_cols.value[0], box_rows.value[1] - box_rows.value[0], fill=False, ec="#00BFFF", lw=2.5))
    _ax[0].set_title(f"Marked as changed, {_base} to {_cal}"); _ax[0].set_xlabel("column"); _ax[0].set_ylabel("row")

    _t = np.arange(0.04, 1.01, 0.02)
    _in_box = np.nan_to_num(DIFF[(_base, _cal)])[_box]
    _ax[1].plot(_t, [(_in_box > _x).sum() / 100 for _x in _t], color=ORANGE, lw=2.5)
    _ax[1].axhline(164, color="k", ls="--", lw=1.2)
    _ax[1].text(1.0, 164, "reported, 164 ha", ha="right", va="bottom", fontsize=10)
    _ax[1].plot(site_threshold.value, _area[_cal], "o", ms=10, color=ORANGE)
    _ax[1].set_xlabel("threshold"); _ax[1].set_ylabel("marked area in ha"); _ax[1].set_title(f"How much the threshold matters ({_cal})")
    _ax[1].set_ylim(0, max(400, 1.3 * _area[_cal]))

    _ax[2].plot(_later, list(_area.values()), "o-", color=ORANGE, lw=2.5, label="your map")
    _ax[2].plot(_cal, 164, "s", ms=9, color="k", label="reported, used for calibration")
    if show_reported.value:
        _ax[2].plot([_base + 1, _base + 4], [92, 234], "s", ms=9, mfc="white", mec="k", mew=2, label="reported, authorities and press")
        _ax[2].plot(_base + 4, 329, "^", ms=10, mfc="white", mec=BLUE, mew=2, label="reported, Kayrros")
    _ax[2].set_ylim(0, max(400, 1.35 * max(_area.values()))); _ax[2].set_xticks(_later)
    _ax[2].set_ylabel("area in ha"); _ax[2].set_title(f"Area that differs from {_base}"); _ax[2].legend(frameon=False, fontsize=9, loc="lower right")
    mo.vstack([show(_fig, photo=True),
               mo.md(f"With a threshold of {site_threshold.value:.2f}, your map shows {_area[_cal]:.0f} ha in {_cal}. This is {_area[_cal] - 164:+.0f} ha compared with the reported 164 ha.")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ⏱️ Task 3.4 Set the box back to the whole map without changing the threshold. How many hectares are added, and what are they?
    """)
    return


@app.cell(hide_code=True)
def _(answer_grid, grid_layout, mo):
    # Table for your results
    _rows = ["2020", "2021", "2023"]
    _cols = ["your area in ha", "reported area in ha", "possible reason for the gap"]
    grid_area = answer_grid("Table 3.2", _rows, _cols, label="Your area and the reported area", corner="")
    mo.vstack([mo.md("✏️ Your results"), grid_layout(grid_area, "Table 3.2", _rows, _cols)])
    return (grid_area,)


@app.cell(hide_code=True)
def _(answers, mo):
    # Text boxes for your answers
    ans_32 = answers(("3.3", "Which box and which threshold did you use? How strongly does the area react if you change the threshold a little?"),
                     ("3.4", "(extra) What is added when you use the whole map instead of the box?"),
                     ("3.5", "Is your area for 2023 closer to 234 ha or to 329 ha? Why could two sources report such different areas for the same site?"))
    mo.vstack(list(ans_32.values()))
    return (ans_32,)


@app.cell(hide_code=True)
def _(choice):
    # Question with fixed answers
    q_36 = choice("3.6", "Your map shows exactly 164 ha. Does this prove that the right pixels are marked?",
                  ["Yes, the area is correct", "No, errors can cancel each other out"])
    q_36
    return (q_36,)


@app.cell(hide_code=True)
def _(feedback, q_36):
    # Feedback
    feedback(q_36, "No, errors can cancel each other out",
             "A map that misses 20 ha of cleared forest and marks 20 ha of something else also gives 164 ha. We also chose the threshold to match this number. "
             "To judge the map itself, we have to check single places, as in the next task.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.3 Checking single places outside the site

    ✏️ Task 3.5 Go back to the figure in 3.1 and choose three places outside the building site with a high difference. Look at them in both satellite images and decide whether something changed on the ground.
    """)
    return


@app.cell(hide_code=True)
def _(answer_grid, grid_layout, mo):
    # Table for your three places
    _rows = ["Place 1", "Place 2", "Place 3"]
    _cols = ["row, column", "what do the images show?", "change on the ground?"]
    grid_places = answer_grid("Table 3.5", _rows, _cols, label="Bright places outside the building site")
    mo.vstack([mo.md("✏️ Your three places"), grid_layout(grid_places, "Table 3.5", _rows, _cols)])
    return (grid_places,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 4 Dating the clearing with a time series

    ### 4.1 How large is the difference where nothing was built?

    Between two years, the difference is practically never 0, even in places without any construction. There are several reasons for this.

    * Environmental factors. A dry summer, a late spring or a winter with a lot of snow changes how the vegetation looks over the year.
    * Land use. Farmers grow another crop, meadows are mown at other times, and forests are thinned.
    * Observations. Clouds hide other days every year, so the model sees another selection of images.

    If a pixel has a difference of 0.15, we therefore cannot say whether this is a lot. We need something to compare it with, and the best comparison is the rest of the map. It had the same weather and was seen by the same satellites, but most of it was not built on.

    For this comparison we sort all pixels of the map by their difference and read off two values.

    * The typical pixel is the one in the middle (the median). Half of the map changed less, half changed more.
    * The 3-out-of-4 line is the value that 3 out of 4 pixels stay below. A pixel far above this line changed more than most of its surroundings, which makes it interesting.

    Why 3 out of 4, and not 9 out of 10? The factory site alone covers more than a tenth of this map. With 9 out of 10, the site itself would push the line up, and we would compare the clearing with itself. The number is a choice and depends on the area.

    ✏️ Move the slider and watch when the factory leaves the grey area.
    """)
    return


@app.cell(hide_code=True)
def _(YEARS, mo, setting, store):
    # Slider for the year
    normal_year = mo.ui.slider(steps=YEARS[1:], value=setting("normal_year", YEARS[1], YEARS[1:]), label=f"compare {YEARS[0]} with a later year", on_change=store("normal_year"))
    normal_year
    return (normal_year,)


@app.cell(hide_code=True)
def _(CENTRE_COL, CENTRE_ROW, DIFF, ORANGE, YEARS, mo, normal_year, np, plt, show):
    # All pixels of the map, the typical pixel and the 3-out-of-4 line
    _d = DIFF[(YEARS[0], normal_year.value)]
    _v = _d[np.isfinite(_d)]
    _q2, _q3 = np.percentile(_v, [50, 75])
    _f = float(_d[CENTRE_ROW, CENTRE_COL])
    _fig, _ax = plt.subplots(figsize=(11, 3.9))
    _ax.axvspan(0, _q3, color="0.88", lw=0, zorder=0)
    _ax.hist(np.clip(_v, 0, 1.2), bins=np.arange(0, 1.22, 0.02), color="#8FA3B0")
    _top = _ax.get_ylim()[1]
    _ax.set_ylim(0, 1.3 * _top)
    _ax.text(_q3 / 2, 1.27 * _top, "3 out of 4\npixels", ha="center", va="top", fontsize=10)
    _ax.axvline(_q3, color="0.4", lw=1.5, label=f"3-out-of-4 line ({_q3:.2f})")
    _ax.axvline(_q2, color="k", lw=1.5, ls=":", label=f"typical pixel ({_q2:.2f})")
    _ax.axvline(min(_f, 1.2), color=ORANGE, lw=3, label=f"factory ({_f:.2f})")
    _ax.set_xlim(0, 1.2)
    _ax.set_xlabel(f"difference from {YEARS[0]} to {normal_year.value}"); _ax.set_ylabel("number of pixels")
    _ax.legend(frameon=False, loc="upper right")
    _fig.tight_layout()
    _more = float((_v < _f).mean())
    mo.vstack([show(_fig), mo.md(f"From {YEARS[0]} to {normal_year.value}, the pixel at the factory changed more than {100 * _more:.0f} out of 100 pixels in the map.")])
    return


@app.cell(hide_code=True)
def _(choice):
    # Question with fixed answers
    q_41 = choice("4.1", "The difference of a pixel lies inside the grey area. What can we conclude?",
                  ["Nothing happened there", "It changed no more than most of the map", "It was not cleared"])
    q_41
    return (q_41,)


@app.cell(hide_code=True)
def _(feedback, q_41):
    # Feedback
    feedback(q_41, "It changed no more than most of the map",
             "The grey area only compares a pixel with its surroundings. A small change on the ground, for example a few felled trees, can still be hidden in it.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.2 In which year should the clearing appear?

    The first trees were felled in February 2020, and an embedding covers the whole year from January to December.
    """)
    return


@app.cell(hide_code=True)
def _(choice):
    # Question with fixed answers
    q_42 = choice("4.2", "Which is the first embedding in which you expect to see the clearing?", ["2019", "2020", "2021"])
    q_42
    return (q_42,)


@app.cell(hide_code=True)
def _(feedback, q_42):
    # Feedback
    feedback(q_42, "2020", "Where trees were felled in February, the model saw forest for a few weeks and bare ground for the rest of 2020. "
             "A second part was cleared at the end of 2020. There, most of the year was still forest, so the largest jump may only appear in 2021.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.3 Time series of a single pixel

    ✏️ Choose a place with the two sliders. They start at the factory.
    """)
    return


@app.cell(hide_code=True)
def _(CENTRE_COL, CENTRE_ROW, H, W, mo, setting, store):
    # Sliders for your place
    row = mo.ui.slider(1, H - 2, value=max(1, min(H - 2, setting("row", CENTRE_ROW))), label="row", show_value=True, full_width=True, on_change=store("row"))
    col = mo.ui.slider(1, W - 2, value=max(1, min(W - 2, setting("col", CENTRE_COL))), label="column", show_value=True, full_width=True, on_change=store("col"))
    mo.vstack([row, col])
    return (col, row,)


@app.cell(hide_code=True)
def _(DIFF, IMG, YEARS, col, mark, mo, photo, plt, row, show):
    # Your place on the latest image, and a closer look through all years
    _last = YEARS[-1]
    _fig, _ax = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    photo(_ax[0], _last)
    _im = _ax[1].imshow(DIFF[(YEARS[0], _last)], cmap="magma", vmin=0, vmax=0.8, interpolation="nearest")
    _ax[1].set_title(f"Difference of the embeddings, {YEARS[0]} to {_last}")
    for _a in _ax:
        mark(_a, row.value, col.value); _a.set_xlabel("column"); _a.set_ylabel("row")
    _fig.colorbar(_im, ax=_ax[1], shrink=0.8, extend="max").set_label("low = similar, high = different")
    _big = show(_fig, photo=True)

    _fig, _ax = plt.subplots(1, len(YEARS), figsize=(1.75 * len(YEARS), 2.2))
    _r0, _c0 = max(row.value - 30, 0), max(col.value - 30, 0)
    for _a, _y in zip(_ax, YEARS):
        if _y in IMG:
            _a.imshow(IMG[_y][_r0:row.value + 31, _c0:col.value + 31], interpolation="nearest")
            mark(_a, row.value - _r0, col.value - _c0)
        _a.set_title(_y); _a.axis("off")
    _fig.tight_layout()
    mo.vstack([_big, mo.md("The same place in every year. Each small image is about 600 m wide."), show(_fig, photo=True)])
    return


@app.cell(hide_code=True)
def _(DIFF, EVENT_YEAR, ORANGE, YEARS, col, mo, np, plt, row, show):
    # The two curves for your place
    _win = (slice(row.value - 1, row.value + 2), slice(col.value - 1, col.value + 2))      # mean of 3 x 3 pixels
    _first = YEARS[0]
    _place = [0.0] + [float(np.nanmean(DIFF[(_first, _y)][_win])) for _y in YEARS[1:]]
    _q = np.array([[0, 0, 0]] + [np.nanpercentile(DIFF[(_first, _y)], [0, 50, 75]) for _y in YEARS[1:]])
    STEP = {_y: float(np.nanmean(DIFF[(_p, _y)][_win])) for _p, _y in zip(YEARS, YEARS[1:])}
    STEP_TYPICAL = {_y: float(np.nanmedian(DIFF[(_p, _y)])) for _p, _y in zip(YEARS, YEARS[1:])}
    mo.stop(not np.isfinite(_place + list(STEP.values())).all(), mo.md("This place has no data (for example water). Choose another place."))

    _fig, _ax = plt.subplots(1, 2, figsize=(14, 4.6))
    _ax[0].fill_between(YEARS, 0, _q[:, 2], color="0.88", lw=0, label="3 out of 4 pixels")
    _ax[0].plot(YEARS, _q[:, 1], color="0.45", label="typical pixel")
    _ax[0].plot(YEARS, _place, "o-", color=ORANGE, lw=2.5, label="your place")
    _ax[0].axvline(EVENT_YEAR, color="k", ls="--", lw=1.2, label=f"first clearing ({EVENT_YEAR})")
    _ax[0].set_title(f"A  Difference from {_first}"); _ax[0].set_ylabel("difference")
    _ax[1].bar([_y - 0.2 for _y in STEP], list(STEP.values()), 0.4, color=ORANGE, label="your place")
    _ax[1].bar([_y + 0.2 for _y in STEP], list(STEP_TYPICAL.values()), 0.4, color="0.6", label="typical pixel")
    _ax[1].set_title("B  Difference from the year before")
    for _a in _ax:
        _a.legend(frameon=False, fontsize=10); _a.set_xticks(YEARS)
        _a.set_ylim(0, max(0.5, 1.15 * max(_a.get_ylim()[1] / 1.05, 0.01)))
    _fig.tight_layout()
    show(_fig)
    return (STEP, STEP_TYPICAL,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Figure A compares every year with 2018, so all lines start at 0. The grey area is the one from 4.1. If your place leaves the grey area and stays above it, the change was permanent.

    Figure B compares every year with the year before. A tall orange bar next to a short grey one marks the year in which your place changed.

    The two figures answer different questions. A forest that slowly dies over several years would hardly stand out in figure B, but it would rise steadily in figure A.
    The dashed line marks 2020, the first embedding that contains the clearing. We know this year from the news and did not use it for the calculation.

    ✏️ Task 4.1 Examine three places. Estimate the year from the small images first, and only then read it from figure B.
    """)
    return


@app.cell(hide_code=True)
def _(answer_grid, grid_layout, mo):
    # Table for the three places
    _rows = ["A  the factory (start position)", "B  a place cleared later", "C  a place that was not cleared"]
    _cols = ["row, column", "year from the images", "year from figure B", "in or above the grey area?"]
    grid_when = answer_grid("Table 4.3", _rows, _cols, label="Three places through the years")
    mo.vstack([mo.md("✏️ Your three places"), grid_layout(grid_when, "Table 4.3", _rows, _cols)])
    return (grid_when,)


@app.cell(hide_code=True)
def _(mo, setting, store):
    # Switch to check your reading of figure B
    check = mo.ui.switch(value=setting("check", False), on_change=store("check"), label="Show the year of the largest jump for the chosen place")
    check
    return (check,)


@app.cell(hide_code=True)
def _(STEP, STEP_TYPICAL, check, col, mo, row):
    # The year of the largest jump
    mo.stop(not check.value)
    _best = max(STEP, key=STEP.get)
    mo.md(f"The largest jump at row {row.value}, column {col.value} is in {_best}. The difference is {STEP[_best]:.2f}, the typical pixel has {STEP_TYPICAL[_best]:.2f} in the same year. "
          + ("This is more than twice the typical value." if STEP[_best] > 2 * STEP_TYPICAL[_best] else "This is less than twice the typical value, so it may only be the usual variation between years."))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.4 Map of the clearing years

    The same comparison works for the whole map. The first figure shows the difference from each year to the next. All maps share the same colour scale.
    """)
    return


@app.cell(hide_code=True)
def _(DIFF, YEARS, np, plt, show):
    # Change map for every step from one year to the next, all with the same colours
    _pairs = list(zip(YEARS, YEARS[1:]))
    _ncol = 4
    _nrow = int(np.ceil(len(_pairs) / _ncol))
    _fig, _ax = plt.subplots(_nrow, _ncol, figsize=(14, 3.7 * _nrow), layout="constrained", squeeze=False)
    for _a in _ax.ravel():
        _a.axis("off")
    for _a, _pair in zip(_ax.ravel(), _pairs):
        _im = _a.imshow(DIFF[_pair], cmap="magma", vmin=0, vmax=0.8, interpolation="nearest")
        _a.set_title(f"{_pair[0]} to {_pair[1]}")
    _bar = _fig.colorbar(_im, ax=_ax, shrink=0.8, extend="max", ticks=[0, 0.2, 0.4, 0.6, 0.8])
    _bar.set_label("difference (low = similar, high = different)")
    show(_fig, photo=True)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    In the second figure, every pixel has the colour of the year with its largest jump. Pixels are only coloured if 2018 and 2025 differ by more than the threshold you calibrated in 3.2.
    """)
    return


@app.cell(hide_code=True)
def _(DIFF, H, W, YEARS, np, photo, plt, show, site_threshold):
    # For each pixel, the year with the largest jump
    from matplotlib.patches import Patch
    _steps = np.stack([np.nan_to_num(DIFF[(_p, _y)]) for _p, _y in zip(YEARS, YEARS[1:])])
    _index = _steps.argmax(0)
    _strong = np.nan_to_num(DIFF[(YEARS[0], YEARS[-1])]) > site_threshold.value
    _colours = plt.get_cmap("turbo")(np.linspace(0.08, 0.95, len(YEARS) - 1))[:, :3]
    _map = np.full((H, W, 3), 0.9)
    _map[_strong] = _colours[_index[_strong]]
    _fig, _ax = plt.subplots(1, 2, figsize=(14.5, 6.2), layout="constrained")
    photo(_ax[0], YEARS[-1])
    _ax[1].imshow(_map, interpolation="nearest")
    _ax[1].set_title("Year of the largest jump")
    _ax[1].legend(handles=[Patch(color=_colours[_i], label=f"{_y}  ({(_strong & (_index == _i)).sum() / 100:.0f} ha)") for _i, _y in enumerate(YEARS[1:])]
                  + [Patch(color="0.9", label=f"difference {YEARS[0]} to {YEARS[-1]}\nbelow {site_threshold.value:.2f}")],
                  loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False, title="largest jump in")
    for _a in _ax:
        _a.axis("off")
    show(_fig, photo=True)
    return (Patch,)


@app.cell(hide_code=True)
def _(answers, mo):
    # Text boxes for your answers
    ans_4 = answers(("4.3", "Do the years from the images and from figure B agree for your three places? If not, what could be the reason?"),
                    ("4.4", "In which order was the site cleared? Compare the map with the phases in the table of 3.2."))
    mo.vstack(list(ans_4.values()))
    return (ans_4,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.5 Your film of the factory

    All years in one film. On the left you see what the satellite saw, on the right what the embedding made of it. The bars at the bottom use your box and your threshold from 3.2.

    ✏️ Choose what the right side shows and how close you want to be. Watch the film twice, first the factory and then only the fields around it. Do their colours stay the same?

    There is one satellite image and one embedding per year. The soft change between two years is only blended for the film.
    """)
    return


@app.cell(hide_code=True)
def _(mo, setting, store):
    # Menus for the film
    film_right = mo.ui.dropdown(["embedding", "changed area, by year"], value=setting("film_right", "embedding", ["embedding", "changed area, by year"]), label="right side", on_change=store("film_right"))
    film_zoom = mo.ui.dropdown(["whole map", "close to the factory"], value=setting("film_zoom", "whole map", ["whole map", "close to the factory"]), label="view", on_change=store("film_zoom"))
    mo.hstack([film_right, film_zoom], justify="start", gap=2)
    return (film_right, film_zoom,)


@app.cell(hide_code=True)
def _(CENTRE_COL, CENTRE_ROW, DIFF, EMB_RGB, EVENT_YEAR, H, IMG, IMG_DAY, W, YEARS, box_cols, box_rows, film_right, film_zoom, io, mo, np, plt, site_threshold):
    # Make the film
    import base64 as _b64
    from matplotlib import font_manager as _fm
    from PIL import Image as _Image, ImageDraw as _Draw, ImageFont as _Font

    _base = EVENT_YEAR - 1                                       # the last year before the clearing
    _font = {_s: _Font.truetype(_fm.findfont(_fm.FontProperties(family="DejaVu Sans", weight="bold" if _s > 20 else "normal")), _s) for _s in (13, 15, 34)}
    _P, _G, _TOP, _LOW = 440, 20, 84, 118                        # size of one picture, gap, space above and below
    _WIDE, _HIGH = 2 * _P + 3 * _G, _TOP + _P + _LOW
    _INK, _DIM, _BACK, _HOT = (240, 240, 240), (150, 158, 168), (16, 20, 26), (255, 140, 40)

    # the part of the map that is shown, always a square
    _half = min(H, W) // 2 if film_zoom.value == "whole map" else min(H, W) // 4
    _r0 = int(np.clip(CENTRE_ROW - _half, 0, H - 2 * _half)); _c0 = int(np.clip(CENTRE_COL - _half, 0, W - 2 * _half))
    _cut = lambda _x: _x[_r0:_r0 + 2 * _half, _c0:_c0 + 2 * _half]

    # changed area inside your box, and the first year in which every pixel is marked
    _box = np.zeros((H, W), bool)
    _box[box_rows.value[0]:box_rows.value[1], box_cols.value[0]:box_cols.value[1]] = True
    _mark = {_y: (np.nan_to_num(DIFF[(_base, _y)]) > site_threshold.value) & _box if _y > _base else np.zeros((H, W), bool) for _y in YEARS}
    _ha = {_y: float(_m.sum() / 100) for _y, _m in _mark.items()}
    _first = np.zeros((H, W), int)
    for _y in YEARS[::-1]:
        _first[_mark[_y]] = _y
    _later = [_y for _y in YEARS if _y > _base]
    _tone = {_y: (np.array(plt.get_cmap("plasma")(0.38 + 0.57 * _i / (len(_later) - 1))[:3]) * 255) for _i, _y in enumerate(_later)}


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
        return (_Image.fromarray(_cut(_sat)).resize((_P, _P), _Image.LANCZOS), _Image.fromarray(_cut(_right)).resize((_P, _P), _Image.NEAREST))


    _PIC = {_y: _sides(_y) for _y in YEARS}
    _top_ha = max(max(_ha.values()), 1)


    def _frame(year, after, t):
        """One picture of the film. t goes from 0 (year) to 1 (the year after it)."""
        _f = _Image.new("RGB", (_WIDE, _HIGH), _BACK); _d = _Draw.Draw(_f)
        for _i, _x in enumerate((_G, 2 * _G + _P)):
            _f.paste(_Image.blend(_PIC[year][_i], _PIC[after][_i], t) if t else _PIC[year][_i], (_x, _TOP))
        _now = after if t > 0.5 else year
        _d.text((_G, 16), str(_now), font=_font[34], fill=_INK)
        _d.text((_G, 60), f"Sentinel-2, {IMG_DAY.get(str(_now), 'no image')}", font=_font[15], fill=_DIM)
        _d.text((2 * _G + _P, 60), "TESSERA embedding" if film_right.value == "embedding" else "changed area, colour = first year", font=_font[15], fill=_DIM)
        _d.text((_WIDE - _G, 24), f"{(1 - t) * _ha[year] + t * _ha[after]:.0f} ha changed since {_base}", font=_font[15], fill=_HOT, anchor="ra")
        _step, _y0 = (_WIDE - 2 * _G) / len(YEARS), _HIGH - 32      # the bars
        for _i, _y in enumerate(YEARS):
            _x = _G + _i * _step
            _grow = 1 if _y <= year else t if _y == after else 0
            _h = 66 * _ha[_y] / _top_ha * _grow
            _colour = (50, 56, 64) if not _grow else _HOT if _y == _now else (120, 78, 40)
            if film_right.value != "embedding" and _grow and _y in _tone:
                _colour = tuple(int(_v) for _v in _tone[_y])     # the bars are the legend of the map
            _d.rectangle((_x + 4, _y0 - _h - 2, _x + _step - 4, _y0), fill=_colour)
            _d.text((_x + _step / 2, _y0 + 8), str(_y), font=_font[13], fill=_INK if _y == _now else _DIM, anchor="ma")
        return _f


    _film, _time = [], []
    for _i, _y in enumerate(YEARS):
        _film.append(_frame(_y, _y, 0)); _time.append(2600 if _i == len(YEARS) - 1 else 1200)
        if _i < len(YEARS) - 1:
            for _t in (0.2, 0.4, 0.6, 0.8):
                _film.append(_frame(_y, YEARS[_i + 1], _t)); _time.append(80)
    _buf = io.BytesIO()
    _film[0].save(_buf, "WEBP", save_all=True, append_images=_film[1:], duration=_time, loop=0, quality=72, method=2)   # small version for the notebook


    def _gif():
        """The film as GIF, made when you click the button."""
        _small = [_x.quantize(128, dither=_Image.Dither.NONE) for _x in _film]
        _out = io.BytesIO()
        _small[0].save(_out, "GIF", save_all=True, append_images=_small[1:], duration=_time, loop=0, disposal=1)
        return _out.getvalue()


    mo.vstack([mo.Html(f'<img alt="Film of the factory area from {YEARS[0]} to {YEARS[-1]}" style="width:100%;max-width:{_WIDE}px" src="data:image/webp;base64,{_b64.b64encode(_buf.getvalue()).decode()}">'),
               mo.download(data=_gif, filename="gruenheide_2018_2025.gif", mimetype="image/gif", label="Download the film as GIF")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Part 5 Changes caused by the satellites, not by the ground

    ⏱️ This part is extra. If you are short of time, go to the summary and export your notebook.

    The typical pixel in figure B can also reveal a problem. Most of the map was not built on, so its value should be similar every year. If it rises for almost all pixels at once, weather or the input data are a more likely reason than a change on the ground.

    There is a known gap in the input data. TESSERA uses optical and radar observations. The radar satellite Sentinel-1B failed in December 2021, and its successor Sentinel-1C has only delivered data since spring 2025.
    In between, many regions had fewer radar observations. The embeddings of these years were therefore computed from different input than those before and after.
    """)
    return


@app.cell(hide_code=True)
def _(STEP_TYPICAL, YEARS, plt, show):
    # The typical pixel only, for every step from one year to the next
    _fig, _ax = plt.subplots(figsize=(9, 3.4))
    _ax.bar(list(STEP_TYPICAL), list(STEP_TYPICAL.values()), 0.55, color="0.6")
    _ax.axvspan(2021.5, 2024.5, color="#E9C46A", alpha=0.25, lw=0, label="years without Sentinel-1B")
    _ax.set_xticks(YEARS[1:]); _ax.set_title("Typical pixel, difference from the year before"); _ax.set_ylabel("difference"); _ax.legend(frameon=False)
    _ax.set_ylim(0, 1.5 * max(STEP_TYPICAL.values()))
    _fig.tight_layout()
    show(_fig)
    return


@app.cell(hide_code=True)
def _(choice):
    # Question with fixed answers
    q_51 = choice("5.1", "In one year, the difference is higher than usual for almost all pixels. How do you deal with this?",
                  ["Report a large change for the whole area", "Compare each place with the typical pixel of the same year", "Leave this year out"])
    q_51
    return (q_51,)


@app.cell(hide_code=True)
def _(feedback, q_51):
    # Feedback
    feedback(q_51, "Compare each place with the typical pixel of the same year",
             "Weather and missing radar data affect the whole map. A clearing affects single places, which then stand out from the typical pixel of the same year.")
    return


@app.cell(hide_code=True)
def _(answers, mo):
    # Text boxes for your answers
    ans_5 = answers(("5.2", "Does the typical pixel show higher values in 2022 or 2025, when the radar input changed?"),
                    ("5.3", "Which parts of the Grünheide story could you read from the embeddings alone, and where did you need images or reports?"))
    mo.vstack(list(ans_5.values()))
    return (ans_5,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Summary

    * The cosine similarity compares the pattern of two embeddings. It shows that a place changed and in which year, but the cause has to come from another source.
    * A single difference value says little. It has to be compared with the rest of the map or with reference data.
    * A matching area is not enough to trust a map, and some differences come from the satellites and not from the ground.

    In the assignment you use the same steps for a change of your choice, and you test if you can find the same kind of change in a second place. The assignment has its own notebook.

    ## Export your notebook

    Click the button to save the complete notebook as one HTML file, with all figures, your settings and your answers. The notebook runs once more in the background for this, which takes about a minute.
    Do this before you close Colab, because everything is deleted when the session ends.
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
