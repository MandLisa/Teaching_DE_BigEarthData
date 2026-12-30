import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    app_title="Assignment, follow a change of your choice",
    css_file="embeddings.css",
)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Assignment: follow a change of your choice
    ### Digital Earth: Big Earth Data Concepts, representation learning

    Choose a change of the land surface between 2018 and 2025, larger than 10 hectares, for example a fire, a solar park or a shrinking glacier.

    | Step | What you do |
    |:---|:---|
    | 1 Choose | a place, and a source that says what happened and when |
    | 2 Predict | write down what you expect before you see the embeddings |
    | 3 Test | judge 20 points by eye, then compare them with the change map |
    | 4 Search | write the code for the fingerprint, and look for the same kind of change in a second place |
    | 5 Explain | what fits your predictions, what does not, and why |
    | 6 Extra | for a better grade: build a better fingerprint and test it in two new places |

    Run the cells from top to bottom with ▶ or Shift + Enter. ✏️ marks a task and 💬 a question. You change three cells yourself, two with your places and one with a few lines of code. Everything else works with menus and sliders.
    **AI tools are not allowed**, not for the code and not for the text. The answers have to come from your own places and your own eyes.
    Colab deletes everything when the session ends. At the end of every working day, run cell 3 in the launcher tab. It downloads a backup, and the launcher explains how to continue with it.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Setup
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
    # They are saved every time you change one (assignment_answers.json, assignment_answers.md, assignment_workbook.html)
    # and loaded again when you reopen the notebook.
    ANSWERS_FILE = "assignment_answers.json"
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
                f"<h1>My assignment, follow a change of your choice</h1>"
                f"<p>Digital Earth: Big Earth Data Concepts, saved {datetime.date.today():%d %B %Y}</p>"
                + "".join(_parts) + "</body></html>")


    def save_answer(key, value):
        """Save one answer (called every time you change an answer)."""
        SAVED_ANSWERS[key] = value
        with open(ANSWERS_FILE, "w") as _f:
            json.dump(SAVED_ANSWERS, _f, indent=1, ensure_ascii=False)
        with open("assignment_answers.md", "w", encoding="utf8") as _f:
            _f.write(answers_text())
        with open("assignment_workbook.html", "w", encoding="utf8") as _f:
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
    SETTINGS_FILE = "assignment_settings.json"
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


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 1 Choose

    ✏️ Look for a change and a source that says what happened and when, for example a news article, an official report or a database. Good places to start are [EFFIS](https://effis.jrc.ec.europa.eu) for fires, [NASA Earth Observatory](https://earthobservatory.nasa.gov) and local news.

    ✏️ Then enter your place below. You find the coordinates with a right click in Google Maps. Google Maps shows latitude first, here **longitude comes first**.

    * `before` is the last year before the change, `after` the first year in which the change is visible for most of the year. An embedding covers January to December. For a fire in September 2021, take 2020 and 2022.
    * TESSERA has no embeddings for open water. For a lake or the sea, choose a place on the shore.
    """)
    return


@app.cell
def _():
    # Your place. Change these lines.
    PLACE_1 = dict(name="Grünheide, car factory", centre=(13.7909, 52.3956), before=2019, after=2021)

    SIZE_KM = 4                      # the area is 4 km x 4 km
    YEARS = list(range(2018, 2026))  # 2018 to 2025
    return (PLACE_1, SIZE_KM, YEARS,)


@app.cell(hide_code=True)
def _(PLACE_1, YEARS, mo):
    # Check your place
    EVENT_YEAR = PLACE_1["after"]
    PLACE_TAG = f"{PLACE_1['centre'][0]}_{PLACE_1['centre'][1]}"
    _problems = []
    if PLACE_TAG == "13.7909_52.3956":
        _problems.append("This is still the example from the hands-on. Enter your own place.")
    if not (-180 <= PLACE_1["centre"][0] <= 180 and -90 <= PLACE_1["centre"][1] <= 90):
        _problems.append("The coordinates are not valid. Longitude comes first, then latitude.")
    if not (PLACE_1["before"] in YEARS and PLACE_1["after"] in YEARS and PLACE_1["before"] < PLACE_1["after"]):
        _problems.append("Both years must be between 2018 and 2025, and `before` must be earlier than `after`.")
    _lon, _lat = PLACE_1["centre"]
    mo.md("\n\n".join(f"⚠️ {_p}" for _p in _problems)
          + f"\n\nYour place is **{PLACE_1['name']}**, from {PLACE_1['before']} to {PLACE_1['after']}. "
          f"[Check it on a map](https://www.openstreetmap.org/?mlat={_lat}&mlon={_lon}#map=13/{_lat}/{_lon})")
    return (EVENT_YEAR, PLACE_TAG,)


@app.cell(hide_code=True)
def _(answers, mo):
    # Text boxes for your answers
    ans_1 = answers(("1.1", "What happened at your place, and how large is the area?"),
                    ("1.2", "When did it happen, according to your source?"),
                    ("1.3", "Your source (title, author or publisher, date, link)"))
    mo.vstack(list(ans_1.values()))
    return (ans_1,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 2 Predict

    ✏️ Answer the four questions before you load the data. When you click the button, your prediction is saved with date and time, and then the data can be loaded.
    You do not lose anything if the prediction turns out to be wrong. A wrong prediction with a good explanation is a very good result.
    """)
    return


@app.cell(hide_code=True)
def _(answers, mo):
    # Text boxes for your prediction
    ans_2 = answers(("2.1", "Where in the 4 km x 4 km area will the embeddings change?"),
                    ("2.2", "In which year will the embedding change most? Remember that it covers the whole year from January to December."),
                    ("2.3", "What will the curve over the years look like? Sudden and permanent, slow, or does it go back again?"),
                    ("2.4", "Where do you expect a difference that has nothing to do with your change?"))
    save_prediction = mo.ui.run_button(label="Save my prediction")
    mo.vstack(list(ans_2.values()) + [save_prediction])
    return (ans_2, save_prediction,)


@app.cell(hide_code=True)
def _(datetime, json, mo):
    # Predictions are saved with date and time and cannot be changed afterwards
    def saved_prediction(key, place, boxes, clicked):
        """Returns the saved prediction (or None) and what to show."""
        try:
            with open("assignment_prediction.json", encoding="utf8") as _f:
                _all = json.load(_f)
        except (OSError, ValueError):
            _all = {}
        _text, _note = {_k: _v.strip() for _k, _v in boxes.items()}, "No prediction saved yet."
        if clicked and key not in _all:
            if all(_text.values()):
                _all[key] = dict(time=f"{datetime.datetime.now(datetime.timezone.utc):%d %B %Y, %H:%M} UTC", place=place, text=_text)
                with open("assignment_prediction.json", "w", encoding="utf8") as _f:
                    json.dump(_all, _f, indent=1, ensure_ascii=False)
            else:
                _note = "Please answer all questions first."
        _saved = _all.get(key)
        if not _saved:
            return None, mo.md(_note)
        return _saved, mo.md(f"**Your prediction for {_saved['place']}, saved on {_saved['time']}**\n\n"
                             + "\n".join(f"* {_k}  {_v}" for _k, _v in _saved["text"].items())
                             + "\n\nIt stays as it is, also if you change the text boxes above.")
    return (saved_prediction,)


@app.cell(hide_code=True)
def _(PLACE_1, PLACE_TAG, ans_2, save_prediction, saved_prediction):
    # Save the prediction. Every place has its own prediction.
    PREDICTION, _out = saved_prediction(PLACE_TAG, PLACE_1["name"], ans_2.value, save_prediction.value)
    _out
    return (PREDICTION,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 3 Test

    ✏️ Load the data. This takes two to four minutes.
    """)
    return


@app.cell(hide_code=True)
def _(json, mo, np, os):
    # Functions that load the TESSERA embeddings and one clear Sentinel-2 image per year
    def load_place(centre, years, size_km):
        """Embeddings and images of one place. Everything is stored on disk after the first download."""
        _dy = size_km / 2 / 111.2
        _dx = _dy / np.cos(np.radians(centre[1]))
        _bbox = (centre[0] - _dx, centre[1] - _dy, centre[0] + _dx, centre[1] + _dy)
        _tag = f"{centre[0]}_{centre[1]}_{size_km}_" + ("_".join(map(str, years)) if len(years) < 3 else f"{years[0]}_{years[-1]}")
        _emb, _transform, _crs = read_embeddings(_bbox, years, f"embeddings_{_tag}.npz")
        _h, _w = _emb[years[0]].shape[:2]
        _img, _day = read_images(_bbox, years, (_h, _w), _transform, _crs, f"images_{_tag}.npz")
        from rasterio.warp import transform as _warp
        _x, _y = _warp("EPSG:4326", _crs, [centre[0]], [centre[1]])      # the centre as row and column
        return dict(emb=_emb, img=_img, day=_day, h=_h, w=_w,
                    col=int((_x[0] - _transform[2]) / _transform[0]), row=int((_y[0] - _transform[5]) / _transform[4]),
                    empty=[_yr for _yr in years if np.isfinite(_emb[_yr]).all(-1).mean() < 0.5])
    def read_embeddings(bbox, years, name):
        """Ready-made embeddings from the public TESSERA archive, stored on disk after the first download."""
        if os.path.exists(name):
            _f = np.load(name)
            return {int(k[1:]): _f[k] for k in _f.files if k.startswith("e")}, _f["transform"], str(_f["crs"])
        from geotessera import GeoTesseraZarr
        _gt, _emb = GeoTesseraZarr(), {}
        for _y in mo.status.progress_bar(years, title="Loading the embeddings", remove_on_exit=True):
            _e, _t, _crs = _gt.read_region(bbox, year=_y)
            _emb[_y] = _e.astype(np.float16)
        _t = np.array(list(_t)[:6], float)
        np.savez(name, transform=_t, crs=str(_crs), **{f"e{_y}": _e for _y, _e in _emb.items()})
        return _emb, _t, str(_crs)


    def read_images(bbox, years, shape, transform, crs, name):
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
        for _y in mo.status.progress_bar(years, title="Loading the satellite images", remove_on_exit=True):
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
        if len(_img) == len(years):                         # keep only a complete set
            np.savez(name, days=json.dumps(_days), **{f"i{_y}": _i for _y, _i in _img.items()})
        return _img, _days
    return (load_place, read_embeddings, read_images,)


@app.cell(hide_code=True)
def _(PLACE_1, PREDICTION, SIZE_KM, YEARS, difference, load_place, mo):
    # Load your place
    mo.stop(PREDICTION is None, mo.md("Save your prediction in step 2 first."))
    _p = load_place(PLACE_1["centre"], YEARS, SIZE_KM)
    mo.stop(bool(_p["empty"]), mo.md(f"There are no embeddings here for {_p['empty']}. Is it open water? Choose another place in step 1."))
    EMB, IMG, IMG_DAY, H, W, CENTRE_ROW, CENTRE_COL = _p["emb"], _p["img"], _p["day"], _p["h"], _p["w"], _p["row"], _p["col"]
    mo.stop(not {PLACE_1["before"], PLACE_1["after"]} <= set(IMG), mo.md("There is no satellite image for one of your two years. Run this cell again, or choose another year."))
    DIFF = {(_a, _b): difference(EMB[_a], EMB[_b]) for _i, _a in enumerate(YEARS) for _b in YEARS[_i + 1:]}   # every pair of years


    def photo(ax, year):
        """Draw the satellite image of one year."""
        if year in IMG:
            ax.imshow(IMG[year], interpolation="nearest")
        else:
            ax.set_facecolor("#EEEEEE")
            ax.set_xlim(0, W); ax.set_ylim(H, 0)
        ax.set_title(f"Sentinel-2, {IMG_DAY.get(str(year), str(year) + ' (no image)')}")


    mo.md(f"Data loaded: {len(YEARS)} years, {H} × {W} pixels of 10 m, 128 dimensions per pixel and year.")
    return (CENTRE_COL, CENTRE_ROW, DIFF, EMB, H, IMG, IMG_DAY, W, photo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.1 Your own judgement first

    A map can only be checked with something that does not come from the map. So you make your own reference before you see any result.

    ✏️ The notebook has chosen 20 points in your area. For each point you see the satellite image before and after. Did the land surface at the marked pixel change? Choose "cannot tell" if you are really not sure, but not more than five times.
    Only look at the images. The change map in 3.2 appears when you have judged all 20 points.
    """)
    return


@app.cell(hide_code=True)
def _(DIFF, H, IMG, PLACE_1, W, mark, mo, np, plt, show):
    # 20 points, always the same ones for your place
    _a, _b = PLACE_1["before"], PLACE_1["after"]
    D_EMB = np.nan_to_num(DIFF[(_a, _b)])
    _inside = np.zeros((H, W), bool)
    _inside[16:H - 16, 16:W - 16] = True
    _inside &= np.isfinite(DIFF[(_a, _b)])
    _mid, _high = np.percentile(D_EMB[_inside], [75, 95])
    _rng = np.random.default_rng(int(abs(PLACE_1["centre"][0] * 1e4)) + int(abs(PLACE_1["centre"][1] * 1e4)) + _a + _b)
    _chosen = []
    for _group, _number in ((D_EMB > _high, 8), ((D_EMB > _mid) & (D_EMB <= _high), 6), (D_EMB <= _mid, 6)):
        _rc = _rng.permutation(np.argwhere(_group & _inside))
        _k = 0
        for _p in _rc:                                            # points should not lie next to each other
            if _k < _number and all(np.hypot(*(_p - _q)) > 8 for _q in _chosen):
                _chosen.append(_p)
                _k += 1
    for _p in _rng.permutation(np.argwhere(_inside))[:2000]:      # fill up if a group was too small
        if len(_chosen) < 20 and all(np.hypot(*(_p - _q)) > 8 for _q in _chosen):
            _chosen.append(_p)
    POINTS = [tuple(int(_v) for _v in _chosen[_i]) for _i in _rng.permutation(len(_chosen))]

    _fig, _ax = plt.subplots(5, 8, figsize=(14, 9.6), layout="constrained")
    for _i, (_r, _c) in enumerate(POINTS):
        for _j, _y in enumerate((_a, _b)):
            _x = _ax[_i // 4, 2 * (_i % 4) + _j]
            _x.imshow(IMG[_y][_r - 15:_r + 16, _c - 15:_c + 16], interpolation="nearest")
            mark(_x, 15, 15)
            _x.set_title(f"{_i + 1}   {_y}" if _j == 0 else f"{_y}", loc="left", fontweight="bold" if _j == 0 else "normal", fontsize=11)
            _x.axis("off")
    mo.vstack([show(_fig, photo=True), mo.md("Each image is about 300 m wide. The marked pixel is in the middle.")])
    return (D_EMB, POINTS,)


@app.cell(hide_code=True)
def _(PLACE_1, PLACE_TAG, POINTS, SAVED_ANSWERS, WORKBOOK, mo, save_answer):
    # Menus for your judgement
    _key = f"Points {PLACE_TAG} {PLACE_1['before']}-{PLACE_1['after']}"
    _rows = [f"Point {_i + 1}" for _i in range(len(POINTS))]
    WORKBOOK[_key] = dict(kind="table", label="My judgement of the 20 points", rows=_rows, cols=["judgement"], corner="")
    _options = ["changed", "not changed", "cannot tell"]
    judgement = mo.ui.dictionary({_r: mo.ui.dropdown(_options, value=SAVED_ANSWERS.get(f"{_key} | {_r} | judgement") if SAVED_ANSWERS.get(f"{_key} | {_r} | judgement") in _options else None,
                                                     label=_r.replace("Point ", ""), on_change=lambda _v, _k=f"{_key} | {_r} | judgement": save_answer(_k, _v or "")) for _r in _rows})
    mo.vstack([mo.hstack([judgement[_r] for _r in _rows[_i:_i + 4]], justify="start", gap=2, widths="equal") for _i in range(0, len(_rows), 4)])
    return (judgement,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.2 The change map

    ✏️ Move the threshold until your change stands out and the rest of the map stays calm.
    """)
    return


@app.cell(hide_code=True)
def _(mo, setting, store):
    # Slider for the threshold
    threshold = mo.ui.slider(0.05, 1.0, step=0.05, value=setting("threshold", 0.2), label="threshold", show_value=True, on_change=store("threshold"))
    threshold
    return (threshold,)


@app.cell(hide_code=True)
def _(D_EMB, IMG, PLACE_1, judgement, mo, np, photo, plt, show, threshold):
    # Change map
    _open = [_k for _k, _v in judgement.value.items() if not _v]
    mo.stop(bool(_open), mo.md(f"Judge all 20 points in 3.1 first. Still open: {', '.join(_k.replace('Point ', '') for _k in _open)}."))
    MARK_EMB = D_EMB > threshold.value
    _fig, _ax = plt.subplots(2, 2, figsize=(11, 10), layout="constrained")
    photo(_ax[0, 0], PLACE_1["before"]); photo(_ax[0, 1], PLACE_1["after"])
    _im = _ax[1, 0].imshow(D_EMB, cmap="magma", vmin=0, vmax=0.8, interpolation="nearest"); _ax[1, 0].set_title("Difference of the embeddings")
    _fig.colorbar(_im, ax=_ax[1, 0], shrink=0.85, extend="max")
    _back = np.repeat((0.25 + 0.6 * IMG[PLACE_1["after"]].mean(-1) / 255)[..., None], 3, -1)
    _back[MARK_EMB] = (0.90, 0.40, 0.10)
    _ax[1, 1].imshow(_back, interpolation="nearest"); _ax[1, 1].set_title(f"Marked as changed, {MARK_EMB.sum() / 100:.0f} ha")
    for _x in _ax.flat:
        _x.tick_params(labelsize=8)
    show(_fig, photo=True)
    return (MARK_EMB,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.3 Who was right?

    Now the change map is compared with your own judgement. Eight of the 20 points had a very high difference, six a medium one and six a low one. Points you could not judge are left out.
    Points with a high difference were chosen more often than their area would suggest. So the numbers are not the accuracy of the whole map.
    """)
    return


@app.cell(hide_code=True)
def _(D_EMB, MARK_EMB, POINTS, judgement, mo):
    # Your judgement against the change map
    _j = [judgement.value[f"Point {_i + 1}"] for _i in range(len(POINTS))]
    _use = [_i for _i, _v in enumerate(_j) if _v != "cannot tell"]
    _map = [bool(MARK_EMB[_p]) for _p in POINTS]
    _right = sum(_map[_i] == (_j[_i] == "changed") for _i in _use)
    _sign = lambda _i: ("changed" if _map[_i] else "not changed") + ("" if _i not in _use or _map[_i] == (_j[_i] == "changed") else " ❌")
    mo.vstack([mo.md(f"The change map agrees with you in **{_right} of {len(_use)}** points."
                     + (" You could not judge more than five points. Look at them again, or choose a place with clearer images." if len(_j) - len(_use) > 5 else "")),
               mo.md("| Point | row, column | your eyes | change map | difference |\n|:---|:---|:---|:---|:---|\n"
                     + "\n".join(f"| {_i + 1} | {POINTS[_i][0]}, {POINTS[_i][1]} | {_j[_i]} | {_sign(_i)} | {D_EMB[POINTS[_i]]:.2f} |" for _i in range(len(POINTS))))])
    return


@app.cell(hide_code=True)
def _(answers, mo):
    # Text boxes for your answers
    ans_31 = answers(("3.1", "Choose one point where the change map and your eyes disagree. What do you see there, and who is right? Give the number of the point. If there is none, take the point that was hardest to judge."),
                     ("3.2", "Move the threshold up and down. How does the agreement change, and which mistakes do you get at both ends?"),
                     ("3.3", "You have seen one summer day per year, the embedding the whole year. At which of your points could this matter?"))
    mo.vstack(list(ans_31.values()))
    return (ans_31,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 3.4 Curve over the years

    ✏️ Move the two sliders to a pixel in the middle of your change. It is used again in step 4. The figures are the same as in the hands-on. Figure A compares every year with 2018, figure B with the year before.
    """)
    return


@app.cell(hide_code=True)
def _(CENTRE_COL, CENTRE_ROW, H, MARK_EMB, PLACE_TAG, W, mo, setting, store):
    # Sliders for your place
    mo.stop(MARK_EMB is None)          # only after the judgement in 3.1
    row = mo.ui.slider(1, H - 2, value=max(1, min(H - 2, setting(f"row_{PLACE_TAG}", CENTRE_ROW))), label="row", show_value=True, full_width=True, on_change=store(f"row_{PLACE_TAG}"))
    col = mo.ui.slider(1, W - 2, value=max(1, min(W - 2, setting(f"col_{PLACE_TAG}", CENTRE_COL))), label="column", show_value=True, full_width=True, on_change=store(f"col_{PLACE_TAG}"))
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
    mo.vstack([_big, mo.md("The same place in every year. Patch size 600 × 600 m."), show(_fig, photo=True)])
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
    _ax[0].plot(YEARS, _q[:, 1], color="0.45", label="median of the map")
    _ax[0].plot(YEARS, _place, "o-", color=ORANGE, lw=2.5, label="your place")
    _ax[0].axvline(EVENT_YEAR, color="k", ls="--", lw=1.2, label=f"after your change ({EVENT_YEAR})")
    _ax[0].set_title(f"A  Difference from {_first}"); _ax[0].set_ylabel("difference")
    _ax[1].bar([_y - 0.2 for _y in STEP], list(STEP.values()), 0.4, color=ORANGE, label="your place")
    _ax[1].bar([_y + 0.2 for _y in STEP], list(STEP_TYPICAL.values()), 0.4, color="0.6", label="median of the map")
    _ax[1].set_title("B  Difference from the year before")
    for _a in _ax:
        _a.legend(frameon=False, fontsize=10); _a.set_xticks(YEARS)
        _a.set_ylim(0, max(0.5, 1.15 * max(_a.get_ylim()[1] / 1.05, 0.01)))
    _fig.tight_layout()
    show(_fig)
    return (STEP, STEP_TYPICAL,)


@app.cell(hide_code=True)
def _(answers, mo):
    # Text box for your answer
    ans_32 = answers(("3.4", "In which year does the curve go up, or how does it change over time? Does it stay clearly above the grey line (half of all pixels changed more, half less)?"))
    mo.vstack(list(ans_32.values()))
    return (ans_32,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 4 Search

    This step is new. Until now you asked how much a pixel changed, and the answer was one number. Now you ask **in which way** it changed.

    ### 4.1 Write the code for the fingerprint

    For a pixel, we subtract the embedding before from the embedding after. This gives one value for each of the 128 dimensions. Together they describe the change itself. The mean over some pixels of your change is its **fingerprint**.
    Later we compare the change of every pixel in another place with this fingerprint. The measure is the cosine similarity that you know from the hands-on, only now it does not compare two embeddings but two changes.

    ✏️ Replace `None` in both functions. One or two lines each are enough. `axis=0` works over the pixels, `axis=-1` over the 128 dimensions. The cell below tells you if it works.
    """)
    return


@app.cell
def _():
    # Your code
    def my_fingerprint(before, after):
        """before, after: embeddings of the chosen pixels, shape (number of pixels, 128).
        Returns one value per dimension (128), after minus before, averaged over the pixels."""
        return None


    def my_match(change, fingerprint):
        """change: shape (rows, columns, 128). fingerprint: shape (128,).
        Returns the cosine similarity of every pixel with the fingerprint, shape (rows, columns)."""
        return None
    return (my_fingerprint, my_match,)


@app.cell(hide_code=True)
def _(difference, mo, my_fingerprint, my_match, np):
    # Test your code with small random data
    _rng = np.random.default_rng(3)
    _b, _a, _c = _rng.normal(size=(40, 128)), _rng.normal(size=(40, 128)) + 0.5, _rng.normal(size=(6, 7, 128)) * 3
    _say = []
    try:
        _f, _want = my_fingerprint(_b, _a), np.average(_a - _b, axis=0)
        if _f is None:
            _say.append("my_fingerprint: still returns None.")
        elif np.shape(_f) != (128,):
            _say.append(f"my_fingerprint: the result has the shape {np.shape(_f)}, it should be (128,). Look at the axis.")
        elif np.allclose(_f, -_want):
            _say.append("my_fingerprint: the sign is wrong. It is after minus before.")
        elif not np.allclose(_f, _want):
            _say.append("my_fingerprint: the shape is right, the numbers are not. Is it the mean of the differences?")
        _m, _want = my_match(_c, _a[0]), 1 - difference(_c, _a[0])
        if _m is None:
            _say.append("my_match: still returns None.")
        elif np.shape(_m) != (6, 7):
            _say.append(f"my_match: the result has the shape {np.shape(_m)}, it should be (6, 7). One value per pixel. Look at the axis.")
        elif np.allclose(_m, 1 - _want):
            _say.append("my_match: this is the difference. Here we need the similarity.")
        elif np.abs(_m).max() > 1.001:
            _say.append("my_match: there are values above 1. Did you divide by both lengths?")
        elif not np.allclose(_m, _want, atol=1e-4):
            _say.append("my_match: the shape is right, the numbers are not. Compare with the formula in part 2 of the hands-on.")
    except Exception as _err:
        _say.append(f"Your code stops with an error: {type(_err).__name__}, {_err}")
    CODE_OK = not _say
    mo.md("✅ Both functions work." if CODE_OK else "\n\n".join(f"⬜ {_t}" for _t in _say))
    return (CODE_OK,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.2 The fingerprint of your change

    ✏️ The fingerprint is taken around the pixel you chose in 3.4, from the pixels above the threshold of 3.2. Choose how large the window is. It should only contain your change.
    """)
    return


@app.cell(hide_code=True)
def _(mo, setting, store):
    # Settings for the fingerprint
    window = mo.ui.slider(30, 610, step=20, value=setting("window", 90), label="window in metres", show_value=True, on_change=store("window"))
    minus_typical = mo.ui.switch(value=setting("minus_typical", False), label="subtract the typical change of the map", on_change=store("minus_typical"))
    mo.vstack([window, minus_typical])
    return (minus_typical, window,)


@app.cell(hide_code=True)
def _(CODE_OK, DIFF, EMB, H, IMG, ORANGE, PLACE_1, W, col, minus_typical, mo, my_fingerprint, np, plt, row, show, threshold, window):
    # Calculate the fingerprint
    def change_vectors(before, after, subtract):
        """After minus before for every pixel, in all 128 dimensions, and the typical change of the map."""
        _d = np.asarray(after, np.float32) - np.asarray(before, np.float32)
        _typical = np.nanmedian(_d.reshape(-1, _d.shape[-1])[::7], axis=0) if subtract else np.zeros(_d.shape[-1], np.float32)
        return _d - _typical, _typical                           # what almost all pixels have in common, for example a dry year


    mo.stop(not CODE_OK, mo.md("First finish your code in 4.1."))
    CHANGE_1, _typical = change_vectors(EMB[PLACE_1["before"]], EMB[PLACE_1["after"]], minus_typical.value)
    _k = window.value // 20                                      # pixels to each side
    _box = np.zeros((H, W), bool)
    _box[max(0, row.value - _k):row.value + _k + 1, max(0, col.value - _k):col.value + _k + 1] = True
    FINGER_PIXELS = _box & (np.nan_to_num(DIFF[(PLACE_1["before"], PLACE_1["after"])]) > threshold.value)
    mo.stop(FINGER_PIXELS.sum() < 5, mo.md("Fewer than 5 changed pixels in the window. Move the pixel in 3.4, choose a larger window or a lower threshold."))
    FINGERPRINT = np.asarray(my_fingerprint(EMB[PLACE_1["before"]][FINGER_PIXELS].astype(np.float32), EMB[PLACE_1["after"]][FINGER_PIXELS].astype(np.float32))) - _typical

    _rows = [EMB[PLACE_1["before"]][FINGER_PIXELS].astype(np.float32).mean(0), EMB[PLACE_1["after"]][FINGER_PIXELS].astype(np.float32).mean(0), FINGERPRINT]
    _m = np.abs(_rows).max()
    _fig = plt.figure(figsize=(14, 4.6), layout="constrained")
    _gs = _fig.add_gridspec(3, 2, width_ratios=[1, 2.7])
    _a = _fig.add_subplot(_gs[:, 0])
    _a.imshow(IMG[PLACE_1["after"]] if PLACE_1["after"] in IMG else np.full((H, W, 3), 230, np.uint8), interpolation="nearest")
    _a.contour(FINGER_PIXELS, [0.5], colors=[ORANGE], linewidths=1.8)
    _a.set_title(f"Pixels used for the fingerprint ({FINGER_PIXELS.sum()})"); _a.axis("off")
    for _i, (_v, _t) in enumerate(zip(_rows, (f"Before, {PLACE_1['before']}", f"After, {PLACE_1['after']}", "After minus before, the fingerprint"))):
        _b = _fig.add_subplot(_gs[_i, 1])
        _im = _b.imshow(_v[None], cmap="RdBu_r", vmin=-_m, vmax=_m, aspect="auto", interpolation="nearest")
        _b.set_yticks([]); _b.set_xticks([0, 31, 63, 95, 127], [1, 32, 64, 96, 128] if _i == 2 else [""] * 5)
        _b.set_title(_t, loc="left", color=ORANGE if _i == 2 else "black")
    show(_fig)
    return (CHANGE_1, FINGERPRINT, FINGER_PIXELS, change_vectors,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.3 Your second place and your control

    ✏️ Find a second place where the same kind of thing happened. If you studied a forest fire in Portugal, take a forest fire in Greece. You need a source here, too.

    ✏️ Then find a place where something changed for another reason, for example a clearing instead of a fire. It is your control. A good control looks similar at first sight. An airport built on a field is a weak control for a forest fire, a clearing in a forest is a strong one.

    Remove the `None` and enter both places in the same way as in step 1.
    """)
    return


@app.cell
def _():
    # Your second place (same kind of change) and your control (another reason). Change these lines.
    PLACE_2 = None   # dict(name="...", centre=(longitude, latitude), before=2020, after=2022)
    PLACE_3 = None   # dict(name="...", centre=(longitude, latitude), before=2020, after=2022)
    return (PLACE_2, PLACE_3,)


@app.cell(hide_code=True)
def _(PLACE_2, PLACE_3, SIZE_KM, YEARS, load_place, mo):
    # Load the other places, only the two years that are needed
    OTHER = []
    _msg = []
    for _label, _p in (("Second place", PLACE_2), ("Control", PLACE_3)):
        if _p is None:
            _msg.append(f"{_label}: not entered yet.")
            continue
        if not (_p["before"] in YEARS and _p["after"] in YEARS and _p["before"] < _p["after"]):
            _msg.append(f"{_label}: both years must be between 2018 and 2025, and `before` must be earlier than `after`.")
            continue
        _data = load_place(_p["centre"], [_p["before"], _p["after"]], SIZE_KM)
        if _data["empty"]:
            _msg.append(f"{_label}: there are no embeddings here for {_data['empty']}.")
            continue
        OTHER.append((_label, _p, _data))
        _msg.append(f"{_label}: {_p['name']} is loaded.")
    mo.md("\n\n".join(_msg))
    return (OTHER,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.4 Predict again

    ✏️ Commit yourself before you see the result.
    """)
    return


@app.cell(hide_code=True)
def _(answers, mo):
    # Text boxes for your second prediction
    ans_41 = answers(("4.1", "Your second place, your control, and the sources for both"),
                     ("4.2", "How well will the fingerprint match in the second place, from 0 (another change) to 1 (the same change)? Why?"),
                     ("4.3", "And in the control? Why should it be higher or lower?"))
    save_search = mo.ui.run_button(label="Save my prediction")
    mo.vstack(list(ans_41.values()) + [save_search])
    return (ans_41, save_search,)


@app.cell(hide_code=True)
def _(OTHER, ans_41, mo, save_search, saved_prediction):
    # Save the second prediction
    mo.stop(len(OTHER) < 2, mo.md("Enter your second place and your control in 4.3 first."))
    _tag = "search " + " ".join(f"{_p['centre'][0]}_{_p['centre'][1]}_{_p['before']}_{_p['after']}" for _, _p, _d in OTHER)
    PREDICTION_2, _out = saved_prediction(_tag, " and ".join(_p["name"] for _, _p, _d in OTHER), ans_41.value, save_search.value)
    _out
    return (PREDICTION_2,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.5 Does the fingerprint travel?

    Your function `my_match` now compares the change of every pixel with your fingerprint.

    * Close to 1 means that the pixel changed in the same way as your place.
    * Around 0 means that it changed in another way.
    * Below 0 means that it changed in the opposite direction, for example a forest that grows back.

    Pixels below the threshold are grey, because a pixel that hardly changed has no meaningful direction.

    ✏️ Choose the threshold for the other places, and from which value on you call it a match.
    """)
    return


@app.cell(hide_code=True)
def _(mo, setting, store):
    # Settings for the search
    search_threshold = mo.ui.slider(0.05, 1.0, step=0.05, value=setting("search_threshold", 0.2), label="threshold (how much)", show_value=True, on_change=store("search_threshold"))
    match_line = mo.ui.slider(0.1, 0.95, step=0.05, value=setting("match_line", 0.5), label="match from (in which way)", show_value=True, on_change=store("match_line"))
    mo.hstack([search_threshold, match_line], justify="start", gap=2)
    return (match_line, search_threshold,)


@app.cell(hide_code=True)
def _(CHANGE_1, EMB, FINGERPRINT, H, IMG, OTHER, PLACE_1, PREDICTION_2, W, change_vectors, difference, match_line, minus_typical, mo, my_match, np, plt, search_threshold, show):
    # Compare every pixel with the fingerprint
    mo.stop(PREDICTION_2 is None, mo.md("Save your prediction in 4.4 first."))
    _places = [("First place", PLACE_1, dict(emb=EMB, img=IMG, h=H, w=W), CHANGE_1)]
    _places += [(_l, _p, _d, change_vectors(_d["emb"][_p["before"]], _d["emb"][_p["after"]], minus_typical.value)[0]) for _l, _p, _d in OTHER]
    _fig, _ax = plt.subplots(len(_places), 4, figsize=(15, 4 * len(_places)), layout="constrained", squeeze=False)
    _lines, MATCHES = [], {}
    for _row, (_label, _p, _d, _change) in zip(_ax, _places):
        _diff = difference(_d["emb"][_p["before"]], _d["emb"][_p["after"]])
        _on = np.nan_to_num(_diff) > search_threshold.value
        _match = np.where(_on, my_match(_change, FINGERPRINT), np.nan)
        MATCHES[_label] = (_p, _d, _diff, _match)
        for _a, _y in zip(_row, (_p["before"], _p["after"])):
            if _y in _d["img"]:
                _a.imshow(_d["img"][_y], interpolation="nearest")
            _a.set_title(f"{_label}, {_y}")
        _i1 = _row[2].imshow(_diff, cmap="magma", vmin=0, vmax=0.8, interpolation="nearest"); _row[2].set_title("How much? Difference")
        _cm = plt.get_cmap("RdYlGn").copy(); _cm.set_bad("0.85")
        _i2 = _row[3].imshow(_match, cmap=_cm, vmin=-1, vmax=1, interpolation="nearest"); _row[3].set_title("In which way? Match with the fingerprint")
        _fig.colorbar(_i1, ax=_row[2], shrink=0.8, extend="max"); _fig.colorbar(_i2, ax=_row[3], shrink=0.8)
        for _a in _row:
            _a.set_xticks([]); _a.set_yticks([])
        _n = int(_on.sum())
        _hit = int((np.nan_to_num(_match, nan=-1) >= match_line.value).sum())
        _lines.append(f"| {_label}, {_p['name']} | {_n / 100:.0f} | {_hit / 100:.0f} | {100 * _hit / max(_n, 1):.0f} % | {np.nanmedian(_match) if _n else float('nan'):.2f} |")
    mo.vstack([show(_fig, photo=True),
               mo.md("| Place | changed (ha) | of these, match (ha) | share | typical match |\n|:---|:---|:---|:---|:---|\n" + "\n".join(_lines)
                     + "\n\nThe first place is only there for comparison. It has to match, because the fingerprint comes from it.")])
    return (MATCHES,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ✏️ Switch on "subtract the typical change of the map" in 4.2 and look again. Weather and missing radar data can shift nearly all pixels of a map in the same direction. If your matches disappear, they had more to do with the year than with your change.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 4.6 Your counterexample

    ✏️ Find one pixel where the fingerprint is wrong. Either it matches although something else happened there, or it does not match although it should. Use the match map in 4.5 to find candidates, and look at them here.
    """)
    return


@app.cell(hide_code=True)
def _(MATCHES, mo, setting, store):
    # Menu and sliders for the counterexample
    where = mo.ui.dropdown(list(MATCHES), value=setting("where", "Second place", list(MATCHES)), label="place", on_change=store("where"))
    _n = max(_d["h"] for _p, _d, _x, _m in MATCHES.values()); _w = max(_d["w"] for _p, _d, _x, _m in MATCHES.values())
    ex_row = mo.ui.slider(0, _n - 1, value=min(_n - 1, setting("ex_row", _n // 2)), label="row", show_value=True, full_width=True, on_change=store("ex_row"))
    ex_col = mo.ui.slider(0, _w - 1, value=min(_w - 1, setting("ex_col", _w // 2)), label="column", show_value=True, full_width=True, on_change=store("ex_col"))
    mo.vstack([where, ex_row, ex_col])
    return (ex_col, ex_row, where,)


@app.cell(hide_code=True)
def _(MATCHES, ex_col, ex_row, mark, mo, np, plt, show, where):
    # Your counterexample in the match map and in both satellite images
    _p, _d, _diff, _match = MATCHES[where.value]
    _r, _c = min(ex_row.value, _d["h"] - 1), min(ex_col.value, _d["w"] - 1)
    _fig, _ax = plt.subplots(1, 3, figsize=(14, 4.8), layout="constrained")
    _cm = plt.get_cmap("RdYlGn").copy(); _cm.set_bad("0.85")
    _ax[0].imshow(_match, cmap=_cm, vmin=-1, vmax=1, interpolation="nearest"); mark(_ax[0], _r, _c)
    _ax[0].set_title(f"Match, {where.value}"); _ax[0].set_xlabel("column"); _ax[0].set_ylabel("row")
    _r0, _c0 = max(_r - 25, 0), max(_c - 25, 0)
    for _x, _y in zip(_ax[1:], (_p["before"], _p["after"])):
        if _y in _d["img"]:
            _x.imshow(_d["img"][_y][_r0:_r + 26, _c0:_c + 26], interpolation="nearest"); mark(_x, _r - _r0, _c - _c0)
        _x.set_title(f"{_y}, about 500 m wide"); _x.axis("off")
    _v = _match[_r, _c]
    mo.vstack([show(_fig, photo=True), mo.md(f"Row {_r}, column {_c}. Difference {_diff[_r, _c]:.2f}, " + (f"match {_v:.2f}." if np.isfinite(_v) else "below the threshold, so there is no match value."))])
    return


@app.cell(hide_code=True)
def _(answers, mo):
    # Text boxes for your answers
    ans_4 = answers(("4.4", "Compare the result with your prediction. Which one was wrong, and what did you not think of?"),
                    ("4.5", "What does your control tell you? Does the fingerprint describe your change, or something more general?"),
                    ("4.6", "Your counterexample. What do you see in the images, and why is the fingerprint wrong there?"),
                    ("4.7", "What happens if you subtract the typical change of the map?"))
    mo.vstack(list(ans_4.values()))
    return (ans_4,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 5 Explain

    ✏️ Read your prediction in step 2 again and compare it with your results. Keep observation and explanation apart. "The difference rises in 2021" is an observation. "The forest burned" is an explanation and needs a source.
    """)
    return


@app.cell(hide_code=True)
def _(answers, mo):
    # Text boxes for your answers
    ans_5 = answers(("5.1", "What fits your prediction from step 2, and what does not?"),
                    ("5.2", "What is the reason for the change? Use a second source that does not depend on the embeddings, and give the link."),
                    ("5.3", "Describe one difference in your map that is not your change, and explain it."),
                    ("5.4", "At which point did you change your mind while you worked on this?"))
    mo.vstack(list(ans_5.values()))
    return (ans_5,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Step 6 Extra task for a better grade

    This step is optional. Your fingerprint comes from one place. So it may contain things that belong to this place and not to the change, for example the local crops or the weather of that year. Can you build a better one?

    ### 6.1 Your idea

    ✏️ Write a function that returns a better fingerprint. You decide how. It may use the changed pixels of your first place, your second place and your control. One idea is to combine both places, another one is to leave out what the control has in common with them. Your own ideas are welcome.
    """)
    return


@app.cell
def _():
    # Your code for a better fingerprint
    def my_better_fingerprint(change_1, change_2, change_control):
        """The three inputs are after minus before, shape (number of pixels, 128).
        change_1: the pixels of your fingerprint in 4.2
        change_2: the pixels in your second place that match (4.5)
        change_control: the changed pixels in your control
        Returns one value per dimension (128)."""
        return None
    return (my_better_fingerprint,)


@app.cell(hide_code=True)
def _(CHANGE_1, FINGERPRINT, FINGER_PIXELS, MATCHES, change_vectors, difference, match_line, minus_typical, mo, my_better_fingerprint, np, search_threshold):
    # Calculate the better fingerprint
    def changed_pixels(label, only_matches):
        """After minus before for the changed pixels of one place."""
        _p, _d, _diff, _match = MATCHES[label]
        _on = np.nan_to_num(_match, nan=-2) >= match_line.value if only_matches else np.nan_to_num(_diff) > search_threshold.value
        return change_vectors(_d["emb"][_p["before"]], _d["emb"][_p["after"]], minus_typical.value)[0][_on]


    _inputs = [CHANGE_1[FINGER_PIXELS], changed_pixels("Second place", True), changed_pixels("Control", False)]
    _n = [len(_x) for _x in _inputs]
    mo.stop(min(_n) < 5, mo.md(f"The function needs at least 5 pixels from each place. Now there are {_n[0]}, {_n[1]} and {_n[2]}. Change the settings in 4.5."))
    BETTER, _say = None, ""
    try:
        _f = my_better_fingerprint(*[_x.copy() for _x in _inputs])
        if _f is None:
            _say = "`my_better_fingerprint` still returns None. This step is optional."
        elif np.shape(_f) != (128,) or not np.isfinite(_f).all() or not np.any(_f):
            _say = f"The result should have 128 values, one per dimension, not all zero and without gaps. Now it has the shape {np.shape(_f)}."
        else:
            BETTER = np.asarray(_f, np.float32)
            _say = (f"Your function works. It used {_n[0]} pixels from the first place, {_n[1]} from the second place and {_n[2]} from the control. "
                    f"The similarity between the first and the better fingerprint is {1 - float(difference(FINGERPRINT, BETTER)):.2f}.")
    except Exception as _err:
        _say = f"Your code stops with an error: {type(_err).__name__}, {_err}"
    mo.md(_say)
    return (BETTER, changed_pixels,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 6.2 Two new places

    Your better fingerprint has already seen the places of step 4. A fair test needs places it has not seen.

    ✏️ Enter a new place with the same kind of change, and a new control. You need sources for both.
    """)
    return


@app.cell
def _():
    # Two places that you have not used before. Change these lines.
    PLACE_4 = None   # same kind of change:  dict(name="...", centre=(longitude, latitude), before=2020, after=2022)
    PLACE_5 = None   # new control:          dict(name="...", centre=(longitude, latitude), before=2020, after=2022)
    return (PLACE_4, PLACE_5,)


@app.cell(hide_code=True)
def _(PLACE_1, PLACE_2, PLACE_3, PLACE_4, PLACE_5, SIZE_KM, YEARS, load_place, mo):
    # Load the two new places
    NEW, _msg = [], []
    _used = {tuple(_p["centre"]) for _p in (PLACE_1, PLACE_2, PLACE_3) if _p}
    for _label, _p in (("New place", PLACE_4), ("New control", PLACE_5)):
        if _p is None:
            _msg.append(f"{_label}: not entered yet.")
            continue
        if tuple(_p["centre"]) in _used:
            _msg.append(f"{_label}: you have already used this place.")
            continue
        if not (_p["before"] in YEARS and _p["after"] in YEARS and _p["before"] < _p["after"]):
            _msg.append(f"{_label}: both years must be between 2018 and 2025, and `before` must be earlier than `after`.")
            continue
        _data = load_place(_p["centre"], [_p["before"], _p["after"]], SIZE_KM)
        if _data["empty"]:
            _msg.append(f"{_label}: there are no embeddings here for {_data['empty']}.")
            continue
        NEW.append((_label, _p, _data))
        _msg.append(f"{_label}: {_p['name']} is loaded.")
    mo.md("\n\n".join(_msg))
    return (NEW,)


@app.cell(hide_code=True)
def _(answers, mo):
    # Text boxes for your third prediction
    ans_61 = answers(("6.1", "Your idea. What is different in the better fingerprint, and why should it help?"),
                     ("6.2", "Your two new places and the sources for both"),
                     ("6.3", "What will be different from the first fingerprint, in the new place and in the new control?"))
    save_extra = mo.ui.run_button(label="Save my prediction")
    mo.vstack(list(ans_61.values()) + [save_extra])
    return (ans_61, save_extra,)


@app.cell(hide_code=True)
def _(BETTER, NEW, ans_61, mo, save_extra, saved_prediction):
    # Save the third prediction
    mo.stop(BETTER is None or len(NEW) < 2, mo.md("First finish your code in 6.1 and enter two new places in 6.2."))
    _tag = "extra " + " ".join(f"{_p['centre'][0]}_{_p['centre'][1]}_{_p['before']}_{_p['after']}" for _, _p, _d in NEW)
    PREDICTION_3, _out = saved_prediction(_tag, " and ".join(_p["name"] for _, _p, _d in NEW), ans_61.value, save_extra.value)
    _out
    return (PREDICTION_3,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### 6.3 Is it really better?

    A good fingerprint matches in the new place and does not match in the new control. The threshold and the match line are the ones you chose in 4.5. Do not change them now, or the test is not fair any more.
    """)
    return


@app.cell(hide_code=True)
def _(BETTER, FINGERPRINT, NEW, PREDICTION_3, change_vectors, difference, match_line, minus_typical, mo, my_match, np, plt, search_threshold, show):
    # Compare both fingerprints in the two new places
    mo.stop(PREDICTION_3 is None, mo.md("Save your prediction in 6.2 first."))
    _fig, _ax = plt.subplots(2, 4, figsize=(15, 8), layout="constrained")
    _cm = plt.get_cmap("RdYlGn").copy(); _cm.set_bad("0.85")
    _lines = []
    for _row, (_label, _p, _d) in zip(_ax, NEW):
        _change = change_vectors(_d["emb"][_p["before"]], _d["emb"][_p["after"]], minus_typical.value)[0]
        _on = np.nan_to_num(difference(_d["emb"][_p["before"]], _d["emb"][_p["after"]])) > search_threshold.value
        for _a, _y in zip(_row, (_p["before"], _p["after"])):
            if _y in _d["img"]:
                _a.imshow(_d["img"][_y], interpolation="nearest")
            _a.set_title(f"{_label}, {_y}")
        _share = []
        for _a, _f, _t in zip(_row[2:], (FINGERPRINT, BETTER), ("First fingerprint", "Better fingerprint")):
            _match = np.where(_on, my_match(_change, _f), np.nan)
            _im = _a.imshow(_match, cmap=_cm, vmin=-1, vmax=1, interpolation="nearest"); _a.set_title(_t)
            _share.append(int((np.nan_to_num(_match, nan=-2) >= match_line.value).sum()))
        _fig.colorbar(_im, ax=_row[3], shrink=0.8)
        for _a in _row:
            _a.set_xticks([]); _a.set_yticks([])
        _n = int(_on.sum())
        _lines.append(f"| {_label}, {_p['name']} | {_n / 100:.0f} | {_share[0] / 100:.0f} ha ({100 * _share[0] / max(_n, 1):.0f} %) | {_share[1] / 100:.0f} ha ({100 * _share[1] / max(_n, 1):.0f} %) |")
    mo.vstack([show(_fig, photo=True),
               mo.md("| Place | changed (ha) | match, first fingerprint | match, better fingerprint |\n|:---|:---|:---|:---|\n" + "\n".join(_lines))])
    return


@app.cell(hide_code=True)
def _(answers, mo):
    # Text boxes for your answers
    ans_6 = answers(("6.4", "Is your new fingerprint better? Use the numbers of both places."),
                    ("6.5", "Why did it work, or why not? What would you try next?"))
    mo.vstack(list(ans_6.values()))
    return (ans_6,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Your fingerprint does not have to be better to get the better grade. A fair test and a good explanation count.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Before you hand in
    """)
    return


@app.cell(hide_code=True)
def _(CODE_OK, PREDICTION, PREDICTION_2, ans_1, ans_31, ans_4, ans_5, judgement, mo):
    # Which parts are still missing?
    _done = lambda _d, *_keys: all(_d.value[_k].strip() for _k in _keys)
    _check = [("You wrote both predictions first (step 2 and 4.4)", PREDICTION is not None and PREDICTION_2 is not None),
              ("and compared them honestly with the result (4.4 and 5.1)", _done(ans_4, "4.4") and _done(ans_5, "5.1")),
              ("You judged the 20 points and compared them with the change map (3.1 to 3.3)", all(judgement.value.values()) and _done(ans_31, "3.1", "3.2", "3.3")),
              ("Your code for the fingerprint works (4.1)", CODE_OK),
              ("You tested the fingerprint in a second place and a control, and show a counterexample (4.5 and 4.6)", _done(ans_4, "4.5", "4.6")),
              ("You used two sources that do not depend on the embeddings (1.3 and 5.2)", _done(ans_1, "1.3") and _done(ans_5, "5.2")),
              ("You show one difference that is not your change and explain it (5.3)", _done(ans_5, "5.3"))]
    mo.md("\n".join(f"* {'✅' if _ok else '⬜'} {_t}" for _t, _ok in _check)
          + "\n\nThis list only checks if something is there, not if it is good.")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    You hand in two files on Blackboard.

    * **One page (PDF)** with your predictions, the change map with your own judgement, the search in the second place, your counterexample and your explanation. Somebody who does not know your place should understand it in three minutes. Right-click a figure to copy it, and mark in at least one figure by hand what the reader should see. If you did the extra task, add a second page for it.
    * **Your notebook (HTML)** with all figures. Click the button below. The notebook runs once more in the background, which takes a minute or two.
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
        _nb = "TESSERA_assignment_marimo.py"
    if os.path.exists("my_assignment.html"):
        os.remove("my_assignment.html")
    with mo.status.spinner(title="Exporting the notebook, this takes about a minute ..."):
        _res = _sp.run([_sys.executable, "-m", "marimo", "export", "html", _nb, "-o", "my_assignment.html", "-f"], capture_output=True, text=True)
    if os.path.exists("my_assignment.html"):
        with open("my_assignment.html", "rb") as _f:
            _out = mo.download(data=_f.read(), filename="my_assignment.html", mimetype="text/html", label="Download my notebook (HTML)")
    else:
        _out = mo.vstack([mo.md("The export did not work. You can still download your answers without figures, or run cell 3 in the Colab launcher tab."),
                          mo.download(data=workbook_html().encode("utf8"), filename="my_answers.html", mimetype="text/html", label="Download my answers (HTML)")])
    _out
    return


if __name__ == "__main__":
    app.run()
