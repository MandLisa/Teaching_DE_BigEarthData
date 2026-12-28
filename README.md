# Teaching_DE_BigEarthData

Hands-on material on **Earth observation embeddings** for the MSc course *Digital Earth: Big Earth Data Concepts* (University of Salzburg, Z_GIS).

Everything runs in your browser with **Google Colab**. You only need a Google account (the one you use for Google Earth Engine works). Nothing is installed on your laptop. The two hands-on sessions work without writing code. In the assignment you write a few lines yourself, and the notebook checks them.

## Session 1: Time vs space

**Engineered features vs. learned embeddings** · hands-on, about 75 min

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MandLisa/Teaching_DE_BigEarthData/blob/main/Embeddings_time_first_colab_launcher.ipynb)

Read NDVI curves, build your own feature space, then explore a learned embedding (TESSERA) from a single pixel to the whole area. Compare both descriptions fairly and test what pixel-wise descriptions miss about space.

## Session 2: Representation learning

**Finding a cleared forest with embeddings** · hands-on, about 55 min

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MandLisa/Teaching_DE_BigEarthData/blob/main/TESSERA_change_colab_launcher.ipynb)

Compare TESSERA embeddings from 2018 to 2025 at a building site near Berlin. Measure change with the cosine similarity, make a change map, check the area against reported numbers and find out the year. At the end you make a short film of the site and download it as a GIF.

**Follow a change of your choice** · assignment

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MandLisa/Teaching_DE_BigEarthData/blob/main/TESSERA_assignment_colab_launcher.ipynb)

Choose your own change and predict what the embeddings will show. Judge 20 points by eye and compare them with the change map. Then write the code for the fingerprint of your change and test it in a second place. An optional extra task leads to a better grade. AI tools are not allowed in the assignment. The assignment sheet with the deadline is on Blackboard.

## How to start

1. Click **Open in Colab** for your notebook and sign in with your Google account.
2. Run **cell 1** (installs marimo and unpacks the notebook, up to a minute) and **cell 2** (starts marimo).
3. Click the link that appears. The notebook opens in a new tab.
4. Only code, no results? Click the yellow **▶ Run** button at the bottom right once.
5. **Keep the Colab tab open** while you work.
6. **Before you leave**, go back to the Colab tab and run **cell 3**. It downloads your work with all your answers. Colab forgets everything when the session ends.

**Working on the assignment for several days?** Cell 3 also downloads `assignment_backup.zip` with your places, answers and settings. Next time, upload this file to Colab first, then run cell 1 and cell 2.

All three are [marimo](https://marimo.io) notebooks. They are *reactive*: when you change a setting, every result that depends on it updates by itself. Colab cannot show marimo notebooks directly, so each of them comes with a small launcher notebook that starts marimo for you.

**Something not working?** If the link opens an empty page, wait a few seconds and reload the tab. If it is still broken, choose *Runtime → Restart session* in Colab and run cell 1 and cell 2 again.

## Data

**Session 1** uses one prepared file for a study area of about 3 × 3 km in the Salzach valley near Anif, south of Salzburg. It is downloaded automatically from the [release `data-v1`](https://github.com/MandLisa/Teaching_DE_BigEarthData/releases/tag/data-v1) (`aoi_salzburg_anif_2024.npz`, about 47 MB) and contains

- Sentinel-2 L2A for 2024 (10 bands, the two least cloudy days per month, cloud mask from the scene classification layer),
- TESSERA v2 *nano* embeddings (128 numbers per 10 m pixel), computed from **Sentinel-2 only**,
- ESA WorldCover 2021 on the same grid.

This is a teaching setup. The published TESSERA embeddings use Sentinel-1 *and* Sentinel-2, a larger model and the full preprocessing, so the results of session 1 are not identical to the official product.

**Session 2 and the assignment** load their data while you work. The published TESSERA embeddings (one per 10 m pixel and year) come from the public archive through the Python package [geotessera](https://github.com/ucam-eo/geotessera), and one clear Sentinel-2 image per summer comes from the Microsoft Planetary Computer. No account is needed.

## Files

| Session | File | What it is |
|---|---|---|
| 1 | `Embeddings_time_first_colab_launcher.ipynb` | Colab launcher for the hands-on (the marimo notebook is packed inside) |
| 1 | `Embeddings_time_first_marimo.py` | The marimo notebook |
| 1 | `TESSERA_embeddings_handson.ipynb` | Earlier stand-alone Jupyter notebook (TESSERA v2 on your laptop), kept for reference |
| 2 | `TESSERA_change_colab_launcher.ipynb` | Colab launcher for the hands-on |
| 2 | `TESSERA_change_marimo.py` | The marimo notebook |
| 2 | `TESSERA_assignment_colab_launcher.ipynb` | Colab launcher for the assignment |
| 2 | `TESSERA_assignment_marimo.py` | The marimo notebook of the assignment |
| both | `embeddings.css` | Small style file for the marimo notebooks |

## Sources

- Feng, Z. et al. (2025). TESSERA: precomputed FAIR global pixel embeddings for Earth representation and analysis. [arXiv:2506.20380](https://arxiv.org/abs/2506.20380). Code and weights: [ucam-eo/tessera](https://github.com/ucam-eo/tessera), [huggingface.co/geotessera](https://huggingface.co/geotessera)
- Sentinel-2 L2A and ESA WorldCover via [Microsoft Planetary Computer](https://planetarycomputer.microsoft.com)
- Zanaga, D. et al. (2022). ESA WorldCover 10 m 2021 v200. [doi:10.5281/zenodo.7254221](https://doi.org/10.5281/zenodo.7254221)

Contains modified Copernicus Sentinel data (2018 to 2025).

## Contact

Lisa Mandl, Z_GIS, University of Salzburg
