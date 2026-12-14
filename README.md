# Teaching_DE_BigEarthData

Hands-on material on **Earth observation embeddings** for the MSc course *Digital Earth: Big Earth Data Concepts* (University of Salzburg, Z_GIS).

The practicals run in your browser with **Google Colab**. You only need a Google account (the one you use for Google Earth Engine works). Nothing is installed on your laptop and you don't need to write code.

## The practicals

| | Practical | Session | Open |
|---|---|---|---|
| 1 | **Engineered features vs. learned embeddings**<br>Read NDVI curves, build your own feature space, then explore a learned embedding (TESSERA) from a single pixel to the whole area. Compare both descriptions fairly and test what pixel-wise descriptions miss about space. | Time vs space · ~75 min | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MandLisa/Teaching_DE_BigEarthData/blob/main/Embeddings_time_first_colab_launcher.ipynb) |
| 2 | **Embeddings: from pixels to maps**<br>Compute embeddings for the course area or an area of your own choice, look at them as maps, compare places, group them, and test them against a spectral baseline and a land cover map. Includes the assignment building blocks. | Representation learning · 60 min + assignment | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/MandLisa/Teaching_DE_BigEarthData/blob/main/Embeddings_pixels_to_maps_colab_launcher.ipynb) |

## How to start

1. Click **Open in Colab** for your practical and sign in with your Google account.
2. Run **cell 1** (installs marimo and unpacks the practical, about 30 seconds) and **cell 2** (starts marimo).
3. Click the link **➜ Open the practical**. The notebook opens in a new tab.
4. Only code, no results? Click the yellow **▶ Run** button at the bottom right once.
5. **Keep the Colab tab open** while you work.
6. **Before you leave**, go back to the Colab tab and run **cell 3**. It downloads your notebook with all your answers (and your own area file, if you made one). Colab forgets everything when the session ends.

The practicals are [marimo](https://marimo.io) notebooks. They are *reactive*: when you change a setting, every result that depends on it updates by itself. Colab cannot show marimo notebooks directly, so each practical comes as a small launcher notebook that starts marimo for you.

**Something not working?** If the link opens an empty page, wait a few seconds and reload the tab. If it is still broken, choose *Runtime → Restart session* in Colab and run cell 1 and cell 2 again.

## Data

Both practicals use one prepared file for a study area of about 3 × 3 km in the Salzach valley near Anif, south of Salzburg. It is downloaded automatically from the [release `data-v1`](https://github.com/MandLisa/Teaching_DE_BigEarthData/releases/tag/data-v1) (`aoi_salzburg_anif_2024.npz`, about 47 MB) and contains

- Sentinel-2 L2A for 2024 (10 bands, the two least cloudy days per month, cloud mask from the scene classification layer),
- TESSERA v2 *nano* embeddings (128 numbers per 10 m pixel), computed from **Sentinel-2 only**,
- ESA WorldCover 2021 on the same grid.

This is a teaching setup. The published TESSERA embeddings use Sentinel-1 *and* Sentinel-2, a larger model and the full preprocessing, so the results here are not identical to the official product.

## Files

| File | What it is |
|---|---|
| `Embeddings_time_first_colab_launcher.ipynb` | Colab launcher for practical 1 (the marimo notebook is packed inside) |
| `Embeddings_pixels_to_maps_colab_launcher.ipynb` | Colab launcher for practical 2 |
| `TESSERA_embeddings_handson.ipynb` | Earlier stand-alone Jupyter notebook (TESSERA v2 on your laptop), kept for reference |

## Sources

- Feng, Z. et al. (2025). TESSERA: precomputed FAIR global pixel embeddings for Earth representation and analysis. [arXiv:2506.20380](https://arxiv.org/abs/2506.20380). Code and weights: [ucam-eo/tessera](https://github.com/ucam-eo/tessera), [huggingface.co/geotessera](https://huggingface.co/geotessera)
- Sentinel-2 L2A and ESA WorldCover via [Microsoft Planetary Computer](https://planetarycomputer.microsoft.com)
- Zanaga, D. et al. (2022). ESA WorldCover 10 m 2021 v200. [doi:10.5281/zenodo.7254221](https://doi.org/10.5281/zenodo.7254221)

Contains modified Copernicus Sentinel data (2024).

## Contact

Lisa Mandl, Z_GIS, University of Salzburg
