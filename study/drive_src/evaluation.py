"""Evaluation and raster export utilities for Sergipe HPM."""
from pathlib import Path
import numpy as np
import rasterio
from rasterio.transform import from_origin


def compute_cumulative_success_rate(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Computes percentage of discoveries captured as a function of cumulative exploration area."""
    order = np.argsort(y_pred)[::-1]
    sorted_y = y_true[order]

    total_pos = np.sum(sorted_y)
    if total_pos == 0:
        return np.linspace(0, 1, len(y_true)), np.zeros(len(y_true))

    cum_discoveries = np.cumsum(sorted_y) / float(total_pos)
    cum_area = np.arange(1, len(y_true) + 1) / float(len(y_true))
    return cum_area, cum_discoveries


def save_geotiff_raster(
    array: np.ndarray,
    minx: float,
    maxy: float,
    res_m: float,
    out_path: Path,
    nodata: float | int | None = None,
) -> None:
    """Saves 2D array as standard GeoTIFF with exact 250m origin transform and optional NoData value."""
    h, w = array.shape
    transform = from_origin(minx, maxy, res_m, res_m)
    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=1,
        dtype=array.dtype,
        crs="EPSG:31984",
        transform=transform,
        nodata=nodata,
    ) as dst:
        dst.write(array, 1)
