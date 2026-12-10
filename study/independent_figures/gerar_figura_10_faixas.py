"""Gera a apresentação por faixas dos mapas de favorabilidade e suporte."""

import numpy as np
from matplotlib import colors
from matplotlib.ticker import FuncFormatter
from PIL import Image

import build_figures as base
import matplotlib.pyplot as plt


FIGURE_NAME = 'fig10_favorabilidade_e_suporte_faixas'
SCORE_LEVELS = (0.00, 0.10, 0.25, 0.40, 0.55, 0.70, 1.00)
SUPPORT_LEVELS = (0.00, 0.01, 0.10, 0.20, 0.35, 0.50, 1.00)


def save_banded_figure(score, support):
    if score.shape != base.ROI.shape or support.shape != base.ROI.shape:
        raise ValueError('Os rasters devem coincidir com a grade do estudo')
    for raster in (score, support):
        if not np.isfinite(raster).all() or raster.min() < 0 or raster.max() > 1:
            raise ValueError('Os rasters devem conter valores finitos no intervalo [0, 1]')

    nrows, ncols = score.shape
    xmin, xmax, ymin, ymax = base.ext
    x = xmin + (np.arange(ncols) + .5) * (xmax - xmin) / ncols
    y = ymax - (np.arange(nrows) + .5) * (ymax - ymin) / nrows
    cmap = colors.ListedColormap(plt.colormaps['inferno'](np.linspace(.10, .96, len(SCORE_LEVELS) - 1)))
    formatter = FuncFormatter(lambda value, _: f'{value:.2f}'.replace('.', ','))

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(11, 5.9), layout='constrained')
    panels = (
        (score, SCORE_LEVELS, 'A. Favorabilidade exploratória'),
        (support, SUPPORT_LEVELS, 'B. Suporte geoquímico'),
    )
    for ax, (raster, levels, title) in zip(axes, panels, strict=True):
        base.mapaxis(ax, grid=False)
        ax.grid(color='white', alpha=.23, lw=.45)
        ax.set_title(title, loc='left', fontweight='bold', color='black', pad=9)
        # Interpola a posição dos contornos na grade nativa. O raster permanece íntegro.
        ax.set_rasterization_zorder(1)
        fill = ax.contourf(x, y, raster, levels=levels, cmap=cmap,
                           norm=colors.BoundaryNorm(levels, cmap.N), zorder=0)
        base.recorte.clip_artist(fill, ax)
        bar = fig.colorbar(fill, ax=ax, orientation='horizontal', ticks=levels, format=formatter,
                           spacing='uniform', drawedges=True, pad=.047, shrink=.92, aspect=30)
        bar.outline.set_linewidth(.6)
        bar.dividers.set_color('white')
        bar.dividers.set_linewidth(.5)
        bar.ax.tick_params(length=2.5, labelsize=8.5)

    axes[1].set_ylabel('')
    base.save(fig, FIGURE_NAME, include_footer=False)


def main():
    reference = base.BASE.parents[1] / 'reference'
    with Image.open(reference / 'favorabilidade_independente.tif') as image:
        score = np.asarray(image)
    with Image.open(reference / 'suporte_independente.tif') as image:
        support = np.asarray(image)
    save_banded_figure(score, support)


if __name__ == '__main__':
    main()
