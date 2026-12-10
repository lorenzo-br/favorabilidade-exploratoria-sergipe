"""Exporta os GeoTIFFs com NoData fora do recorte cartográfico do projeto."""

import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd
from PIL import Image, TiffImagePlugin

import recorte

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NODATA = -9999
GEO_TAG_TYPES = {33550: 12, 33922: 12, 34735: 3, 34737: 2}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--referencia', action='store_true', help='Recorta os mapas congelados sem recalcular o modelo.')
    args = parser.parse_args()
    source_dir = ROOT / 'reference' if args.referencia else HERE / 'dados_derivados'
    output_dir = ROOT / 'outputs/mapas_recortados' if args.referencia else source_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    roi = recorte.grid_mask()
    valid_cells = int(roi.sum())

    result = {}
    for stem in ('favorabilidade_independente', 'suporte_independente'):
        source = source_dir / f'{stem}.tif'
        destination = output_dir / f'{stem}_recorte_provisorio.tif'
        tags = TiffImagePlugin.ImageFileDirectory_v2()
        with Image.open(source) as image:
            original = np.asarray(image, dtype=np.float32)
            for key, tag_type in GEO_TAG_TYPES.items():
                tags[key] = image.tag_v2[key]
                tags.tagtype[key] = tag_type
        tags[42113] = str(NODATA)
        tags.tagtype[42113] = 2
        clipped = np.where(roi, original, np.float32(NODATA))
        Image.fromarray(clipped).save(destination, format='TIFF', compression='raw', tiffinfo=tags)
        with Image.open(destination) as image:
            assert np.array_equal(np.asarray(image), clipped)
            assert image.tag_v2[42113] == str(NODATA) and 31984 in image.tag_v2[34735]
        result[destination.name] = {
            'pixels_validos': valid_cells, 'pixels_nodata': roi.size - valid_cells, 'nodata': NODATA, 'epsg': 31984,
        }

    wells = pd.read_csv(ROOT / 'data/base_compilada/pocos_classificados.csv')
    inside = recorte.contains(wells.x_utm, wells.y_utm)
    outside = wells.loc[~inside, ['well_id', 'population', 'x_utm', 'y_utm']]
    result['mascara'] = {
        'fonte': recorte.LABEL, 'area_grade_km2': valid_cells * .25**2,
        'n_pocos_dentro': int(inside.sum()), 'pocos_fora': outside.to_dict('records'),
    }
    report = json.dumps(result, ensure_ascii=False, indent=2)
    (output_dir / 'verificacao_recorte.json').write_text(report, encoding='utf-8')
    print(report)


if __name__ == '__main__':
    main()
