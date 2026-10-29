"""Verifica integridade dos insumos e resultados numéricos do cenário congelado."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parent
STUDY=ROOT/'study'
FIG=STUDY/'independent_figures'
REF=ROOT/'reference'

def check_inputs():
    manifest=json.loads((ROOT/'manifesto_insumos.json').read_text(encoding='utf-8'))
    failures=[]
    for record in manifest['files']:
        p=ROOT/record['path']
        if not p.is_file():
            failures.append(f"ausente: {record['path']}")
            continue
        digest=hashlib.sha256()
        with p.open('rb') as f:
            for block in iter(lambda:f.read(1024*1024),b''):
                digest.update(block)
        if p.stat().st_size!=record['size'] or digest.hexdigest()!=record['sha256']:
            failures.append(f"conteúdo alterado: {record['path']}")
    if failures:
        raise RuntimeError('Falha na verificação dos insumos:\n'+'\n'.join(failures))
    print(f"Integridade: {len(manifest['files'])} arquivos conferidos.")

def check_full():
    import numpy as np
    import pandas as pd
    from PIL import Image
    from sklearn.metrics import roc_auc_score, average_precision_score

    base=FIG/'dados_derivados'
    current=json.loads((base/'validacao_experimental_metadados.json').read_text(encoding='utf-8'))
    reference=json.loads((REF/'validacao_experimental_metadados.json').read_text(encoding='utf-8'))
    for key in ('roc_auc','average_precision','prevalence'):
        if not np.isclose(current[key],reference[key],atol=1e-7,rtol=1e-7):
            raise AssertionError(f'{key}: {current[key]} != {reference[key]}')
    # Preserve round-trip precision: tiny score differences can change ranks.
    a=pd.read_csv(base/'predicoes_oof_experimento.csv',float_precision='round_trip').sort_values('well_id').reset_index(drop=True)
    b=pd.read_csv(REF/'predicoes_oof_experimento.csv',float_precision='round_trip').sort_values('well_id').reset_index(drop=True)
    if not a[['well_id','Target','fold']].equals(b[['well_id','Target','fold']]):
        raise AssertionError('Poços, classes ou folds diferem da referência')
    col='escore_oof_experimento_independente'
    err=float(np.max(np.abs(a[col].to_numpy()-b[col].to_numpy())))
    if err>1e-6:
        raise AssertionError(f'Predições OOF diferem da referência: erro máximo {err}')
    if not np.isclose(roc_auc_score(a.Target,a[col]),reference['roc_auc'],atol=1e-7):
        raise AssertionError('ROC-AUC não confere com as predições')
    if not np.isclose(average_precision_score(a.Target,a[col]),reference['average_precision'],atol=1e-7):
        raise AssertionError('Precisão média não confere com as predições')
    imp=json.loads((base/'imputacao_rf_metadados.json').read_text(encoding='utf-8'))
    orig=json.loads((REF/'imputacao_rf_metadados.json').read_text(encoding='utf-8'))
    for key in ('eligible_rows','imputed_eligible_rows','measured_training_rows','measured_training_wells'):
        if imp[key]!=orig[key]:raise AssertionError(f'{key} diverge da referência')
    # Verifica a tabela compilada inteira, incluindo rótulos, fontes e Ro;
    # não basta reproduzir somente os totais ou as métricas agregadas.
    made=pd.read_csv(ROOT/'outputs/base_compilada/intervalos_geoquimicos.csv',float_precision='round_trip')
    saved=pd.read_csv(ROOT/'data/base_compilada/intervalos_geoquimicos.csv',float_precision='round_trip')
    if len(made)!=len(saved) or list(made.columns)!=list(saved.columns):
        raise AssertionError('A tabela compilada de intervalos possui outro formato')
    numeric=['Topo','Base','X','Y','S1','S2','Tmax','Ro']
    numeric_error={}
    for field in numeric:
        v=made[field].to_numpy(dtype=float); ref=saved[field].to_numpy(dtype=float)
        if not np.allclose(v,ref,atol=1e-6,rtol=1e-9,equal_nan=True):
            raise AssertionError(f'Tabela de intervalos diverge em {field}')
        diff=np.abs(v-ref)
        numeric_error[field]=float(np.nanmax(diff)) if np.isfinite(diff).any() else 0.
    for field in [x for x in made.columns if x not in numeric]:
        if not made[field].fillna('').equals(saved[field].fillna('')):
            raise AssertionError(f'Tabela de intervalos diverge em {field}')
    raster_diffs={}
    for name in ('favorabilidade_independente.tif','suporte_independente.tif'):
        with Image.open(base/name) as im: now=np.asarray(im).copy()
        with Image.open(REF/name) as im: old=np.asarray(im).copy()
        if now.shape!=old.shape or not np.isfinite(now).all():
            raise AssertionError(f'Grade inválida: {name}')
        delta=float(np.max(np.abs(now-old)))
        if delta>1e-5:raise AssertionError(f'{name}: erro máximo {delta}')
        raster_diffs[name]=delta
    files=list((FIG/'figuras').glob('*.png'))
    if len(files)!=16:raise AssertionError(f'Esperadas 16 figuras PNG; encontradas {len(files)}')
    pixel_equal=0
    for image in files:
        with Image.open(image) as im:
            im.verify()
        with Image.open(image) as im:
            dpi=im.info.get('dpi')
            if not dpi or abs(dpi[0]-300)>1:raise AssertionError(f'DPI inválido: {image.name}')
        for ext in ('.svg','.pdf'):
            if not image.with_suffix(ext).is_file():raise AssertionError(f'Falta {image.with_suffix(ext).name}')
        original=REF/'figuras_do_manuscrito'/image.name
        if original.is_file():
            with Image.open(image) as im: generated_pixels=np.asarray(im.convert('RGBA'))
            with Image.open(original) as im: reference_pixels=np.asarray(im.convert('RGBA'))
            if generated_pixels.shape==reference_pixels.shape and np.array_equal(generated_pixels,reference_pixels):
                pixel_equal+=1
    report={'resultado':'aprovado','pocos':len(a),'roc_auc':float(current['roc_auc']),
            'precisao_media':float(current['average_precision']),'max_diferenca_oof':err,
            'max_diferenca_rasters':raster_diffs,'max_diferenca_intervalos':numeric_error,'figuras':len(files),
            'pngs_com_pixels_iguais_ao_manuscrito':pixel_equal,
            'nota':'Comparação numérica; hashes das figuras podem variar por metadados e versões de fontes.'}
    out=ROOT/'outputs';out.mkdir(exist_ok=True)
    (out/'comparacao_referencia.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(report,indent=2,ensure_ascii=False))

if __name__=='__main__':
    check_inputs()
    mode=os.environ.get('REPRO_CHECK','inputs')
    if mode=='full':check_full()
    elif mode!='inputs':raise ValueError('REPRO_CHECK inválido')
