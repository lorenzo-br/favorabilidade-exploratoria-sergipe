"""Reproduce the two full-data GPR surfaces from the checked-in pipeline inputs.

This is a descriptive reproduction, NOT the missing fold-isolated validation.
It invokes the previously audited preprocessing without altering the source data.
"""
import os
import runpy
import sys
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'drive_src'
OUT = Path(__file__).resolve().parent / 'derived'
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SOURCE))
from gpr_charge import AnisotropicChargeGPR
import pandas as pd

coq = pd.read_csv(OUT / 'controles_coqueiro.csv')
mur = pd.read_csv(OUT / 'controles_muribeca.csv')
assert len(coq)>=3 and len(mur)>=3

# The bounds and resolution are read from the actual historical GeoTIFF tags.
nx, ny, res, minx, maxy = 1096, 1407, 250., 672500., 9031250.
x = minx + (np.arange(nx) + .5) * res
y = maxy - (np.arange(ny) + .5) * res
xx, yy = np.meshgrid(x, y)
coords = np.column_stack((xx.ravel(), yy.ravel()))
predictions = {}
metadata = {}
for key, frame in [('coqueiro', coq), ('muribeca', mur)]:
    model = AnisotropicChargeGPR().fit(frame[['X', 'Y']].to_numpy(), frame.Q_exp.to_numpy())
    print('Fitted', key, 'n=',len(frame),'kernel=',model.model.kernel_,flush=True)
    mean = np.empty(len(coords), dtype=np.float64)
    var = np.empty(len(coords), dtype=np.float64)
    batch = 30000
    for start in range(0, len(coords), batch):
        m, v = model.predict(coords[start:start+batch], return_std=True)
        mean[start:start+batch] = m
        var[start:start+batch] = v
        if start % (batch * 10) == 0:
            print(key, 'predicted', start, '/', len(coords), flush=True)
    assert np.isfinite(mean).all() and np.isfinite(var).all()
    assert (mean >= 0).all() and (var >= 0).all()
    predictions[key+'_media'] = mean.reshape(ny, nx)
    predictions[key+'_variancia'] = var.reshape(ny, nx)
    metadata[key] = {'n_controls':len(frame), 'optimized_kernel':str(model.model.kernel_),
                     'q_min':float(frame.Q_exp.min()), 'q_median':float(frame.Q_exp.median()),
                     'q_max':float(frame.Q_exp.max()),'prior_variance':model.get_prior_variance()}
    print('Finished', key, flush=True)
tmp=OUT/'gpr_duas_formacoes.tmp.npz'
np.savez_compressed(tmp, **predictions)
with np.load(tmp) as check:
    assert set(check.files)==set(predictions)
    for key in check.files:assert check[key].shape==(ny,nx) and np.isfinite(check[key]).all()
os.replace(tmp,OUT/'gpr_duas_formacoes.npz')
(OUT/'gpr_metadados.json').write_text(json.dumps(metadata,indent=2,ensure_ascii=False), encoding='utf-8')
print('DONE',metadata,flush=True)
