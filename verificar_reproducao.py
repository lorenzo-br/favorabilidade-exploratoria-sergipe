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
    from pandas.api.types import is_float_dtype

    data = FIG / "dados_derivados"
    frozen = ROOT / "data/base_compilada"
    generated = ROOT / "outputs/base_compilada"
    manifest = json.loads((frozen / "manifesto_base.json").read_text(encoding="utf-8"))
    failures = []
    table_diffs = {}
    oof_report = {}
    # Use round-trip parsing because tiny score differences affect the ranking.
    for record in manifest["arquivos"]:
        name = record["arquivo"]
        a = pd.read_csv(generated / name, float_precision="round_trip")
        b = pd.read_csv(frozen / name, float_precision="round_trip")
        if a.shape != b.shape or list(a) != list(b):
            failures.append(f"{name}: formato divergente")
            continue
        key = "well_id" if "well_id" in a else None
        if key:
            a = a.sort_values(key).reset_index(drop=True)
            b = b.sort_values(key).reset_index(drop=True)
        for col in a:
            if not (is_float_dtype(a[col]) and is_float_dtype(b[col])):
                if not a[col].equals(b[col]):
                    failures.append(f"{name}: valores divergentes em {col}")
                continue
            now, old = a[col].to_numpy(), b[col].to_numpy()
            diff = np.abs(now - old)
            finite = diff[np.isfinite(diff)]
            max_err = float(finite.max()) if finite.size else 0.0
            table_diffs.setdefault(name, {})[col] = max_err
            if not np.allclose(now, old, atol=1e-6, rtol=1e-9, equal_nan=True):
                failures.append(f"{name}: divergência em {col} (erro absoluto máximo {max_err:.8g})")
            if name == "predicoes_oof.csv" and col == "escore_oof_experimento_independente":
                for fold in range(5):
                    err = diff[b["fold"].to_numpy() == fold]
                    oof_report[str(fold)] = {
                        "pocos": int(err.size), "max_diferenca": float(err.max()),
                        "pocos_com_diferenca_maior_que_1e-6": int((err > 1e-6).sum()),
                    }

    current = json.loads((data / "validacao_experimental_metadados.json").read_text(encoding="utf-8"))
    reference = json.loads((REF / "validacao_experimental_metadados.json").read_text(encoding="utf-8"))
    metrics = {}
    for key in ("roc_auc", "average_precision", "prevalence"):
        metrics[key] = {"recalculado": current[key], "referencia": reference[key]}
        if not np.isclose(current[key], reference[key], atol=1e-7, rtol=1e-7):
            failures.append(f"{key}: {current[key]:.9f} vs. {reference[key]:.9f}")

    raster_diffs = {}
    for product in ("favorabilidade", "suporte"):
        for suffix in ("", "_recorte_provisorio"):
            name = f"{product}_independente{suffix}.tif"
            with Image.open(data / name) as a, Image.open(REF / name) as b:
                grid_a, grid_b = np.asarray(a), np.asarray(b)
                if any(a.tag_v2.get(key) != b.tag_v2.get(key) for key in (33550, 33922, 34735, 42113)):
                    failures.append(f"{name}: georreferenciamento ou NoData divergente")
            if grid_a.shape != grid_b.shape or not np.isfinite(grid_a).all():
                failures.append(f"{name}: grade inválida")
                continue
            delta = float(np.max(np.abs(grid_a - grid_b)))
            raster_diffs[name] = delta
            if delta > 1e-5:
                failures.append(f"{name}: diferença máxima {delta:.8g}")

    # Os diagramas conceituais das Figuras 2 e 3 estão no conjunto congelado.
    # As figuras geradas são verificadas em study/verificar_resultados.py.
    report = {
        "resultado": "divergente" if failures else "aprovado",
        "metricas_oof": metrics,
        "erros_oof_por_fold": oof_report,
        "max_diferenca_tabelas": table_diffs,
        "max_diferenca_rasters": raster_diffs,
        "divergencias": failures,
    }
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    path = out / "comparacao_referencia.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Comparação com a referência: {report['resultado']}. Relatório em {path}")
    if failures:
        raise SystemExit("\n".join(failures))


if __name__=='__main__':
    check_inputs()
    mode=os.environ.get('REPRO_CHECK','inputs')
    if mode=='full':check_full()
    elif mode!='inputs':raise ValueError('REPRO_CHECK inválido')
