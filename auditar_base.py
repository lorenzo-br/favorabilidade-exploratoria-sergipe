"""Reconstroi e confere a populacao de pocos do experimento independente.

O CSV historico permanece a entrada de referencia para reproduzir as
coordenadas originais. Esta auditoria verifica, a partir do cadastro ANP,
identidade, classes e posicoes com tolerancia submilimetrica.
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "study" / "drive_src"
FIG = ROOT / "study" / "independent_figures"
sys.path[:0] = [str(SRC), str(FIG)]
from geodesia import utm24s
from stage1_charge import normalize_well_name


def constantes_wells():
    # Evita importar pyproj: somente as listas literais do codigo original.
    tree = ast.parse((SRC / "wells.py").read_text(encoding="utf-8"))
    names = {"EXPLORATORY_CATEGORIES", "POSITIVE_RECLASSES", "NEGATIVE_RECLASSES"}
    constants = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            key = getattr(node.targets[0], "id", "")
            if key in names:
                constants[key] = ast.literal_eval(node.value)
    if constants.keys() != names:
        raise ValueError("Listas de classes originais não encontradas")
    return constants


def selecionar():
    c = constantes_wells()
    raw = pd.read_csv(FIG / "raw" / "wells.csv", sep=";", encoding="latin1", low_memory=False)
    text = lambda s: s.fillna("").astype(str).str.strip().str.upper()
    mask = (
        text(raw.BACIA).str.contains("SERGIPE")
        & text(raw.TERRA_MAR).eq("T")
        & text(raw.CATEGORIA).isin(c["EXPLORATORY_CATEGORIES"])
    )
    frame = raw.loc[mask].copy()
    lon = pd.to_numeric(frame.LONGITUDE_BASE_DD.astype(str).str.replace(",", "."), errors="coerce")
    lat = pd.to_numeric(frame.LATITUDE_BASE_DD.astype(str).str.replace(",", "."), errors="coerce")
    frame["x_recalculado"], frame["y_recalculado"] = utm24s(lon, lat)
    frame = frame[np.isfinite(frame.x_recalculado) & np.isfinite(frame.y_recalculado)].copy()
    classification = text(frame.RECLASSIFICACAO)
    positive = classification.isin(c["POSITIVE_RECLASSES"])
    negative = classification.isin(c["NEGATIVE_RECLASSES"])
    frame = frame.loc[positive | negative].copy()
    frame["target_recalculado"] = positive.loc[frame.index].astype(int)
    n_eligible = len(frame)
    frame["cell_x"] = np.floor(frame.x_recalculado / 1000).astype(int)
    frame["cell_y"] = np.floor(frame.y_recalculado / 1000).astype(int)
    frame["prof"] = pd.to_numeric(frame.PROFUNDIDADE_MEDIDA_M.astype(str).str.replace(",", "."), errors="coerce").fillna(0)
    frame["conclusao"] = pd.to_datetime(frame.CONCLUSAO, dayfirst=True, errors="coerce")
    frame = frame.sort_values(["cell_x", "cell_y", "prof", "conclusao", "POCO"], ascending=[True, True, False, True, True])
    frame = frame.drop_duplicates(["cell_x", "cell_y"]).copy()
    frame["chave"] = frame.POCO.map(normalize_well_name)
    if frame.chave.duplicated().any():
        raise ValueError("Identificadores normalizados duplicados na base recalculada")
    return frame, len(raw), n_eligible


def main():
    frame, n_raw, n_eligible = selecionar()
    all_frozen = pd.read_csv(FIG / "raw" / "fault_well_metrics.csv")
    all_frozen["chave"] = all_frozen.well_id.map(normalize_well_name)
    raw=pd.read_csv(FIG / "raw" / "wells.csv", sep=";", encoding="latin1", low_memory=False)
    raw["chave"]=raw.POCO.map(normalize_well_name)
    raw=raw[raw.chave.isin(all_frozen.chave)].copy()
    if raw.chave.duplicated().any() or all_frozen.chave.duplicated().any():
        raise ValueError("Cadastro ou referência com identificadores ambíguos")
    comparison=all_frozen.merge(raw, on="chave", how="left", validate="one_to_one", indicator=True,
                                suffixes=("_referencia","_cadastro"))
    if (comparison._merge!="both").any() or len(comparison)!=315:
        raise ValueError("Tabela histórica contém poços sem correspondência no cadastro")
    lo=pd.to_numeric(comparison.LONGITUDE_BASE_DD_cadastro.astype(str).str.replace(",", "."),errors="coerce")
    la=pd.to_numeric(comparison.LATITUDE_BASE_DD_cadastro.astype(str).str.replace(",", "."),errors="coerce")
    rx,ry=utm24s(lo,la)
    all_errors=np.hypot(rx-comparison.x_utm,ry-comparison.y_utm)
    c=constantes_wells()
    classes=comparison.RECLASSIFICACAO_cadastro.fillna("").astype(str).str.strip().str.upper()
    expected=np.where(classes.isin(c["POSITIVE_RECLASSES"]),1,
               np.where(classes.isin(c["NEGATIVE_RECLASSES"]),0,
               np.where(classes.str.contains("SECO COM IND"),-1,999)))
    if not np.isfinite(all_errors).all() or all_errors.max()>0.001 or not np.array_equal(expected,comparison.Target.to_numpy()):
        raise ValueError("Rótulos ou coordenadas da tabela histórica divergem do cadastro")
    frozen = all_frozen[all_frozen.population.isin(["barren_dry", "discoveries"])].copy()
    frozen["chave"] = frozen.well_id.map(normalize_well_name)
    if frozen.chave.duplicated().any():
        raise ValueError("Identificadores normalizados duplicados na referência")
    joined = frame.merge(frozen, on="chave", how="outer", indicator=True, validate="one_to_one")
    if (joined._merge != "both").any():
        raise ValueError("A seleção dos poços diverge da base de referência")
    error = np.hypot(joined.x_recalculado - joined.x_utm, joined.y_recalculado - joined.y_utm)
    if not (joined.target_recalculado == joined.Target).all() or error.max() > 0.001:
        raise ValueError("Classes ou coordenadas divergem da referência")
    if len(joined) != 246 or int(joined.Target.sum()) != 39:
        raise ValueError("A composição não corresponde à população do manuscrito")
    out = ROOT / "outputs" / "auditoria"
    out.mkdir(parents=True, exist_ok=True)
    cols = ["POCO", "well_id", "chave", "Target", "cell_x", "cell_y", "prof", "conclusao", "x_recalculado", "y_recalculado", "x_utm", "y_utm"]
    joined[cols].to_csv(out / "pocos_recalculados_e_referencia.csv", index=False)
    report = {"cadastro_linhas": n_raw, "pocos_elegiveis_pre_desagrupamento": n_eligible,
              "linhas_tabela_historica_conferidas":len(comparison),
              "pocos_com_indicios_historicos":int((comparison.Target==-1).sum()),
              "deslocamento_maximo_tabela_historica_m":float(all_errors.max()),
              "pocos_selecionados": len(joined), "descobertas": int(joined.Target.sum()),
              "secos_sem_indicios": int((joined.Target == 0).sum()),
              "identificadores_concordantes": len(joined),
              "deslocamento_maximo_m": float(error.max()),
              "tolerancia_m": 0.001,
              "coordenadas_em_uso": "tabela de referência histórica; projeção independente usada somente nesta auditoria"}
    (out / "auditoria_pocos.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
