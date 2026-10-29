from pathlib import Path
import numpy as np
import pandas as pd
from pyproj import Transformer

EXPLORATORY_CATEGORIES = [
    "PIONEIRO",
    "ESTRATIGRÁFICO",
    "ESTRATIGRAFICO",
    "EXTENSÃO",
    "EXTENSAO",
    "PIONEIRO ADJACENTE"
]

POSITIVE_RECLASSES = [
    "PRODUTOR COMERCIAL DE PETRÓLEO",
    "PRODUTOR COMERCIAL DE PETROLEO",
    "DESCOBRIDOR DE CAMPO COM PETRÓLEO",
    "DESCOBRIDOR DE CAMPO COM PETROLEO",
    "DESCOBRIDOR DE CAMPO COM GÁS NATURAL",
    "DESCOBRIDOR DE CAMPO COM GAS NATURAL",
    "DESCOBRIDOR DE CAMPO COM PETRÓLEO E GÁS NATURAL",
    "DESCOBRIDOR DE NOVA JAZIDA PETRÓLEO",
    "DESCOBRIDOR DE NOVA JAZIDA PETRÓLEO E GÁS NATURAL",
    "DESCOBRIDOR DE NOVA JAZIDA PETROLEO E GAS NATURAL",
]

NEGATIVE_RECLASSES = [
    "SECO SEM INDÍCIOS",
    "SECO SEM INDICIOS"
]

def curate_anp_wells(df_or_path: pd.DataFrame | Path | str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filters ANP table to onshore exploratory wildcats, splits into calibrated binary set and intermediate holdout set."""
    if isinstance(df_or_path, (str, Path)):
        df = pd.read_csv(df_or_path, sep=";", encoding="latin1", low_memory=False)
    else:
        df = df_or_path.copy()

    bacia_mask = df["BACIA"].fillna("").astype(str).str.upper().str.contains("SERGIPE")
    terra_mask = df["TERRA_MAR"].fillna("").astype(str).str.strip().str.upper() == "T"
    cat_mask = df["CATEGORIA"].fillna("").astype(str).str.strip().str.upper().isin(EXPLORATORY_CATEGORIES)

    sub = df[bacia_mask & terra_mask & cat_mask].copy()

    transformer = Transformer.from_crs("EPSG:4674", "EPSG:31984", always_xy=True)
    lons = pd.to_numeric(sub["LONGITUDE_BASE_DD"].astype(str).str.replace(",", "."), errors="coerce").values
    lats = pd.to_numeric(sub["LATITUDE_BASE_DD"].astype(str).str.replace(",", "."), errors="coerce").values
    xs, ys = transformer.transform(lons, lats)
    sub["X_UTM"] = xs
    sub["Y_UTM"] = ys
    valid_coords = np.isfinite(sub["X_UTM"]) & np.isfinite(sub["Y_UTM"])
    sub = sub[valid_coords].copy()

    reclass = sub["RECLASSIFICACAO"].fillna("").astype(str).str.strip().str.upper()
    pos_mask = reclass.isin([p.upper() for p in POSITIVE_RECLASSES])
    neg_mask = reclass.isin([n.upper() for n in NEGATIVE_RECLASSES])
    holdout_mask = reclass.str.contains("SECO COM IND")

    calibrated = sub[pos_mask | neg_mask].copy()
    calibrated["Target"] = np.where(pos_mask.loc[calibrated.index], 1, 0)

    holdout = sub[holdout_mask].copy()
    holdout["Target"] = -1

    return calibrated, holdout

def decluster_wells_deterministic(df: pd.DataFrame, cell_size_m: float = 1000.0) -> pd.DataFrame:
    """Deterministically de-clusters wells within regular spatial grid cells."""
    df_work = df.copy()
    df_work["cell_x"] = np.floor(df_work["X_UTM"] / cell_size_m).astype(int)
    df_work["cell_y"] = np.floor(df_work["Y_UTM"] / cell_size_m).astype(int)

    prof_col = df_work["PROFUNDIDADE_MEDIDA_M"] if "PROFUNDIDADE_MEDIDA_M" in df_work.columns else 0.0
    df_work["PROF_NUM"] = pd.to_numeric(prof_col.astype(str).str.replace(",", "."), errors="coerce").fillna(0.0)

    sort_cols = ["cell_x", "cell_y", "PROF_NUM"]
    sort_asc = [True, True, False]
    temp_cols = ["cell_x", "cell_y", "PROF_NUM"]

    if "CONCLUSAO" in df_work.columns:
        df_work["DT_CONCLUSAO"] = pd.to_datetime(df_work["CONCLUSAO"], dayfirst=True, errors="coerce")
        sort_cols.append("DT_CONCLUSAO")
        sort_asc.append(True)
        temp_cols.append("DT_CONCLUSAO")

    if "POCO" in df_work.columns:
        sort_cols.append("POCO")
        sort_asc.append(True)

    df_sorted = df_work.sort_values(
        by=sort_cols,
        ascending=sort_asc
    )
    return df_sorted.drop_duplicates(subset=["cell_x", "cell_y"]).drop(columns=temp_cols)

def compute_exploration_ipw(training_coords: np.ndarray, bandwidth_m: float = 8000.0) -> np.ndarray:
    """Computes Inverse Probability Weighting (IPW) using fold-isolated 2D KDE."""
    coords = np.asarray(training_coords)
    if len(coords) < 3:
        return np.ones(len(coords))

    diff = coords[:, None, :] - coords[None, :, :]
    dist_sq = np.sum(diff**2, axis=-1)
    density = np.mean(np.exp(-0.5 * dist_sq / (bandwidth_m**2)) / (2.0 * np.pi * bandwidth_m**2), axis=1)
    max_d = np.max(density)
    epsilon = 0.05 * max_d if max_d > 0 else 1e-12

    weights = 1.0 / (density + epsilon)
    sum_w = np.sum(weights)
    if sum_w > 0:
        normalized = weights * (len(coords) / sum_w)
    else:
        normalized = np.ones(len(coords))
    return normalized
