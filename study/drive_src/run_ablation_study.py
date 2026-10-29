"""Executes controlled component ablation study (E1-E4) on the Sergipe Basin dataset
under identical spatial folds and Random Forest classifier, persisting ablation_study_results.json.
"""
import sys
import json
from pathlib import Path

# Ensure src is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd
from pyproj import Transformer
import rasterio
from rasterio.features import rasterize
from rasterio.warp import reproject, Resampling
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.interpolate import griddata

from sergipe_hpm.config import HPMConfig
from sergipe_hpm.migration import reproject_faults_sad69_to_sirgas
from sergipe_hpm.stage1_charge import (
    assign_stratigraphic_units,
    integrate_well_spi,
    load_formation_thickness_table,
    normalize_well_name,
    parse_dms_coordinate,
)
from sergipe_hpm.wells import curate_anp_wells, decluster_wells_deterministic
from sergipe_hpm.spatial_cv import run_ablation_cv


def main():
    config = HPMConfig()
    config.outputs_dir.mkdir(parents=True, exist_ok=True)
    print("=== EXECUTANDO ESTUDO DE ABLAÇÃO CONTROLADA (E1 A E4) ===")

    # 1. Faults e grids estruturais
    fault_shp = config.data_raw_dir / "falha_embasamento2.shp"
    gdf_faults = reproject_faults_sad69_to_sirgas(fault_shp, target_crs=config.target_crs)
    minx, miny, maxx, maxy = gdf_faults.total_bounds
    res = float(config.grid_resolution_m)
    minx = np.floor(minx / res) * res; maxx = np.ceil(maxx / res) * res
    miny = np.floor(miny / res) * res; maxy = np.ceil(maxy / res) * res
    bounds = (minx, miny, maxx, maxy)

    nx = int(round((maxx - minx) / res))
    ny = int(round((maxy - miny) / res))
    transform = rasterio.transform.from_origin(minx, maxy, res, res)
    shapes = [(geom, 1) for geom in gdf_faults.geometry if geom is not None and not geom.is_empty]
    fault_burned = rasterize(shapes, out_shape=(ny, nx), transform=transform, fill=0, default_value=1)
    dist_fault_m = distance_transform_edt(fault_burned == 0) * res
    fault_density_m = gaussian_filter(fault_burned.astype(float), sigma=8.0)

    # Isopach
    grid_x = minx + (np.arange(nx) + 0.5) * res
    grid_y = maxy - (np.arange(ny) + 0.5) * res
    xx, yy = np.meshgrid(grid_x, grid_y)
    isopach_txt = config.data_raw_dir / "HSEAL_ISOPACA_SEDIMENTOS_Time_GEOG.txt"
    isopach_df = pd.read_csv(isopach_txt, sep=r"\s+", header=None, names=["Lon", "Lat", "Time_ms"], decimal=",")
    for col in ["Lon", "Lat", "Time_ms"]:
        if isopach_df[col].dtype == object:
            isopach_df[col] = isopach_df[col].astype(str).str.replace(",", ".").astype(float)
    tr = Transformer.from_crs("EPSG:4674", "EPSG:31984", always_xy=True)
    iso_x, iso_y = tr.transform(isopach_df["Lon"].values, isopach_df["Lat"].values)
    depth_m = isopach_df["Time_ms"].values * 1.25
    isopach_flat = griddata((iso_x, iso_y), depth_m, (xx.ravel(), yy.ravel()), method="nearest")
    isopach_grid = isopach_flat.reshape((ny, nx))

    # Basement
    basement_dir = config.data_raw_dir / "emba_sismic"
    basement_raw = np.full((ny, nx), np.nan, dtype=np.float32)
    with rasterio.open(str(basement_dir)) as b_src:
        reproject(
            source=rasterio.band(b_src, 1),
            destination=basement_raw,
            src_transform=b_src.transform,
            src_crs=b_src.crs or "EPSG:4618",
            src_nodata=b_src.nodata,
            dst_transform=transform,
            dst_crs="EPSG:31984",
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
    depth_grid = np.abs(basement_raw)
    invalid_b = np.isnan(depth_grid)
    if np.any(invalid_b):
        indices_b = distance_transform_edt(invalid_b, return_distances=False, return_indices=True)
        basement_grid = depth_grid[tuple(indices_b)]
    else:
        basement_grid = depth_grid

    structural_grids = [dist_fault_m, fault_density_m, isopach_grid, basement_grid]

    # 2. Geoquímica
    bloco_df = pd.read_excel(config.bloco_map_xlsx, sheet_name="Planilha2")
    bloco_df["Norm_Poco"] = [normalize_well_name(p) for p in bloco_df["Poço"]]
    bloco_df["LATITUDE"] = [parse_dms_coordinate(c) for c in bloco_df["Coordenadas LATITUDE"]]
    bloco_df["LONGITUDE"] = [parse_dms_coordinate(c) for c in bloco_df["Coordenadas LONGITUDE"]]
    raw_x = pd.to_numeric(bloco_df["X"], errors="coerce")
    raw_y = pd.to_numeric(bloco_df["Y"], errors="coerce")
    is_swapped = (raw_x > 1_000_000).fillna(False)
    bloco_df["X"] = np.where(is_swapped, raw_y, raw_x)
    bloco_df["Y"] = np.where(is_swapped, raw_x, raw_y)

    gq_dfs = []
    for i in ["I", "II", "III", "IV"]:
        gdf = pd.read_excel(config.data_raw_dir / f"GQ1_Bacia_Segipe_COTP_{i}.xlsx", sheet_name="Análise Geoquímica", skiprows=4)
        gdf["Norm_Poco"] = [normalize_well_name(p) for p in gdf["Nome Poço ANP"]]
        col_s1 = next((c for c in gdf.columns if str(c).startswith("S1")), "S1-Hidrocarbonetos livres (mg HC/g rocha)")
        col_s2 = next((c for c in gdf.columns if str(c).startswith("S2")), "S2-Hidrocarbonetos liberados (mg HC/g rocha)")
        col_tmax = next((c for c in gdf.columns if "temperatura" in str(c).lower()), "Temperatura máxima (oC)")
        col_topo = next((c for c in gdf.columns if "topo" in str(c).lower() and "amostra" in str(c).lower()), "Topo Amostra registrada (metros)")
        col_base = next((c for c in gdf.columns if "base" in str(c).lower() and "amostra" in str(c).lower()), "Base Amostra registrada (metros)")
        gdf["S1"] = pd.to_numeric(gdf.get(col_s1, np.nan), errors="coerce")
        gdf["S2"] = pd.to_numeric(gdf.get(col_s2, np.nan), errors="coerce")
        gdf["Tmax"] = pd.to_numeric(gdf.get(col_tmax, np.nan), errors="coerce")
        gdf["Topo"] = pd.to_numeric(gdf.get(col_topo, np.nan), errors="coerce")
        gdf["Base"] = pd.to_numeric(gdf.get(col_base, np.nan), errors="coerce").fillna(gdf["Topo"] + 10.0)
        gq_dfs.append(gdf)

    gq_combined = pd.concat(gq_dfs, ignore_index=True)
    coord_lookup = bloco_df.drop_duplicates(subset=["Norm_Poco"]).set_index("Norm_Poco")[
        ["X", "Y", "Coordenadas LATITUDE", "Coordenadas LONGITUDE", "LATITUDE", "LONGITUDE", "Topo (m)", "Base(m)"]
    ]
    unified_geoq_df = gq_combined.join(coord_lookup, on="Norm_Poco", rsuffix="_bloco")
    unified_geoq_df["Poco"] = unified_geoq_df["Norm_Poco"]
    unified_geoq_df["X"] = pd.to_numeric(unified_geoq_df["X"], errors="coerce")
    unified_geoq_df["Y"] = pd.to_numeric(unified_geoq_df["Y"], errors="coerce")
    unified_geoq_df["Topo_Formacao"] = unified_geoq_df["Topo (m)"]
    unified_geoq_df["Base_Formacao"] = unified_geoq_df["Base(m)"]
    unified_geoq_df = unified_geoq_df.dropna(subset=["X", "Y"])

    bloco_samples = bloco_df.copy()
    bloco_samples["Poco"] = bloco_samples["Norm_Poco"]
    bloco_samples["S1"] = pd.to_numeric(bloco_samples.get("S1-Hidrocarbonetos livres (mg HC/g rocha)", np.nan), errors="coerce")
    bloco_samples["S2"] = pd.to_numeric(bloco_samples.get("S2-Hidrocarbonetos liberados (mg HC/g rocha)", np.nan), errors="coerce")
    bloco_samples["Tmax"] = pd.to_numeric(bloco_samples.get("Temperatura máxima (oC)", np.nan), errors="coerce")
    bloco_samples["Topo"] = pd.to_numeric(bloco_samples.get("Topo Amostra registrada (metros)", np.nan), errors="coerce")
    bloco_samples["Base"] = pd.to_numeric(bloco_samples.get("Base Amostra registrada (metros)", np.nan), errors="coerce").fillna(bloco_samples["Topo"] + 10.0)
    full_geoq = pd.concat([unified_geoq_df, bloco_samples.dropna(subset=["X", "Y"])], ignore_index=True)
    form_tables = {}
    for form_name, fn, key in [
        ("Coqueiro Seco", "Fm CoqueiroSeco_tudo.xls", "coqueiro"),
        ("Muribeca", "Fm Muribeca_tudo.xls", "muri")
    ]:
        tp = config.data_raw_dir / fn
        if tp.exists():
            ft = load_formation_thickness_table(tp)
            if "Topo_m" not in ft.columns or "Base_m" not in ft.columns:
                b_sub = bloco_df[bloco_df["Formação Geologica"].fillna("").str.lower().str.contains(key)].dropna(
                    subset=["LATITUDE", "LONGITUDE", "Topo (m)", "Base(m)"]
                )
                if not b_sub.empty:
                    ft = pd.DataFrame({
                        "LATITUDE": b_sub["LATITUDE"],
                        "LONGITUDE": b_sub["LONGITUDE"],
                        "Topo_m": pd.to_numeric(b_sub["Topo (m)"], errors="coerce"),
                        "Base_m": pd.to_numeric(b_sub["Base(m)"], errors="coerce"),
                        "ESPESSURA": pd.to_numeric(b_sub["Espessura (m)"], errors="coerce").fillna(100.0),
                    })
            form_tables[form_name] = ft

    geoq_assigned = assign_stratigraphic_units(full_geoq, form_tables)
    coqueiro_spi = integrate_well_spi(geoq_assigned, formation="Coqueiro Seco")
    muribeca_spi = integrate_well_spi(geoq_assigned, formation="Muribeca")
    combined_spi = pd.concat([coqueiro_spi, muribeca_spi]).groupby("Poco").agg(
        X=("X", "first"), Y=("Y", "first"), SPI_total=("SPI_total", "sum"), Q_exp=("Q_exp", "sum")
    ).reset_index()

    # 3. Poços
    anp_df, holdout_df = curate_anp_wells(config.anp_wells_csv)
    wells_declustered = decluster_wells_deterministic(anp_df, cell_size_m=config.decluster_distance_m)

    # 4. Rodar ablação
    print("Executando validação cruzada espacial em blocos de 15 km para E1, E2, E3, E4...")
    ablation_res = run_ablation_cv(
        wells_declustered, combined_spi, structural_grids, bounds,
        block_size_m=config.block_size_m, n_splits=5
    )

    summary = {
        k: {
            "roc_auc": float(v["roc_auc"]),
            "pr_auc": float(v["pr_auc"]),
        }
        for k, v in ablation_res.items()
    }
    print("Resultados da Ablação Controlada:")
    for k, v in summary.items():
        print(f"  {k:20s}: ROC-AUC = {v['roc_auc']:.4f} | PR-AUC = {v['pr_auc']:.4f}")

    out_file = config.outputs_dir / "ablation_study_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Salvo em: {out_file}")


if __name__ == "__main__":
    main()
