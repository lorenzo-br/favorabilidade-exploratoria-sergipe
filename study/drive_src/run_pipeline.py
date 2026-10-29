"""Master Execution Pipeline for Sergipe Hydrocarbon Prospectivity Mapping."""
import re
import sys
from pathlib import Path

# Ensure src package is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pyproj import Transformer
import rasterio
from rasterio.features import rasterize
from rasterio.warp import reproject, Resampling
from scipy.ndimage import distance_transform_edt, gaussian_filter
from scipy.interpolate import griddata
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_curve, roc_auc_score
import shap

from sergipe_hpm.config import HPMConfig
from sergipe_hpm.extractor import extract_all_manifest_layers
from sergipe_hpm.stage1_charge import (
    assign_stratigraphic_units,
    integrate_well_spi,
    load_formation_thickness_table,
    normalize_well_name,
    parse_dms_coordinate,
)
from sergipe_hpm.gpr_charge import AnisotropicChargeGPR
from sergipe_hpm.migration import (
    reproject_faults_sad69_to_sirgas,
    compute_fault_conductance,
    compute_charge_accessibility_dijkstra,
)
from sergipe_hpm.wells import (
    curate_anp_wells,
    decluster_wells_deterministic,
    compute_exploration_ipw,
)
from sergipe_hpm.spatial_cv import (
    SpatialBlockCV,
    run_fold_isolated_cv,
    sample_covariates_at_points,
)
from sergipe_hpm.model import train_evaluate_all_benchmarks, compute_confidence_mask
from sergipe_hpm.evaluation import compute_cumulative_success_rate, save_geotiff_raster


def main():
    config = HPMConfig()
    config.data_processed_dir.mkdir(parents=True, exist_ok=True)
    config.outputs_dir.mkdir(parents=True, exist_ok=True)
    print("=== STARTING SERGIPE HPM PIPELINE ===")

    # 1. Extract manifest
    print("1. Verifying and extracting all 28 manifest layers from archive...")
    manifest_map = extract_all_manifest_layers(config)
    print(f"Extracted {len(manifest_map)} files into {config.data_raw_dir}")

    # 2. Curate Wells
    print("2. Curating and de-clustering ANP exploratory wildcat wells...")
    anp_df, holdout_df = curate_anp_wells(config.anp_wells_csv)
    wells_declustered = decluster_wells_deterministic(anp_df, cell_size_m=config.decluster_distance_m)
    print(f"Curated {len(wells_declustered)} de-clustered exploratory wells ({len(holdout_df)} held out for intermediate testing).")

    # 3. Load Geochemistry and calculate Stage 1 SPI for both source rocks separately
    print("3. Ingesting Rock-Eval logs and computing Stratigraphic SPI (Coqueiro Seco & Muribeca)...")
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
        gq_file = config.data_raw_dir / f"GQ1_Bacia_Segipe_COTP_{i}.xlsx"
        if not gq_file.exists():
            raise FileNotFoundError(f"Missing required GQ1 geochemical workbook: {gq_file}")

        gdf = pd.read_excel(gq_file, sheet_name="Análise Geoquímica", skiprows=4)
        gdf["Poço"] = gdf["Nome Poço ANP"]
        gdf["Norm_Poco"] = [normalize_well_name(p) for p in gdf["Poço"]]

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

    # Include measured cuttings logs from bloco_df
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

    # 4. GPR Spatial Charge Mapping - Separate for both formations per spec §5/6
    print("4. Fitting Anisotropic GPR Charge Models for Coqueiro Seco and Muribeca...")
    gpr_coqueiro = AnisotropicChargeGPR()
    coords_ctrl_coq = coqueiro_spi[["X", "Y"]].values
    gpr_coqueiro.fit(coords_ctrl_coq, coqueiro_spi["Q_exp"].values)

    gpr_muribeca = AnisotropicChargeGPR()
    coords_ctrl_muri = muribeca_spi[["X", "Y"]].values
    gpr_muribeca.fit(coords_ctrl_muri, muribeca_spi["Q_exp"].values)

    combined_spi = pd.concat([coqueiro_spi, muribeca_spi]).groupby("Poco").agg(
        X=("X", "first"),
        Y=("Y", "first"),
        SPI_total=("SPI_total", "sum"),
        Q_exp=("Q_exp", "sum"),
    ).reset_index()
    coords_ctrl = combined_spi[["X", "Y"]].values
    print(f"Charge control wells: Coqueiro Seco={len(coqueiro_spi)}, Muribeca={len(muribeca_spi)}, Combined={len(combined_spi)}")

    # 5. Faults and Regional Domain Bounds
    print("5. Reprojecting fault network and computing regional spatial domain...")
    fault_shp = config.data_raw_dir / "falha_embasamento2.shp"
    gdf_faults = reproject_faults_sad69_to_sirgas(fault_shp, target_crs=config.target_crs)
    print(f"Reprojected {len(gdf_faults)} fault lines to {config.target_crs}.")

    minx, miny, maxx, maxy = gdf_faults.total_bounds
    res = float(config.grid_resolution_m)
    minx = np.floor(minx / res) * res
    maxx = np.ceil(maxx / res) * res
    miny = np.floor(miny / res) * res
    maxy = np.ceil(maxy / res) * res
    bounds = (minx, miny, maxx, maxy)

    nx = int(round((maxx - minx) / res))
    ny = int(round((maxy - miny) / res))

    grid_x = minx + (np.arange(nx) + 0.5) * res
    grid_y = maxy - (np.arange(ny) + 0.5) * res
    xx, yy = np.meshgrid(grid_x, grid_y)
    grid_coords = np.column_stack([xx.ravel(), yy.ravel()])

    coq_charge_flat, coq_var_flat = gpr_coqueiro.predict(grid_coords)
    muri_charge_flat, muri_var_flat = gpr_muribeca.predict(grid_coords)

    charge_grid = (coq_charge_flat + muri_charge_flat).reshape((ny, nx))
    total_charge_var_grid = coq_var_flat + muri_var_flat

    transform = rasterio.transform.from_origin(minx, maxy, res, res)
    shapes = [(geom, 1) for geom in gdf_faults.geometry if geom is not None and not geom.is_empty]
    fault_burned = rasterize(shapes, out_shape=(ny, nx), transform=transform, fill=0, default_value=1)

    dist_fault_cells = distance_transform_edt(fault_burned == 0)
    dist_fault_m = dist_fault_cells * res
    fault_density_m = gaussian_filter(fault_burned.astype(float), sigma=8.0)
    conductance_grid = compute_fault_conductance(dist_fault_m)

    access_grid = compute_charge_accessibility_dijkstra(
        charge_grid, conductance_grid, d0_m=config.migration_e_folding_m, res_m=res
    )

    # Ingest and interpolate real spatially varying Isopach surface with TWT to depth conversion
    # Vp ≈ 2500 m/s -> Z_m = (2500 * t_ms) / 2000 = 1.25 * t_ms
    isopach_txt = config.data_raw_dir / "HSEAL_ISOPACA_SEDIMENTOS_Time_GEOG.txt"
    if isopach_txt.exists():
        isopach_df = pd.read_csv(isopach_txt, sep=r"\s+", header=None, names=["Lon", "Lat", "Time_ms"], decimal=",")
        for col in ["Lon", "Lat", "Time_ms"]:
            if isopach_df[col].dtype == object:
                isopach_df[col] = isopach_df[col].astype(str).str.replace(",", ".").astype(float)
        tr = Transformer.from_crs("EPSG:4674", "EPSG:31984", always_xy=True)
        iso_x, iso_y = tr.transform(isopach_df["Lon"].values, isopach_df["Lat"].values)
        depth_m = isopach_df["Time_ms"].values * 1.25
        isopach_flat = griddata((iso_x, iso_y), depth_m, (xx.ravel(), yy.ravel()), method="nearest")
        isopach_grid = isopach_flat.reshape((ny, nx))
    else:
        raise FileNotFoundError(f"Missing required isopach layer: {isopach_txt}")

    # Read and warp real acoustic basement raster (D5) to exact target grid handling NoData cleanly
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
    covariates = [access_grid, dist_fault_m, fault_density_m, isopach_grid, basement_grid]

    # Calculate real measured well-average TOC policy:
    # Only wells with measured geochemical records have TOC values; others are evaluated on their own features
    toc_col = "COT-Teor de carbono orgânico total (%)"
    well_toc_map = full_geoq.groupby("Norm_Poco")[toc_col].mean().to_dict() if toc_col in full_geoq.columns else {}
    norm_wells_names = [normalize_well_name(w) for w in wells_declustered["POCO"]]
    well_avg_toc = np.array([well_toc_map.get(nw, np.nan) for nw in norm_wells_names])

    print("6. Executing strict fold-isolated Spatial Block Cross-Validation across all benchmarks...")
    benchmark_results = run_fold_isolated_cv(
        wells_declustered, combined_spi, structural_grids, bounds,
        well_avg_toc=well_avg_toc, block_size_m=config.block_size_m, n_splits=5
    )
    print("Fold-Isolated Benchmark Results:", {k: {m: v for m, v in val.items() if m not in ['y_true', 'y_pred']} for k, val in benchmark_results.items()})

    coords_wells = wells_declustered[["X_UTM", "Y_UTM"]].values
    X_wells = sample_covariates_at_points(covariates, bounds, coords_wells)
    y_wells = wells_declustered["Target"].values
    weights = compute_exploration_ipw(coords_wells)

    # Evaluate Leave-Field-Out validation explicitly with isolated weights
    lfo_mask = wells_declustered["CAMPO"].fillna("").str.upper().isin(["CARMÓPOLIS", "SIRIRIZINHO", "RIACHUELO"]).values
    if np.any(lfo_mask) and np.any(~lfo_mask):
        weights_lfo = compute_exploration_ipw(coords_wells[~lfo_mask])
        clf_lfo = RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42)
        clf_lfo.fit(X_wells[~lfo_mask], y_wells[~lfo_mask], sample_weight=weights_lfo)
        lfo_prob = clf_lfo.predict_proba(X_wells[lfo_mask])[:, 1]
        if len(np.unique(y_wells[lfo_mask])) > 1:
            lfo_auc = float(roc_auc_score(y_wells[lfo_mask], lfo_prob))
            print(f"Leave-Field-Out Validation (Carmópolis/Siririzinho/Riachuelo blind holdout) AUC: {lfo_auc:.2f}")

    # Fit final production model on full-data features to produce basin-wide maps
    final_clf = RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42)
    final_clf.fit(X_wells, y_wells, sample_weight=weights)

    # Score intermediate holdout wells
    if not holdout_df.empty:
        coords_holdout = holdout_df[["X_UTM", "Y_UTM"]].values
        X_holdout = sample_covariates_at_points(covariates, bounds, coords_holdout)
        holdout_probs = final_clf.predict_proba(X_holdout)[:, 1]
        dry_probs = final_clf.predict_proba(X_wells[y_wells == 0])[:, 1]
        disco_probs = final_clf.predict_proba(X_wells[y_wells == 1])[:, 1]
        print(f"Holdout Validation: Mean favorability SECO COM INDÍCIOS = {np.mean(holdout_probs):.3f} vs Dry = {np.mean(dry_probs):.3f} vs Discoveries = {np.mean(disco_probs):.3f}")

    X_all_grid = np.column_stack([g.ravel() for g in covariates])
    favorability_flat = final_clf.predict_proba(X_all_grid)[:, 1]
    favorability_map = favorability_flat.reshape((ny, nx))

    sigma2_prior = gpr_coqueiro.get_prior_variance() + gpr_muribeca.get_prior_variance()
    conf_flat = compute_confidence_mask(total_charge_var_grid, sigma2_prior, coords_ctrl, grid_coords)
    confidence_map = conf_flat.reshape((ny, nx))

    # Export raster GeoTIFFs (continuous, thresholded confidence mask, and clipped core)
    save_geotiff_raster(favorability_map, minx, maxy, res, config.outputs_dir / "favorability_map.tif")
    save_geotiff_raster(confidence_map, minx, maxy, res, config.outputs_dir / "confidence_mask.tif")
    confidence_flag_grid = (confidence_map < config.confidence_threshold).astype(np.uint8)
    save_geotiff_raster(confidence_flag_grid, minx, maxy, res, config.outputs_dir / "confidence_flag_frontier.tif")
    fav_masked = np.where(confidence_map >= config.confidence_threshold, favorability_map, np.nan).astype(np.float32)
    save_geotiff_raster(fav_masked, minx, maxy, res, config.outputs_dir / "favorability_map_masked.tif", nodata=np.nan)

    # Figure 1: Favorability Map (Full vs Masked Core) with UTM km axes
    extent_km = [minx / 1000.0, maxx / 1000.0, miny / 1000.0, maxy / 1000.0]
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    im0 = axes[0].imshow(favorability_map, cmap="viridis", vmin=0, vmax=1, extent=extent_km, origin="upper")
    axes[0].set_title("A. Mapa Regional Contínuo de Favorabilidade\n(Domínio Integral do Grid de 250 m)", fontsize=11, fontweight="bold")
    plt.colorbar(im0, ax=axes[0], label="Probabilidade de Favorabilidade")
    axes[0].set_xlabel("Este UTM (km)", fontweight="bold")
    axes[0].set_ylabel("Norte UTM (km)", fontweight="bold")
    axes[0].grid(True, linestyle="--", alpha=0.3)

    axes[1].set_facecolor("#e2e8f0")
    im1 = axes[1].imshow(fav_masked, cmap="viridis", vmin=0, vmax=1, extent=extent_km, origin="upper")
    axes[1].set_title("B. Mapa Recortado pela Máscara de Confiança\n(NaN em Áreas de Fronteira Sem Controle Analítico)", fontsize=11, fontweight="bold")
    plt.colorbar(im1, ax=axes[1], label="Probabilidade de Favorabilidade")
    axes[1].set_xlabel("Este UTM (km)", fontweight="bold")
    axes[1].set_ylabel("Norte UTM (km)", fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.savefig(config.outputs_dir / "figure_favorability_map.png", dpi=300)
    plt.close()

    # Figure 2: Separate Source Rock Kitchens and GPR Spatial Uncertainty (2x2 Grid)
    fig, axes = plt.subplots(2, 2, figsize=(16, 13))
    im00 = axes[0, 0].imshow(coq_charge_flat.reshape((ny, nx)), cmap="YlOrRd", extent=extent_km, origin="upper")
    axes[0, 0].set_title("A. Fm. Coqueiro Seco — Índice de Carga Q_proxy (t HC/m²)", fontsize=11, fontweight="bold")
    plt.colorbar(im00, ax=axes[0, 0], label="Índice de Carga Q_proxy (t HC/m²)")
    axes[0, 0].set_xlabel("Este UTM (km)")
    axes[0, 0].set_ylabel("Norte UTM (km)")
    axes[0, 0].grid(True, linestyle="--", alpha=0.3)

    im01 = axes[0, 1].imshow(coq_var_flat.reshape((ny, nx)), cmap="Blues", extent=extent_km, origin="upper")
    axes[0, 1].set_title("B. Fm. Coqueiro Seco — Incerteza Espacial GPR (Variância σ²)", fontsize=11, fontweight="bold")
    plt.colorbar(im01, ax=axes[0, 1], label="Variância Residual GPR")
    axes[0, 1].set_xlabel("Este UTM (km)")
    axes[0, 1].set_ylabel("Norte UTM (km)")
    axes[0, 1].grid(True, linestyle="--", alpha=0.3)

    im10 = axes[1, 0].imshow(muri_charge_flat.reshape((ny, nx)), cmap="YlOrRd", extent=extent_km, origin="upper")
    axes[1, 0].set_title("C. Fm. Muribeca Ibura — Índice de Carga Q_proxy (t HC/m²)", fontsize=11, fontweight="bold")
    plt.colorbar(im10, ax=axes[1, 0], label="Índice de Carga Q_proxy (t HC/m²)")
    axes[1, 0].set_xlabel("Este UTM (km)")
    axes[1, 0].set_ylabel("Norte UTM (km)")
    axes[1, 0].grid(True, linestyle="--", alpha=0.3)

    im11 = axes[1, 1].imshow(muri_var_flat.reshape((ny, nx)), cmap="Blues", extent=extent_km, origin="upper")
    axes[1, 1].set_title("D. Fm. Muribeca Ibura — Incerteza Espacial GPR (Variância σ²)", fontsize=11, fontweight="bold")
    plt.colorbar(im11, ax=axes[1, 1], label="Variância Residual GPR")
    axes[1, 1].set_xlabel("Este UTM (km)")
    axes[1, 1].set_ylabel("Norte UTM (km)")
    axes[1, 1].grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.savefig(config.outputs_dir / "figure_spi_coqueiro_muribeca.png", dpi=300)
    plt.close()

    # Figure 3: Fold-Isolated ROC and Precision-Recall Curves
    from sklearn.metrics import precision_recall_curve
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for name, res_dict in benchmark_results.items():
        yt = np.array(res_dict.get("y_true", []))
        yp = np.array(res_dict.get("y_pred", []))
        if len(yt) > 0 and len(np.unique(yt)) > 1:
            fpr, tpr, _ = roc_curve(yt, yp)
            axes[0].plot(fpr, tpr, label=f"{name} (ROC-AUC={res_dict.get('roc_auc', 0.5):.2f})")
            p, r, _ = precision_recall_curve(yt, yp)
            axes[1].plot(r, p, label=f"{name} (PR-AUC={res_dict.get('pr_auc', 0.18):.2f})")
    axes[0].plot([0, 1], [0, 1], "k--", label="Random (AUC=0.50)")
    axes[0].set_xlabel("Taxa de Falsos Positivos (FPR)", fontweight="bold")
    axes[0].set_ylabel("Taxa de Verdadeiros Positivos (TPR)", fontweight="bold")
    axes[0].set_title("A. Curvas ROC Out-of-Fold (Blocos de 15 km)", fontsize=11, fontweight="bold")
    axes[0].legend(loc="lower right")
    axes[0].grid(True, linestyle="--", alpha=0.3)

    oof_y_true = np.array(benchmark_results["Proposed_RF"]["y_true"])
    prevalence = np.mean(oof_y_true == 1) if len(oof_y_true) > 0 else 0.18
    axes[1].axhline(prevalence, color="k", linestyle="--", label=f"Taxa Basal ({prevalence:.1%})")
    axes[1].set_xlabel("Revocação (Recall)", fontweight="bold")
    axes[1].set_ylabel("Precisão (Precision)", fontweight="bold")
    axes[1].set_title("B. Curvas Precision-Recall Out-of-Fold (Dados Desbalanceados)", fontsize=11, fontweight="bold")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.savefig(config.outputs_dir / "figure_roc_curves.png", dpi=300)
    plt.close()

    # Figure 4: Cumulative Success Area Curve from Out-of-Fold Predictions
    oof_y_true = np.array(benchmark_results["Proposed_RF"]["y_true"])
    oof_y_pred = np.array(benchmark_results["Proposed_RF"]["y_pred"])
    area_pct, succ_pct = compute_cumulative_success_rate(oof_y_true, oof_y_pred)
    plt.figure()
    plt.plot(area_pct * 100, succ_pct * 100, label="Proposed Model (Fold-Isolated OOF)")
    plt.plot([0, 100], [0, 100], "k--", label="Random Exploration")
    plt.xlabel("Cumulative Prioritized Area (%)")
    plt.ylabel("Cumulative Discoveries Captured (%)")
    plt.title("Cumulative Discovery Success Rate vs Area")
    plt.legend()
    plt.savefig(config.outputs_dir / "figure_cumulative_area.png", dpi=300)
    plt.close()

    # Figure 5: SHAP Explainability Summary
    explainer = shap.TreeExplainer(final_clf)
    shap_vals = explainer.shap_values(X_wells)
    shap_to_plot = shap_vals[:, :, 1] if (isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3) else (shap_vals[1] if isinstance(shap_vals, list) else shap_vals)
    plt.figure()
    shap.summary_plot(shap_to_plot, X_wells, feature_names=["Charge_Access", "Dist_Fault", "Fault_Density", "Isopach", "Basement_Depth"], show=False)
    plt.savefig(config.outputs_dir / "figure_shap_summary.png", dpi=300)
    plt.close()

    # Figure 6: Confidence Mask and Frontier Classification
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    im_c = axes[0].imshow(confidence_map, cmap="plasma", vmin=0.0, vmax=1.0)
    axes[0].set_title("Continuous Confidence Surface (0 to 1)")
    plt.colorbar(im_c, ax=axes[0], label="Confidence Metric")
    im_f = axes[1].imshow(confidence_flag_grid, cmap="coolwarm", vmin=0, vmax=1)
    axes[1].set_title(f"Frontier Mask (Threshold < {config.confidence_threshold})\n1 = Frontier, 0 = High Confidence")
    plt.colorbar(im_f, ax=axes[1], ticks=[0, 1])
    plt.savefig(config.outputs_dir / "figure_confidence_frontier.png", dpi=300)
    plt.close()

    # 7. Salvar métricas canônicas unificadas em JSON
    import json
    feature_names = ["Charge_Access", "Dist_Fault", "Fault_Density", "Isopach", "Basement_Depth"]
    shap_mean_abs = {fn: float(np.mean(np.abs(shap_to_plot[:, idx]))) for idx, fn in enumerate(feature_names)}

    canonical_metrics = {
        "counts": {
            "anp_raw_calibrated": int(len(anp_df)),
            "declustered_total": int(len(wells_declustered)),
            "declustered_discoveries": int(np.sum(wells_declustered["Target"] == 1)),
            "declustered_dry": int(np.sum(wells_declustered["Target"] == 0)),
            "holdout_shows": int(len(holdout_df)),
            "prevalence_basal": float(np.mean(wells_declustered["Target"] == 1)),
        },
        "benchmarks": {
            k: {
                "roc_auc": float(v.get("roc_auc", 0.5)),
                "pr_auc": float(v.get("pr_auc", 0.18)),
                "y_true": [int(y) for y in v.get("y_true", [])],
                "y_pred": [float(p) for p in v.get("y_pred", [])],
            }
            for k, v in benchmark_results.items()
        },
        "scores_summary": {
            "dry_mean": float(np.mean(dry_probs)),
            "shows_mean": float(np.mean(holdout_probs)) if not holdout_df.empty else 0.0,
            "disco_mean": float(np.mean(disco_probs)),
            "holdout_individual_scores": [float(p) for p in holdout_probs] if not holdout_df.empty else [],
        },
        "lfo": {
            "lfo_auc": float(lfo_auc) if 'lfo_auc' in locals() else None,
            "n_lfo_wells": int(np.sum(lfo_mask)),
        },
        "shap_mean_abs_importance": shap_mean_abs,
    }

    metrics_out = config.outputs_dir / "pipeline_metrics.json"
    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump(canonical_metrics, f, indent=2, ensure_ascii=False)
    print(f"Métricas canônicas salvas em: {metrics_out}")

    print(f"Results, GeoTIFFs, and all figures saved to {config.outputs_dir}")
    print("=== PIPELINE EXECUTION COMPLETED SUCCESSFULLY ===")


if __name__ == "__main__":
    main()
