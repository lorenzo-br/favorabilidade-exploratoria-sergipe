import re
from pathlib import Path
import numpy as np
import pandas as pd

def normalize_well_name(w: str) -> str:
    """Normalizes alphanumeric well name removing punctuation and leading zeros."""
    clean = re.sub(r"[^A-Z0-9]", "", str(w).upper())
    return re.sub(r"0+(\d+)", r"\1", clean)

def parse_dms_coordinate(coord_val) -> float:
    """Parses DMS string (e.g. '10 56 26.23 S') or numeric float into decimal degrees."""
    if coord_val is None or pd.isna(coord_val):
        return np.nan
    if isinstance(coord_val, (int, float)):
        return float(coord_val)
    s = str(coord_val).strip()
    parts = re.split(r"[\s°\'\"]+", s)
    if len(parts) >= 3:
        try:
            deg = float(parts[0])
            minute = float(parts[1])
            sec = float(parts[2])
            dec = abs(deg) + minute / 60.0 + sec / 3600.0
            if any(h in s.upper() for h in ["S", "W"]) or parts[0].startswith("-"):
                dec = -dec
            return dec
        except Exception:
            pass
    try:
        return float(s.replace(",", "."))
    except Exception:
        return np.nan

def load_formation_thickness_table(xls_path: Path) -> pd.DataFrame:
    """Reads formation thickness table (Fm *_tudo.xls) retaining LATITUDE, LONGITUDE, ESPESSURA, and Topo/Base if present."""
    try:
        df = pd.read_excel(xls_path, sheet_name="Plan1")
    except Exception:
        df = pd.read_excel(xls_path)

    if "LATITUDE" in df.columns:
        df["LATITUDE"] = [parse_dms_coordinate(c) for c in df["LATITUDE"]]
    if "LONGITUDE" in df.columns:
        df["LONGITUDE"] = [parse_dms_coordinate(c) for c in df["LONGITUDE"]]
    for col in ["ESPESSURA", "Topo_m", "Base_m"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna(subset=["LATITUDE", "LONGITUDE", "ESPESSURA"])

def calculate_transformation_ratio(
    tmax: float | None,
    ro: float | None = None,
    s2: float | None = None,
    formation: str = "Coqueiro Seco"
) -> float:
    """Calculates transformation ratio (0.0 to 1.0) with vitrinite precedence when S2 < 0.2 mg HC/g."""
    if formation.lower().startswith("muri"):
        t_onset, t_peak = 420.0, 455.0
        ro_onset, ro_peak = 0.50, 1.05
    else:
        t_onset, t_peak = 435.0, 470.0
        ro_onset, ro_peak = 0.60, 1.20

    use_ro_primary = (s2 is not None and not np.isnan(s2) and s2 < 0.2) or (tmax is None or np.isnan(tmax) or tmax < 300.0)

    if use_ro_primary and ro is not None and not np.isnan(ro) and ro > 0.0:
        if ro < ro_onset:
            return 0.0
        elif ro > ro_peak:
            return 1.0
        return float((ro - ro_onset) / (ro_peak - ro_onset))

    if tmax is not None and not np.isnan(tmax) and tmax > 300.0:
        if tmax < t_onset:
            return 0.0
        elif tmax > t_peak:
            return 1.0
        return float((tmax - t_onset) / (t_peak - t_onset))

    return 0.0

def load_geochemical_dataset(bloco_xlsx_path: Path, gq_files: list[Path] | None = None) -> pd.DataFrame:
    """Ingests bloco map and any available GQ1 workbooks, performing key-based spatial coordinate join."""
    dfs = []
    coord_lookup = pd.DataFrame()

    if bloco_xlsx_path.exists():
        df_bloco = pd.read_excel(bloco_xlsx_path, sheet_name="Planilha2")
        df_bloco["Poco"] = df_bloco.get("Poço", "")
        df_bloco["Norm_Poco"] = [normalize_well_name(p) for p in df_bloco["Poco"]]
        df_bloco["Topo"] = pd.to_numeric(df_bloco.get("Topo Amostra registrada (metros)", np.nan), errors="coerce")
        df_bloco["Base"] = pd.to_numeric(df_bloco.get("Base Amostra registrada (metros)", np.nan), errors="coerce")
        df_bloco["S1"] = pd.to_numeric(df_bloco.get("S1-Hidrocarbonetos livres (mg HC/g rocha)", np.nan), errors="coerce")
        df_bloco["S2"] = pd.to_numeric(df_bloco.get("S2-Hidrocarbonetos liberados (mg HC/g rocha)", np.nan), errors="coerce")
        df_bloco["Tmax"] = pd.to_numeric(df_bloco.get("Temperatura máxima (oC)", np.nan), errors="coerce")
        df_bloco["Ro"] = pd.to_numeric(df_bloco.get("Ro (%) Media", np.nan), errors="coerce")
        df_bloco["LATITUDE"] = [parse_dms_coordinate(c) for c in df_bloco.get("Coordenadas LATITUDE", [np.nan]*len(df_bloco))]
        df_bloco["LONGITUDE"] = [parse_dms_coordinate(c) for c in df_bloco.get("Coordenadas LONGITUDE", [np.nan]*len(df_bloco))]
        raw_x = pd.to_numeric(df_bloco.get("X", np.nan), errors="coerce")
        raw_y = pd.to_numeric(df_bloco.get("Y", np.nan), errors="coerce")
        is_swapped = (raw_x > 1_000_000).fillna(False)
        df_bloco["X"] = np.where(is_swapped, raw_y, raw_x)
        df_bloco["Y"] = np.where(is_swapped, raw_x, raw_y)
        df_bloco["Topo_Formacao"] = pd.to_numeric(df_bloco.get("Topo (m)", np.nan), errors="coerce")
        df_bloco["Base_Formacao"] = pd.to_numeric(df_bloco.get("Base(m)", np.nan), errors="coerce")
        df_bloco["Formacao_Original"] = df_bloco.get("Formação Geologica", "")
        dfs.append(df_bloco)

        coord_cols = ["Norm_Poco", "X", "Y", "LATITUDE", "LONGITUDE", "Topo_Formacao", "Base_Formacao", "Formacao_Original"]
        coord_lookup = df_bloco.drop_duplicates(subset=["Norm_Poco"])[coord_cols].set_index("Norm_Poco")

    if gq_files:
        for gq_p in gq_files:
            if gq_p.exists():
                df_gq = pd.read_excel(gq_p, sheet_name="Análise Geoquímica", skiprows=4)
                df_gq["Poco"] = df_gq.get("Nome Poço ANP", "")
                df_gq["Norm_Poco"] = [normalize_well_name(p) for p in df_gq["Poco"]]
                df_gq["Topo"] = pd.to_numeric(df_gq.get("Topo Amostra registrada (metros)", np.nan), errors="coerce")
                df_gq["Base"] = pd.to_numeric(df_gq.get("Base Amostra registrada (metros)", np.nan), errors="coerce")
                df_gq["S1"] = pd.to_numeric(df_gq.get("S1-Hidrocarbonetos livres (mg HC/g rocha)", np.nan), errors="coerce")
                df_gq["S2"] = pd.to_numeric(df_gq.get("S2-Hidrocarbonetos liberados (mg HC/g rocha)", np.nan), errors="coerce")
                df_gq["Tmax"] = pd.to_numeric(df_gq.get("Temperatura máxima (oC)", np.nan), errors="coerce")

                # Perform key-based join to map coordinates and formation boundaries onto GQ1 rows
                if not coord_lookup.empty:
                    joined = df_gq.join(coord_lookup, on="Norm_Poco", rsuffix="_bloco")
                    df_gq["X"] = joined["X"]
                    df_gq["Y"] = joined["Y"]
                    df_gq["LATITUDE"] = joined["LATITUDE"]
                    df_gq["LONGITUDE"] = joined["LONGITUDE"]
                    df_gq["Topo_Formacao"] = joined["Topo_Formacao"]
                    df_gq["Base_Formacao"] = joined["Base_Formacao"]
                    df_gq["Formacao_Original"] = joined["Formacao_Original"]
                dfs.append(df_gq)

    if not dfs:
        return pd.DataFrame()
    return pd.concat(dfs, ignore_index=True)

def assign_stratigraphic_units(df: pd.DataFrame, formation_tables: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    """Assigns geochemical samples to target source units strictly validating depth interval boundaries (fail-closed)."""
    df_out = df.copy()

    if "Coordenadas LATITUDE" in df_out.columns and "LATITUDE" not in df_out.columns:
        df_out["LATITUDE"] = [parse_dms_coordinate(c) for c in df_out["Coordenadas LATITUDE"]]
    if "Coordenadas LONGITUDE" in df_out.columns and "LONGITUDE" not in df_out.columns:
        df_out["LONGITUDE"] = [parse_dms_coordinate(c) for c in df_out["Coordenadas LONGITUDE"]]

    source_units = []

    for _, row in df_out.iterrows():
        unit = "Outras"
        topo_val = row.get("Topo", np.nan)
        base_val = row.get("Base", np.nan)

        # Incomplete sample depth intervals strictly fail closed to Outras
        if topo_val is None or base_val is None or pd.isna(topo_val) or pd.isna(base_val):
            source_units.append("Outras")
            continue

        s_top = float(topo_val)
        s_base = float(base_val)
        lat = row.get("LATITUDE", np.nan)
        lon = row.get("LONGITUDE", np.nan)
        form_text = str(row.get("Formacao_Original", "") or row.get("Formacao", "") or row.get("Formação Geologica", "")).lower()

        # 1. When formation boundary tables are supplied, strictly match boundaries (fail-closed to 'Outras')
        if formation_tables is not None:
            if not np.isnan(lat) and not np.isnan(lon):
                for form_name, table in formation_tables.items():
                    dists = np.hypot(table["LATITUDE"] - lat, table["LONGITUDE"] - lon)
                    close_wells = table[dists < 0.05]
                    if not close_wells.empty:
                        if "Topo_m" in close_wells.columns and "Base_m" in close_wells.columns:
                            for _, w_row in close_wells.iterrows():
                                f_top = float(w_row.get("Topo_m", np.nan))
                                f_base = float(w_row.get("Base_m", np.nan))
                                if not np.isnan(f_top) and not np.isnan(f_base):
                                    if s_top < f_base and s_base > f_top:
                                        unit = form_name
                                        break
                        if unit != "Outras":
                            break
            # If formation_tables was supplied and not matched, unit strictly remains 'Outras' (fail-closed!)
        else:
            # 2. Only if NO formation_tables were provided at all, allow internal boundaries or text label fallback
            f_top = float(row.get("Topo_Formacao", 0.0) or row.get("Topo (m)", 0.0) or 0.0)
            f_base = float(row.get("Base_Formacao", 0.0) or row.get("Base(m)", 0.0) or 0.0)
            if f_base > f_top:
                if s_top < f_base and s_base > f_top:
                    if "muri" in form_text or "ibura" in form_text:
                        unit = "Muribeca"
                    elif "coqueiro" in form_text or "penedo" in form_text or "barra de itiuba" in form_text:
                        unit = "Coqueiro Seco"
                else:
                    unit = "Outras"
            elif "muri" in form_text or "ibura" in form_text:
                unit = "Muribeca"
            elif "coqueiro" in form_text or "penedo" in form_text or "barra de itiuba" in form_text:
                unit = "Coqueiro Seco"

        source_units.append(unit)

    df_out["Source_Unit"] = source_units
    return df_out

def integrate_well_spi(df: pd.DataFrame, formation: str = "Coqueiro Seco", rho_b: float = 2.45) -> pd.DataFrame:
    """Integrates vertical depth intervals into well-level total and expelled SPI."""
    df_work = df.copy()
    if "Source_Unit" not in df_work.columns:
        df_work = assign_stratigraphic_units(df_work)

    df_form = df_work[df_work["Source_Unit"].str.lower() == formation.lower()].copy()
    if df_form.empty:
        return pd.DataFrame(columns=["Poco", "X", "Y", "SPI_total", "Q_exp"])

    df_form["dz"] = (df_form["Base"] - df_form["Topo"]).abs()
    df_form["dz"] = df_form["dz"].replace(0, np.nan).fillna(10.0)

    s1 = df_form["S1"].fillna(0.0).clip(lower=0.0)
    s2 = df_form["S2"].fillna(0.0).clip(lower=0.0)
    tmax = df_form["Tmax"] if "Tmax" in df_form.columns else [None]*len(df_form)
    ro = df_form["Ro"] if "Ro" in df_form.columns else [None]*len(df_form)

    df_form["TR"] = [
        calculate_transformation_ratio(t, r, s, formation)
        for t, r, s in zip(tmax, ro, s2)
    ]

    df_form["interval_spi"] = (s1 + s2) * rho_b * df_form["dz"] / 1000.0
    df_form["interval_qexp"] = (s1 + (s2 * df_form["TR"])) * rho_b * df_form["dz"] / 1000.0

    aggregated = df_form.groupby("Poco").agg(
        X=("X", "first"),
        Y=("Y", "first"),
        SPI_total=("interval_spi", "sum"),
        Q_exp=("interval_qexp", "sum")
    ).reset_index()

    return aggregated
