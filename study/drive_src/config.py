from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class HPMConfig:
    project_root: Path = Path(r"H:\Hidrocarbonetos\RegressaoHidrocarbonetos")
    data_raw_dir: Path = Path(r"H:\Hidrocarbonetos\RegressaoHidrocarbonetos\data\raw")
    data_processed_dir: Path = Path(r"H:\Hidrocarbonetos\RegressaoHidrocarbonetos\data\processed")
    outputs_dir: Path = Path(r"H:\Hidrocarbonetos\RegressaoHidrocarbonetos\outputs")

    zip_archive_path: Path = Path(r"G:\sergipe_data\5-Bacia_de_Sergipe.zip")
    seven_zip_exe: Path = Path(r"G:\Hydra\resources\7z.exe")
    anp_wells_csv: Path = Path(r"H:\Hidrocarbonetos\RegressaoHidrocarbonetos\Tabela_pocos_2025_Outubro_12.csv")
    bloco_map_xlsx: Path = Path(r"H:\Hidrocarbonetos\RegressaoHidrocarbonetos\bloco map v3.xlsx")

    target_crs: str = "EPSG:31984"
    native_fault_crs: str = "EPSG:4618"
    native_wells_crs: str = "EPSG:4674"

    grid_resolution_m: int = 250
    block_size_m: int = 15000
    migration_e_folding_m: float = 15000.0
    fault_damage_zone_m: float = 1500.0
    fault_conductance_beta: float = 4.0
    decluster_distance_m: float = 1000.0
    confidence_threshold: float = 0.35
