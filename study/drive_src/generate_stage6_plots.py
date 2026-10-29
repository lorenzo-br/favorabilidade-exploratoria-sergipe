"""Generates publication-grade bivariate prospectivity decision matrix figure (Stage 6)
combining favorability probability and epistemic confidence into 4 actionable E&P tiers.
"""
import sys
from pathlib import Path

# Ensure src is importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import rasterio

from sergipe_hpm.config import HPMConfig


def main():
    config = HPMConfig()
    config.outputs_dir.mkdir(parents=True, exist_ok=True)
    print("=== GERANDO FIGURA DA MATRIZ DE DECISÃO PROSPECTIVA (ETAPA 6) ===")

    fav_path = config.outputs_dir / "favorability_map.tif"
    conf_path = config.outputs_dir / "confidence_mask.tif"

    if not fav_path.exists() or not conf_path.exists():
        raise FileNotFoundError("favorability_map.tif e confidence_mask.tif devem existir em outputs/")

    with rasterio.open(fav_path) as f_src, rasterio.open(conf_path) as c_src:
        fav = f_src.read(1)
        conf = c_src.read(1)
        minx, miny, maxx, maxy = f_src.bounds

    extent_km = [minx / 1000.0, maxx / 1000.0, miny / 1000.0, maxy / 1000.0]

    # Thresholds de decisão
    # Favorabilidade >= 0.25 (superior à taxa basal exploratória de 17.9%)
    # Confiança >= 0.35 (limiar de controle epistêmico da especificação)
    t_fav = 0.25
    t_conf = 0.35

    # 4 Quadrantes / Tiers:
    # Tier 1 (1): Alta Favorabilidade + Alta Confiança -> Área Madura de Alto Escore (Investigações de Extensão / Near-Field)
    # Tier 2 (2): Alta Favorabilidade + Baixa Confiança -> Fronteira c/ Alto Potencial Teórico (Demanda Sísmica 3D e Geoquímica Prévia)
    # Tier 3 (3): Baixa Favorabilidade + Alta Confiança -> Área Madura de Baixo Escore (Menor Prioridade Exploratória)
    # Tier 4 (4): Baixa Favorabilidade + Baixa Confiança -> Fronteira c/ Baixo Escore (Prioridade Mínima de Pesquisa)
    valid_mask = np.isfinite(fav) & np.isfinite(conf)
    tiers = np.zeros_like(fav, dtype=float)
    tiers[valid_mask & (fav >= t_fav) & (conf >= t_conf)] = 1
    tiers[valid_mask & (fav >= t_fav) & (conf < t_conf)] = 2
    tiers[valid_mask & (fav < t_fav) & (conf >= t_conf)] = 3
    tiers[valid_mask & (fav < t_fav) & (conf < t_conf)] = 4
    tiers[~valid_mask] = np.nan

    valid_cells = np.sum(valid_mask)
    area_km2_valid = valid_cells * 0.0625
    area_t1_km2 = np.sum(tiers == 1) * 0.0625
    area_t2_km2 = np.sum(tiers == 2) * 0.0625
    area_t3_km2 = np.sum(tiers == 3) * 0.0625
    area_t4_km2 = np.sum(tiers == 4) * 0.0625

    p_t1 = (np.sum(tiers == 1) / valid_cells) * 100
    p_t2 = (np.sum(tiers == 2) / valid_cells) * 100
    p_t3 = (np.sum(tiers == 3) / valid_cells) * 100
    p_t4 = (np.sum(tiers == 4) / valid_cells) * 100

    print(f"Domínio computacional válido: {valid_cells} células ({area_km2_valid:.1f} km²)")
    print(f"Tier 1 (Maduro de Alto Escore):       {p_t1:.2f}% ({area_t1_km2:.1f} km²)")
    print(f"Tier 2 (Fronteira c/ Alto Potencial): {p_t2:.2f}% ({area_t2_km2:.1f} km²)")
    print(f"Tier 3 (Maduro de Baixo Escore):      {p_t3:.2f}% ({area_t3_km2:.1f} km²)")
    print(f"Tier 4 (Fronteira c/ Baixo Escore):   {p_t4:.2f}% ({area_t4_km2:.1f} km²)")

    # Cores discretas para os 4 Tiers:
    # 1: Verde esmeralda (#059669), 2: Âmbar/Laranja (#ea580c), 3: Azul ardósia (#64748b), 4: Cinza claro (#cbd5e1)
    cmap_tiers = ListedColormap(["#059669", "#ea580c", "#64748b", "#cbd5e1"])
    cmap_tiers.set_bad(color="#f1f5f9")  # Background color for NaN/NoData

    fig, axes = plt.subplots(1, 2, figsize=(18, 8), dpi=300)

    # Painel A: Mapa dos Tiers de Decisão Espacial
    im_map = axes[0].imshow(tiers, cmap=cmap_tiers, vmin=1, vmax=4, extent=extent_km, origin="upper")
    axes[0].set_title("A. Mapa Bivariado de Decisão Exploratória (E&P Decision Tiers)\n(Combinação de Favorabilidade Preditiva vs. Confiança Geológica)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Este UTM (km)", fontweight="bold")
    axes[0].set_ylabel("Norte UTM (km)", fontweight="bold")
    axes[0].grid(True, linestyle="--", alpha=0.3)

    cbar = plt.colorbar(im_map, ax=axes[0], ticks=[1.375, 2.125, 2.875, 3.625])
    cbar.ax.set_yticklabels([
        f"Tier 1: Maduro de Alto Escore ({p_t1:.1f}%)",
        f"Tier 2: Fronteira c/ Alto Potencial Teórico ({p_t2:.1f}%)",
        f"Tier 3: Maduro de Baixo Escore ({p_t3:.1f}%)",
        f"Tier 4: Fronteira c/ Baixo Escore ({p_t4:.1f}%)",
    ], fontsize=9)

    # Painel B: Espaço Bivariado de Decisão (Favorabilidade vs Confiança)
    # Subamostrar pontos para scatterplot representativo
    step = 25
    fav_sub = fav[::step, ::step].ravel()
    conf_sub = conf[::step, ::step].ravel()

    # Desenhar os 4 quadrantes sombreados de fundo
    axes[1].axvspan(0.0, t_conf, ymin=t_fav, ymax=1.0, color="#ea580c", alpha=0.15, label="Tier 2: Fronteira c/ Alto Potencial Teórico (Demanda Sísmica 3D Prévia)")
    axes[1].axvspan(t_conf, 1.0, ymin=t_fav, ymax=1.0, color="#059669", alpha=0.15, label="Tier 1: Núcleo Maduro de Alto Escore (Investigações de Extensão / Near-Field)")
    axes[1].axvspan(t_conf, 1.0, ymin=0.0, ymax=t_fav, color="#64748b", alpha=0.12, label="Tier 3: Área Madura de Baixo Escore (Menor Prioridade Exploratória)")
    axes[1].axvspan(0.0, t_conf, ymin=0.0, ymax=t_fav, color="#cbd5e1", alpha=0.15, label="Tier 4: Fronteira c/ Baixo Escore (Prioridade Mínima de Pesquisa)")

    # Linhas de limiares
    axes[1].axvline(t_conf, color="#1e3a8a", linestyle="--", linewidth=1.5, label=f"Limiar de Confiança ({t_conf})")
    axes[1].axhline(t_fav, color="#dc2626", linestyle="--", linewidth=1.5, label=f"Limiar de Favorabilidade ({t_fav})")

    # Scatter das células
    axes[1].scatter(conf_sub, fav_sub, c="#1e293b", s=6, alpha=0.25, edgecolors="none")

    axes[1].set_title("B. Espaço Bivariado de Risco e Tomada de Decisão (Risk Matrix)\n(Células do Grid de 250 m classificadas em Quadrantes Estratégicos)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Métrica de Confiança Epistêmica (0 a 1)", fontweight="bold")
    axes[1].set_ylabel("Probabilidade de Favorabilidade Preditiva (0 a 1)", fontweight="bold")
    axes[1].set_xlim([-0.02, 1.0])
    axes[1].set_ylim([0.0, 1.0])
    axes[1].grid(True, linestyle="--", alpha=0.3)
    axes[1].legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    plt.tight_layout()
    out_fig = config.outputs_dir / "figure_prospectivity_decision_tiers.png"
    plt.savefig(out_fig, dpi=300)
    plt.close()
    print(f"Salvo com sucesso: {out_fig}")


if __name__ == "__main__":
    main()
