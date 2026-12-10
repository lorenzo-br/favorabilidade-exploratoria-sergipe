"""Recalcula os resultados publicados a partir do conjunto congelado."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

from verificar_reproducao import ROOT, REF, FIG, check_inputs


def verificar(condicao, descricao):
    if not condicao:
        raise ValueError(descricao)


def conferir_figuras(pdf):
    from PIL import Image
    from pypdf import PdfReader

    manifest = json.loads((ROOT / "manifesto_insumos.json").read_text(encoding="utf-8"))["manuscrito"]
    verificar(hashlib.sha256(pdf.read_bytes()).hexdigest() == manifest["sha256"],
              "O PDF fornecido difere da versão do manuscrito registrada no manifesto")
    entries = manifest["figuras"]
    verificar(sorted(entry["figura"] for entry in entries) == list(range(1, 11)),
              "O manifesto deve identificar as Figuras 1 a 10")
    assets = set((REF / "figuras_do_manuscrito").glob("*.png"))
    verificar(assets == {ROOT / entry["path"] for entry in entries},
              "A pasta de figuras deve corresponder às dez imagens registradas")
    document = PdfReader(pdf)
    checked = []
    for entry in entries:
        page = document.pages[entry["pagina"] - 1]
        number = entry["figura"]
        caption = re.search(rf"^\s*FIGURA\s+{number}\s*[–—-]", page.extract_text(), re.MULTILINE)
        verificar(caption is not None, f"Legenda da Figura {number} ausente na página indicada")
        embedded = [asset.image.convert("RGB") for asset in page.images if asset.name == entry["objeto_pdf"]]
        verificar(len(embedded) == 1, f"Objeto da Figura {number} ausente ou ambíguo no PDF")
        with Image.open(ROOT / entry["path"]) as saved:
            rgb = saved.convert("RGB")
            verificar(embedded[0].size == rgb.size and embedded[0].tobytes() == rgb.tobytes(),
                      f"A Figura {number} difere dos pixels gravados no PDF")
        checked.append({"figura": number, "pagina": entry["pagina"], "pixels": list(embedded[0].size)})
    return checked


def geo_tiff(path):
    import numpy as np
    from PIL import Image

    with Image.open(path) as image:
        tags = image.tag_v2
        keys = tags[34735]
        epsg = next((value for key, location, count, value in zip(
            keys[4::4], keys[5::4], keys[6::4], keys[7::4]
        ) if (key, location, count) == (3072, 0, 1)), None)
        verificar(
            image.size == (1096, 1407)
            and tags[33550] == (250.0, 250.0, 0.0)
            and tags[33922] == (0.0, 0.0, 0.0, 672500.0, 9031250.0, 0.0)
            and epsg == 31984,
            f"Georreferenciamento divergente em {path.name}",
        )
        data = np.array(image)
        verificar(np.isfinite(data).all(), f"Valores inválidos em {path.name}")
        return data, tags.get(42113)


def conferir(base, rasters):
    import numpy as np
    import pandas as pd
    from sklearn.metrics import average_precision_score, roc_auc_score

    sys.path[:0] = [str(FIG), str(ROOT / "study/drive_src")]
    import recorte
    from stage1_charge import integrate_well_spi

    def tabela(nome):
        return pd.read_csv(base / f"{nome}.csv", float_precision="round_trip")

    wells = tabela("pocos_classificados").set_index("well_id", verify_integrity=True)
    oof = tabela("predicoes_oof").set_index("well_id", verify_integrity=True).reindex(wells.index)
    verificar(wells.Target.value_counts().to_dict() == {0: 207, 1: 39}, "Classes da amostra")
    verificar(oof[["Target", "x_utm", "y_utm"]].equals(wells[["Target", "x_utm", "y_utm"]]),
              "Identidades, classes ou coordenadas das predições OOF")
    blocks = np.floor(wells[["x_utm", "y_utm"]] / 15000).astype(int)
    verificar(oof.fold.eq(blocks.sum(axis=1) % 5).all(), "Atribuição de blocos aos folds")
    groups = pd.crosstab(oof.fold, oof.Target).to_numpy().tolist()
    verificar(groups == [[60, 13], [34, 4], [39, 3], [45, 8], [29, 11]], "Contagens da Figura 7")
    score_oof = oof.escore_oof_experimento_independente
    verificar(score_oof.between(0, 1).all(), "Escores OOF inválidos")
    roc = roc_auc_score(oof.Target, score_oof)
    ap = average_precision_score(oof.Target, score_oof)
    verificar(round(roc, 4) == 0.6026 and round(ap, 4) == 0.2777,
              f"Resultados da seção 4.2 divergentes: ROC-AUC={roc:.8f}, AP={ap:.8f}")

    coords = wells[["x_utm", "y_utm"]].to_numpy()
    d = coords[:, None, :] - coords[None, :, :]
    rho = np.exp(-0.5 * np.sum(d * d, axis=-1) / 8000**2).mean(axis=1)
    weights = 1 / (rho + 0.05 * rho.max())
    neff = weights.sum() ** 2 / np.square(weights).sum()
    verificar(round(neff, 1) == 172.9, "Tamanho amostral efetivo da Figura 6")

    intervals = tabela("intervalos_geoquimicos")
    formacoes = {"Coqueiro Seco": 1324, "Muribeca": 1118}
    eligible = intervals[intervals.Source_Unit.isin(formacoes)]
    verificar((len(intervals), intervals.Poco.nunique()) == (9101, 83)
              and eligible.Source_Unit.value_counts().to_dict() == formacoes,
              "Contagens geoquímicas da seção 4.1")
    train = tabela("intervalos_medidos_treino")
    verificar((len(train), train.Poco.nunique()) == (9, 4)
              and train.Source_Unit.value_counts().to_dict() == {"Muribeca": 7, "Coqueiro Seco": 2},
              "Treino do regressor de espessura")
    imputed = eligible[eligible.base_imputada_rf]
    thickness = imputed.Base - imputed.Topo
    limits = [round(v, 2) for v in (thickness.min(), thickness.median(), thickness.max())]
    outside = (~imputed.Topo.between(train.Topo.min(), train.Topo.max())).sum()
    verificar((len(imputed), limits, outside) == (2411, [5.32, 7.32, 9.24], 960),
              "Estatísticas de espessura imputada da seção 4.1")
    loo = tabela("validacao_espessura_por_poco")
    verificar(len(loo) == 9 and loo.poco.nunique() == 4, "Amostra de validação do regressor")
    mae = (loo.estimado_rf_m - loo.observado_m).abs().mean()
    verificar(round(mae, 2) == 4.08, "Erro absoluto médio da Figura S5")

    coq = tabela("controles_coqueiro_seco")
    mur = tabela("controles_muribeca")
    controls = pd.concat([coq, mur]).drop_duplicates("Poco")
    verificar((coq.Poco.nunique(), mur.Poco.nunique(), len(controls)) == (23, 31, 49),
              "Controles das duas formações")
    for formacao, saved in (("Coqueiro Seco", coq), ("Muribeca", mur)):
        made = integrate_well_spi(eligible, formation=formacao).set_index("Poco")
        saved = saved.set_index("Poco", verify_integrity=True).sort_index()
        verificar(made.index.equals(saved.index)
                  and np.allclose(made[saved.columns], saved, rtol=1e-12, atol=1e-9),
                  f"Integração geoquímica por poço em {formacao}")
    sources = tabela("fontes_dijkstra")
    xy = sources[["x_utm_m", "y_utm_m"]].to_numpy()
    dist = np.linalg.norm(xy[:, None, :] - controls[["X", "Y"]].to_numpy(), axis=-1)
    closest = dist.min(axis=1) / 1000
    verificar(np.allclose(closest, sources.distancia_controle_mais_proximo_km, atol=1e-8, rtol=0)
              and (len(sources), (closest > 50).sum(), (closest > 100).sum()) == (25, 15, 7),
              "Distâncias das fontes da Figura 5")

    shap = tabela("contribuicoes_shapley").set_index("well_id", verify_integrity=True)
    expected = {"Isopach": 0.0565, "Fault_Density": 0.0508, "Basement_Depth": 0.0326,
                "Charge_Access": 0.0259, "Dist_Fault": 0.0222}
    contributions = shap[list(expected)]
    means = contributions.abs().mean()
    verificar(sorted(shap.index) == sorted(wells.index)
              and np.allclose(shap.base_value + contributions.sum(axis=1), shap.prediction,
                              atol=1e-10, rtol=0)
              and means.round(4).to_dict() == expected, "Contribuições da Figura 9")

    score, score_nodata = geo_tiff(rasters / "favorabilidade_independente.tif")
    support, support_nodata = geo_tiff(rasters / "suporte_independente.tif")
    verificar(score_nodata is None and support_nodata is None, "NoData na grade integral")
    roi = recorte.grid_mask()
    for nome, grid in (("favorabilidade", score), ("suporte", support)):
        verificar(((grid >= 0) & (grid <= 1)).all(), f"Valores da Figura 10: {nome}")
        if rasters != REF:
            clipped, nodata = geo_tiff(rasters / f"{nome}_independente_recorte_provisorio.tif")
            verificar(nodata == "-9999" and np.array_equal(clipped[roi], grid[roi])
                      and (clipped[~roi] == -9999).all(), f"Recorte da Figura 10: {nome}")
    cells = int(roi.sum())
    inside = recorte.contains(coords[:, 0], coords[:, 1])
    verificar(cells == 371206 and wells.index[~inside].tolist() == ["2-PE-1A-SE"],
              "Recorte das Figuras 1, 7 e 10")
    mask = (score >= 0.25) & (support < 0.35)
    score_high_support_low = int((mask & roi).sum())
    percentage = 100 * score_high_support_low / cells
    verificar(round(percentage, 2) == 46.78, "Limiar de escore e suporte da seção 4.4")
    cats = (score >= 0.25).astype(np.uint8) + 2 * (support >= 0.35).astype(np.uint8)
    counts = np.bincount(cats[roi], minlength=4)
    quadrantes = pd.read_csv(rasters / "quadrantes_grade_independente.csv")
    verificar(np.array_equal(counts, quadrantes.celulas.to_numpy())
              and np.allclose(100 * counts / cells, quadrantes.percentual, rtol=0, atol=1e-9),
              "Contagens e percentuais de quadrantes da Figura S4")

    return {
        "pocos": len(wells), "descobertas": int(wells.Target.sum()), "secos_sem_indicios": 207,
        "teste_por_fold_secos_e_descobertas": groups, "tamanho_amostral_efetivo": neff,
        "registros_geoquimicos": len(intervals), "pocos_geoquimicos": intervals.Poco.nunique(),
        "registros_por_formacao": formacoes, "registros_imputados_nas_formacoes": len(imputed),
        "espessura_min_mediana_max_m": limits, "topos_fora_da_faixa_medida": int(outside),
        "mae_espessura_m": mae, "controles_por_formacao": [len(coq), len(mur)],
        "pocos_controle_distintos": len(controls), "fontes_dijkstra": len(sources),
        "fontes_a_mais_de_50_e_100_km": [int((closest > km).sum()) for km in (50, 100)],
        "roc_auc": roc, "precisao_media": ap, "prevalencia": oof.Target.mean(),
        "shapley_media_absoluta": means.to_dict(), "celulas_no_recorte": cells,
        "area_celulas_km2": cells * 0.25**2, "pocos_no_recorte": int(inside.sum()),
        "celulas_escore_alto_e_suporte_baixo": score_high_support_low,
        "percentual_escore_alto_e_suporte_baixo": percentage,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recalculado", action="store_true",
                        help="Confere as saídas da execução com os valores publicados.")
    parser.add_argument("--pdf", type=Path, help="Confere os pixels das dez figuras no PDF do manuscrito.")
    args = parser.parse_args()
    if os.environ.get("BOUNDARY_GEOJSON"):
        parser.error("Remova BOUNDARY_GEOJSON para conferir o recorte do artigo.")
    check_inputs()
    base = ROOT / ("outputs/base_compilada" if args.recalculado else "data/base_compilada")
    rasters = FIG / "dados_derivados" if args.recalculado else REF
    report = conferir(base, rasters)
    if args.pdf is not None:
        report["figuras_conferidas_no_pdf"] = conferir_figuras(args.pdf)
    print(json.dumps({"origem": "recálculo" if args.recalculado else "base congelada", **report},
                     indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
