"""Executa, em ordem, o cenário experimental congelado do manuscrito."""
from __future__ import annotations
import os
from pathlib import Path
import json
import platform
import importlib.metadata
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
STUDY = ROOT / "study"
FIG = STUDY / "independent_figures"
FIG_A = "fig01_pocos_e_dominio,fig03_custos_dijkstra_reproducao,fig04_acessibilidade_e_fontes_reproducao,fig05_densidade_e_pesos,fig06_blocos_e_folds_reconstruidos,figS1_gpr_formacoes_reproducao"
FIG_B = "fig02_fluxo_pipeline_independente,fig07_roc_precision_recall_independente,fig08_ordenacao_acumulada_independente,fig09_shapley_independente,fig10_escore_e_suporte_independentes,figS2_dependencias_shapley_independentes,figS3_suporte_independente,figS4_quadrantes_independentes"

def run(label, cwd, script, env, extra=None):
    e = env.copy()
    e.pop("FIG_ONLY", None)
    if extra:
        e.update(extra)
    print(f"\n=== {label} ===", flush=True)
    t = time.monotonic()
    subprocess.run([sys.executable, str(script)], cwd=cwd, env=e, check=True)
    print(f"Concluído em {time.monotonic()-t:.1f} s", flush=True)

def main():
    if len(sys.argv) > 1:
        raise SystemExit("Uso: python reproduzir.py (sem argumentos). Consulte README.md.")
    for d in [FIG / "derived", FIG / "dados_derivados", FIG / "figuras"]:
        d.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    # A execução de referência usa a máscara de projeto, não uma fronteira externa.
    if env.get("BOUNDARY_GEOJSON"):
        raise SystemExit("Remova BOUNDARY_GEOJSON para reproduzir a execução de referência.")
    env.update({"OPENBLAS_NUM_THREADS":"1", "OMP_NUM_THREADS":"1", "MKL_NUM_THREADS":"1",
                "NUMEXPR_NUM_THREADS":"1", "PYTHONHASHSEED":"0", "MPLBACKEND":"Agg"})
    out=ROOT/"outputs";out.mkdir(exist_ok=True)
    packages=["numpy","pandas","scipy","scikit-learn","matplotlib","pillow","pypdf","openpyxl","xlrd"]
    env_record={"python":sys.version,"python_executable":sys.executable,
                "platform":platform.platform(),"machine":platform.machine(),
                "packages":{p:importlib.metadata.version(p) for p in packages},
                "threads":{k:env[k] for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS")}}
    (out/"ambiente.json").write_text(json.dumps(env_record,indent=2,ensure_ascii=False),encoding="utf-8")
    steps = [
      ("Integridade dos insumos", ROOT, ROOT / "verificar_reproducao.py", {"REPRO_CHECK":"inputs"}),
      ("Auditoria do cadastro e da seleção de poços", ROOT, ROOT / "auditar_base.py", None),
      ("Preparação geoquímica e imputação por Random Forest", STUDY, STUDY / "preparar_espessuras_rf.py", None),
      ("Reconstrução das camadas regionais", FIG, FIG / "recompute_structural.py", None),
      ("GPR por formação", FIG, FIG / "recompute_gpr.py", None),
      ("Condutância e acessibilidade por Dijkstra", FIG, FIG / "recompute_dijkstra.py", None),
      ("Validação espacial e predições fora do treinamento", FIG, FIG / "recompute_cv.py", None),
      ("Modelo final, suporte e Shapley", FIG, FIG / "recompute_final_map.py", None),
      ("Figuras de dados e processamento", FIG, FIG / "build_figures.py", {"FIG_ONLY":FIG_A}),
      ("Figuras de desempenho e mapa", FIG, FIG / "build_experimental_figures.py", {"FIG_ONLY":FIG_B}),
      ("GeoTIFFs recortados", FIG, FIG / "gerar_rasters_recortados.py", None),
      ("Figuras da imputação", STUDY, STUDY / "gerar_figuras_imputacao.py", None),
      ("Compilação das bases e tabelas derivadas", ROOT, ROOT / "compilar_base.py", None),
      ("Verificações herdadas da execução", STUDY, STUDY / "verificar_resultados.py", None),
      ("Comparação com resultados de referência", ROOT, ROOT / "verificar_reproducao.py", {"REPRO_CHECK":"full"}),
      ("Figuras revisadas para o manuscrito", ROOT, ROOT / "gerar_figuras_revisadas.py", None),
    ]
    for label,cwd,script,extra in steps:
        run(label,cwd,script,env,extra)
    print("\nReprodução e comparações concluídas. Saídas: study/independent_figures/", flush=True)

if __name__ == "__main__":
    main()
