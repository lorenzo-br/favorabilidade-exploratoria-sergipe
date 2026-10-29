# Reprodução do cenário experimental

Extraia a pasta, crie uma cópia exclusiva e execute os comandos apenas na cópia. Os scripts escrevem nas pastas de saída da cópia. O pacote anterior, os arquivos no Drive e a worktree original devem permanecer inalterados. São necessários Python, numpy, pandas, scipy, scikit-learn, matplotlib, Pillow, pypdf e os leitores usados para as planilhas Excel.

```powershell
Set-Location $copia
python preparar_espessuras_rf.py
Set-Location independent_figures
python recompute_gpr.py
python recompute_dijkstra.py
python recompute_cv.py
python recompute_final_map.py
$env:FIG_ONLY = 'fig01_pocos_e_dominio,fig03_custos_dijkstra_reproducao,fig04_acessibilidade_e_fontes_reproducao,fig05_densidade_e_pesos,fig06_blocos_e_folds_reconstruidos,figS1_gpr_formacoes_reproducao'
python build_figures.py
$env:FIG_ONLY = 'fig02_fluxo_pipeline_independente,fig07_roc_precision_recall_independente,fig08_ordenacao_acumulada_independente,fig09_shapley_independente,fig10_escore_e_suporte_independentes,figS2_dependencias_shapley_independentes,figS3_suporte_independente,figS4_quadrantes_independentes'
python build_experimental_figures.py
python gerar_rasters_recortados.py
Remove-Item Env:FIG_ONLY
Set-Location ..
python gerar_figuras_imputacao.py
python verificar_resultados.py
```

A última verificação está parametrizada para os dados e o recorte desta execução; se os insumos forem alterados, revise os valores esperados em vez de contornar as verificações. Os arquivos geoespaciais vetoriais e rasters de entrada, as planilhas lidas, os controles, os resultados intermediários e os scripts estão incluídos para conferir esta reprodução. O código da biblioteca geoespacial original não foi instalado neste ambiente: a rasterização de falhas e a interpolação do AIG são independentes e precisam ser comparadas com a pilha original antes de considerar os resultados equivalentes.

O recorte atual é provisório. Uma única feição GeoJSON RFC 7946 em longitude/latitude pode ser selecionada usando a variável `BOUNDARY_GEOJSON` antes dos scripts de figuras e dos rasters. A seleção deve ser comprovada com uma fonte institucional e confrontada com os poços e a área de estudo. O recorte gráfico não altera o domínio de Dijkstra; se o domínio de cálculo tiver de mudar, é necessário reexecutar também o processamento e a avaliação espacial.
