# Método e limites da reprodução

O cenário corresponde à reconstrução independente do pacote experimental
de 27/10/2026. Os scripts foram preservados, e o executador adiciona ordem,
isolamento das saídas e comparação com a referência.

1. O cadastro é filtrado para poços exploratórios em terra, nas classes de
   descoberta e seco sem indícios. O desagrupamento mantém um por célula de
   1 km, com prioridade à maior profundidade e desempates do código original.
   `auditar_base.py` confere a seleção contra a tabela histórica de 246
   poços; a projeção alternativa difere no máximo alguns centésimos de
   milímetro nesta base, com tolerância de 1 mm. O cálculo principal mantém
   as coordenadas exatas da tabela histórica.
2. O regressor de espessura usa topo e coordenadas, 300 árvores, duas
   amostras mínimas por folha e semente 42. Usa nove intervalos medidos de
   quatro poços; não usa formação como preditor. As bases ausentes ou iguais
   ao topo são estimadas; observações medidas são preservadas.
3. As amostras são atribuídas às formações por sobreposição com referências
   próximas. A primeira correspondência é aceita, mesmo se a referência for de
   outro poço; a espessura não é recortada em uma sobreposição parcial.
   S1, S2 e o fator empírico de maturidade integram o indicador por poço.
4. As duas formações são interpoladas por GPR. Orientação de 45° e razão de
   anisotropia 2 são fixas; o comprimento de correlação e o nível de ruído
   são ajustados dentro dos limites definidos.
5. Falhas são rasterizadas pela regra de centro da célula e o embasamento é
   reamostrado por leitor e projeção independentes. Isso não demonstrou
   equivalência célula a célula à pilha original GDAL/rasterio.
6. O Dijkstra opera em oito vizinhos sobre a grade retangular de 250 m.
   Fontes candidatas superam 5% da carga máxima; até 25 são selecionadas
   deterministicamente e reescalonadas. O índice de acessibilidade é
   relativo, sem conservação de massa ou calibração de permeabilidade.
7. O classificador usa 150 árvores, profundidade máxima 6 e pesos por
   densidade. Em cinco grupos de blocos de 15 km, imputação, controles de
   formação, GPR, Dijkstra, ponderação e classificador são refeitos para o
   treinamento. Camadas regionais são fixas; não há buffer espacial.
8. Shapley é calculado no modelo de base completa, com as 32 coalizões das
   cinco variáveis e referência empírica dos 246 poços; não é efeito causal.

O teste isolado do regressor de espessura usa amostras previamente selecionadas
com as referências estratigráficas da base completa. Essa condição não deve
ser confundida com uma validação integral de atribuição para poços novos.
Os valores medidos são poucos; existem candidatos a duplicação entre
planilhas; e as posições discrepantes precisam de revisão.

O repositório permite reproduzir **o cenário documentado**, não valida suas
hipóteses geológicas. A máscara aceita pelo projeto é somente um recorte
operacional; não se demonstrou que é limite oficial da bacia. Há 245 dos 246
poços classificados dentro do recorte; o poço externo permanece no modelo.

Os scripts em `study/drive_src/` incluem arquivos históricos que não são
etapas do executador. A figura histórica usada como infraestrutura e os
rasters em `study/verify_oct27/new/` são referências auxiliares; o
classificador experimental e suas predições são ajustados novamente.
As instruções conservadas em `reference/instrucoes_pacote_original.md`
são históricas. Para uma execução limpa, siga o executador e o README desta
versão: a reconstrução das camadas estruturais deve preceder a validação
espacial e o modelo final.

Pacotes de fontes externas e dados não recebem uma licença por simples
inclusão neste repositório. As permissões e as origens de cada conjunto
devem ser verificadas antes de redistribuição pública.
