# Registro de validação

O processamento foi executado em uma cópia separada do pacote de origem.
A comparação usa `reference/` como referência da execução de 27/10/2026;
não afirma equivalência com a pilha GDAL original nem valida a interpretação
geológica dos parâmetros.

Em 29/10/2026, o comando `python reproduzir.py` também foi executado do
início ao fim em um clone Git limpo, sem resultados gerados previamente.
Nessa máquina, a execução levou aproximadamente três minutos. O teste usou
as bibliotecas já instaladas nas versões registradas; não testou instalação
em um ambiente virtual recém-criado nem a execução do GitHub Actions.

Na primeira reconstrução integral das etapas:

- O cadastro apresentou 31.110 registros; 261 poços eram elegíveis antes do
  desagrupamento. Os 246 poços selecionados e as 39 classes positivas
  coincidiram com a tabela histórica. A diferença máxima entre a projeção
  independente auditada e as coordenadas históricas foi de 0,000047 m.
- A tabela histórica contém 315 poços, incluindo 69 secos com indícios.
  Todos os 315 identificadores, classes e coordenadas foram confrontados com
  o cadastro. O teste de refazer a seleção por célula se aplica aos 246
  poços classificados; ele não reconstitui o critério de seleção dos 69
  poços com indícios.
- A imputação identificou nove intervalos medidos em quatro poços e 2.411
  registros imputados entre 2.442 atribuídos às duas formações.
- A validação espacial retornou ROC-AUC de 0,6025641025641025 e precisão
  média de 0,2777124974540585.
- A comparação das 246 predições OOF com a referência teve diferença máxima
  zero no ambiente local. Os rasters de escore e suporte também tiveram
  diferença máxima zero em todas as células.
- Foram regeneradas 16 figuras, cada uma em PNG, PDF e SVG. A verificação
  própria do pacote conferiu as figuras PNG a 300 dpi, as predições da
  imputação, os folds, o recorte e a aditividade de Shapley.
- Na comparação visual numérica local, os pixels das 16 figuras PNG
  coincidiram com as figuras do manuscrito. Em outros ambientes, variações
  de fontes e bibliotecas podem alterar pixels sem alterar os dados.
- Os testes rápidos cobriram valores-limite e prioridade de Ro, conexões
  ortogonais e diagonais de Dijkstra e conservação da soma no reescalonamento
  de fontes.

## Ambiente e critérios

Python 3.12; numpy 2.3.5, pandas 2.2.3, scipy 1.17.0, scikit-learn 1.8.0,
matplotlib 3.10.8 e demais versões em `requirements.txt`. A execução usa
uma thread para BLAS/OpenMP. Uma nova execução registra versões, plataforma
e variáveis em `outputs/ambiente.json`.

O verificador usa diferenças máximas de 10⁻⁶ para os escores OOF e 10⁻⁵
para os rasters, além de verificar composição e métricas. Essas tolerâncias
são limites de teste, não intervalos de incerteza geológica. Pode haver
variações em imagens PDF/SVG causadas por metadados ou fontes; não se exige
SHA-256 idêntico para as figuras regeneradas.

As predições em CSV são lidas com `float_precision='round_trip'` na
verificação. Arredondamentos muito pequenos em escores quase empatados
podem alterar a ordenação e, consequentemente, as métricas.

O script de figuras herdado produz `conferencia_numerica.json` e
`predicoes_oof_historicas.csv` com valores do cenário histórico anterior
(ROC-AUC aproximadamente 0,5941). Esses arquivos auxiliares **não são o
resultado experimental atual**. Consulte `validacao_experimental_metadados.json`,
`figuras_experimentais_resumo.json` e `predicoes_oof_experimento.csv`
para o cenário do manuscrito.

O DOCX de referência é fornecido para rastreabilidade. A montagem
automatizada do Word e as edições textuais posteriores feitas na conversa
não estão implementadas no executador; as figuras, as tabelas e os
resultados numéricos são gerados pelos scripts.
