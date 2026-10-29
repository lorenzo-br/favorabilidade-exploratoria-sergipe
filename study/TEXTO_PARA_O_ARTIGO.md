# Trechos sugeridos para o manuscrito

Os parágrafos abaixo descrevem a execução experimental desta pasta. Devem ser incorporados ao manuscrito somente depois da revisão do limite espacial, das posições e dos registros repetidos. O texto não deve ser combinado com figuras ou métricas de outra execução.

## Metodologia — tratamento dos intervalos amostrados

A espessura de cada intervalo amostrado foi calculada pela diferença absoluta entre as profundidades de base e topo registradas. Nos casos em que a base estava ausente ou coincidia com o topo, a espessura foi estimada por um regressor Random Forest, ajustado com intervalos de espessura conhecida e com pelo menos um resultado de S1 ou S2 disponível. Foram utilizados como atributos a profundidade do topo e as coordenadas projetadas do poço. O regressor foi configurado com 300 árvores, tamanho mínimo de duas amostras por folha e semente 42. Após a estimativa, a base do intervalo foi definida pela soma do topo e da espessura estimada. Os intervalos com base medida e espessura não nula mantiveram seus valores registrados. Registros sem topo ou coordenadas utilizáveis não receberam estimativa. A atribuição estratigráfica e a integração geoquímica foram realizadas após o preenchimento.

Na validação espacial do fluxo, as referências estratigráficas, o regressor de espessura, os controles geoquímicos, as superfícies GPR, a acessibilidade de carga e a ponderação foram reconstruídos para cada conjunto de treinamento. Os identificadores dos poços de teste foram excluídos dos controles e das referências usados na respectiva divisão. Os conjuntos de teste foram definidos por cinco grupos de blocos de 15 × 15 km, sem aplicação de uma faixa de exclusão entre treinamento e teste. O regressor utilizado para a espessura e o classificador utilizado para gerar o escore de favorabilidade correspondem a ajustes distintos.

## Resultados — espessura estimada

O conjunto de ajuste do regressor de espessura reuniu nove intervalos com topo e base registrados em quatro poços. Desses intervalos, sete foram atribuídos à Formação Muribeca e dois à Formação Coqueiro Seco. Após a imputação e a atribuição estratigráfica, 2.411 dos 2.442 registros elegíveis apresentaram base estimada. Os registros podem incluir observações repetidas entre planilhas e não representam necessariamente amostras independentes. As espessuras imputadas nos registros elegíveis variaram de 5,32 a 9,24 m, com mediana de 7,32 m.

Em uma avaliação do regressor com exclusão de um poço por rodada, o erro absoluto médio dos nove intervalos medidos foi de 4,08 m. A seleção estratigráfica dos intervalos usados nesse teste foi realizada antes da separação dos poços, com as tabelas disponíveis para a base completa. Esse resultado, portanto, caracteriza apenas o teste do regressor sobre os intervalos selecionados e não constitui uma avaliação independente de toda a etapa de seleção estratigráfica. O número de poços com espessura conhecida restringe a avaliação da capacidade de generalização. Na validação espacial do fluxo, os modelos de espessura foram ajustados com dois a quatro poços por divisão; em uma divisão, os intervalos medidos de treinamento foram atribuídos apenas à Formação Muribeca.

## Resultados e discussão — fluxo de favorabilidade

O fluxo foi avaliado em 246 poços classificados, incluindo 39 descobertas e 207 poços secos sem indícios. A agregação das predições dos cinco grupos de teste resultou em ROC-AUC de 0,603 e average precision de 0,278, com prevalência de descobertas de 0,159. Na ordenação dos poços pelos escores de teste, 92 dos 246 poços compreenderam 20 das 39 descobertas. O escore representa uma ordenação produzida pelo classificador e não foi calibrado como probabilidade de descoberta.

A interpretação desses resultados depende da qualidade dos dados de entrada e da distribuição dos controles. Entre os registros elegíveis cuja espessura foi imputada, 39,8% apresentam topo fora da faixa observada nos intervalos usados para ajustar o regressor. A imputação pontual não representa a incerteza associada à ausência das bases das amostras. Os dados também incluem registros com os mesmos campos de poço, topo, base, S1 e S2 em mais de uma planilha; a identificação de amostras repetidas requer revisão das fontes. Essas condições podem afetar a integração geoquímica, as superfícies interpoladas e o escore obtido.

As coordenadas geográficas dos controles geoquímicos foram projetadas para SIRGAS 2000/UTM 24S. Dois poços apresentaram discrepâncias superiores a 1 km entre as coordenadas da planilha e as do cadastro de poços e foram excluídos dos controles geoquímicos e das referências estratigráficas até revisão; ambos foram mantidos na população de classificação. As diferenças de coordenadas e os critérios de compatibilização devem ser documentados com os metadados das fontes.

## Delimitação cartográfica — pendente de confirmação

Os mapas desta execução utilizam um recorte operacional derivado de arquivo existente no projeto. Sua correspondência com um limite oficial da bacia não foi estabelecida. O recorte foi aplicado à apresentação dos resultados e aos rasters exportados após os cálculos na grade retangular. A delimitação deve ser substituída ou validada com uma feição geológica apropriada à área de estudo antes da versão de publicação.

## Referências para conferir na bibliografia

Breiman, L. (2001). Random forests. *Machine Learning*, 45, 5–32. https://doi.org/10.1023/A:1010933404324

Stekhoven, D. J., & Bühlmann, P. (2012). MissForest—non-parametric missing value imputation for mixed-type data. *Bioinformatics*, 28(1), 112–118. https://doi.org/10.1093/bioinformatics/btr597

O segundo trabalho fundamenta o uso de florestas na imputação, mas seu método iterativo missForest não é o algoritmo implementado aqui. O estudo atual utiliza um único regressor supervisionado para a espessura.
