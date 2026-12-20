# Como funciona o RAG

RAG (geração aumentada por recuperação) responde perguntas sobre documentos que o modelo não viu no treinamento. O fluxo tem duas fases. Na indexação, os documentos são divididos em chunks, cada chunk é convertido em um vetor por um modelo de embedding e os vetores são guardados em um índice. Na consulta, a pergunta também vira um vetor, o índice devolve os chunks mais próximos pela similaridade do cosseno, e esses chunks são colocados no prompt junto com a pergunta.

O tamanho do chunk é uma troca. Chunks pequenos são precisos, mas perdem contexto. Chunks grandes preservam o contexto, porém diluem o assunto e consomem mais da janela do modelo. A sobreposição (overlap) entre chunks consecutivos evita que uma resposta fique cortada na fronteira.

Quando a resposta sai errada, é preciso separar duas causas: o retriever não trouxe o trecho certo, ou o trouxe e o modelo não o usou bem. Inspecionar os chunks recuperados e o prompt final mostra de que lado está a falha.

Métricas de retrieval como recall@k, MRR e nDCG medem se os documentos relevantes aparecem entre os primeiros resultados e em que posição, sem depender do modelo de geração.
