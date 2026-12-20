# KV cache e memória de contexto

Durante a geração, o modelo guarda os vetores de chave (K) e valor (V) de cada token já processado, em cada camada. Esse armazenamento é o KV cache, e ele evita recalcular a atenção sobre todo o histórico a cada novo token.

O tamanho do KV cache cresce linearmente com o contexto. A conta é: 2 (K e V) vezes o número de camadas, vezes o número de cabeças KV, vezes a dimensão de cada cabeça, vezes o número de tokens de contexto, vezes os bytes por elemento. Para um modelo de 8 bilhões de parâmetros com 32 camadas e 8 cabeças KV, um contexto de 8.192 tokens em FP16 ocupa cerca de 1 GiB.

Modelos com atenção agrupada (GQA) usam poucas cabeças KV e por isso gastam bem menos memória que modelos com uma cabeça KV para cada cabeça de atenção. Também é possível quantizar o próprio cache para q8_0 ou q4_0, reduzindo a memória à custa de uma pequena perda de qualidade.

Quando o contexto é aumentado de 4.096 para 32.768 tokens, o KV cache fica oito vezes maior. É comum um modelo caber na VRAM com contexto curto e transbordar para a RAM quando o contexto cresce, o que derruba a velocidade de geração.
