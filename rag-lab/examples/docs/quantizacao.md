# Quantização de modelos

Quantizar é guardar os pesos do modelo com menos bits. Um modelo em FP16 usa 16 bits por peso; em Q8_0 usa cerca de 8,5 bits; em Q4_K_M, cerca de 4,9 bits. Com isso um modelo de 8 bilhões de parâmetros cai de 16 GB para aproximadamente 4,6 GB, e cabe em placas de vídeo menores.

A economia tem um custo: quanto menos bits, maior a perda de qualidade medida em perplexidade. Q8_0 é praticamente indistinguível do original, Q5_K_M e Q4_K_M são o ponto de equilíbrio mais usado, e abaixo de Q3 a degradação passa a ser perceptível em raciocínio e em código.

Os formatos K (Q4_K_M, Q5_K_M) agrupam os pesos em blocos com escalas próprias e guardam alguns tensores mais sensíveis com mais precisão. Por isso o arquivo é um pouco maior do que o número no nome sugere.

A quantização também acelera a geração. Como gerar um token exige ler todos os pesos da memória, e a largura de banda da VRAM é o gargalo, menos bytes por peso significam mais tokens por segundo.
