# Sampling: temperature, top_p e top_k

A cada passo o modelo produz uma distribuição de probabilidade sobre todos os tokens do vocabulário, e o sampling decide qual deles será emitido.

A temperature reescala essa distribuição. Valores baixos, próximos de 0, concentram a probabilidade no token mais provável e deixam a saída quase determinística. Valores acima de 1 achatam a distribuição e tornam a saída mais variada e mais sujeita a erros.

O top_k limita a escolha aos k tokens mais prováveis. O top_p, ou nucleus sampling, mantém o menor conjunto de tokens cuja probabilidade acumulada chega a p, de modo que o número de candidatos se adapta à confiança do modelo: poucos quando ele tem certeza, muitos quando está em dúvida.

Para tarefas com resposta exata, como extração em JSON, use temperature baixa. Para escrita criativa, valores entre 0,7 e 1,0 com top_p em torno de 0,9 são comuns. Os logprobs revelam a probabilidade que o modelo atribuiu a cada token escolhido e às alternativas, o que ajuda a enxergar onde ele hesitou.
