# Tokens e janela de contexto

Um modelo de linguagem não lê caracteres nem palavras: ele lê tokens, pedaços de texto definidos pelo tokenizer. Em português, uma palavra comum costuma gastar de um a três tokens, e palavras raras, nomes próprios e código gastam mais. Emojis podem ocupar vários tokens porque são divididos em bytes.

A janela de contexto é o número máximo de tokens que o modelo consegue considerar de uma vez, somando o prompt inteiro (mensagem de sistema, histórico, documentos recuperados e a pergunta) e a resposta que ele vai gerar. Se o prompt ocupa 7.000 tokens de uma janela de 8.192, restam apenas 1.192 tokens para a resposta.

O chat template também consome tokens. Marcadores como <|im_start|> e <|eot_id|> são adicionados em volta de cada mensagem e contam no total. Por isso contar tokens só do texto do usuário subestima o uso real do contexto.

Contar tokens com o tokenizer errado dá números errados: o mesmo texto rende quantidades diferentes de tokens no Llama, no Qwen e no GPT. Para planejar o contexto, use o tokenizer do modelo que será executado.
