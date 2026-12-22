# rag-lab

Ferramentas para entender e depurar pipelines de RAG locais. Inclui um pipeline mínimo (`rag_core`) para experimentar, mas as ferramentas aceitam qualquer retriever que tenha `search(query, k) -> list[Hit]`.

## Módulos

| Módulo | O que faz |
|---|---|
| `rag_core` | Pipeline mínimo: carrega `.txt`/`.md`/`.pdf`, divide em chunks com overlap, gera embeddings (Ollama ou hashing offline) e busca por cosseno |
| `rag_eval` | Avalia o retrieval com `recall@k` e `MRR` a partir de perguntas com os documentos esperados; aceita um retriever ou listas já recuperadas |
| `rag_debugger` | Para uma pergunta, mostra os chunks recuperados com score, posição no documento (página e offset) e ordem do ranking, o prompt completo enviado ao modelo e, com `--expect`, se a falha está na busca ou na geração |

## Uso

```bash
cd rag-lab
pip install -e ".[pdf,dev]"
python -m rag_debugger --docs examples/docs -q "quanta memória o KV cache usa?" -k 4
python -m rag_debugger --docs examples/docs -q "quanta memória o KV cache usa?" --prompt --expect kv-cache.md
python -m rag_debugger --docs examples/docs -q "..." --generate qwen2.5:7b   # também pede a resposta ao Ollama
python -m rag_eval --docs examples/docs --questions examples/questions.json -k 1 3 5 --details
python -m pytest
```

Embeddings: `--embedder hash` (padrão, offline, só casa palavras iguais) ou `--embedder ollama:nomic-embed-text` (semântico; exige o modelo baixado no Ollama).

`examples/docs/` traz um pequeno corpus em português sobre tokens, KV cache, quantização, RAG e sampling, usado nos exemplos e nos testes.
