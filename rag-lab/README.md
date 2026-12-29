# rag-lab

Ferramentas para entender e depurar pipelines de RAG locais. Inclui um pipeline mínimo (`rag_core`) para experimentar, mas as ferramentas aceitam qualquer retriever que tenha `search(query, k) -> list[Hit]`.

## Módulos

| Módulo | O que faz |
|---|---|
| `rag_core` | Pipeline mínimo: carrega `.txt`/`.md`/`.pdf`, divide em chunks com overlap, gera embeddings (Ollama ou hashing offline) e busca por cosseno |
| `embed_viz` | Projeta os embeddings dos chunks em 2D (PCA ou UMAP), agrupa em clusters e plota a posição da pergunta e dos chunks recuperados no mesmo espaço para mostrar por que uma busca pode ter errado |
| `rag_eval` | Avalia o retrieval com `recall@k`, `MRR` e `nDCG@k` (com graus de relevância) e compara tamanhos de chunk, overlap e modelos de embedding em uma tabela |
| `rag_debugger` | Para uma pergunta, mostra os chunks recuperados com score, posição no documento (página e offset) e ordem do ranking, o prompt completo enviado ao modelo e, com `--expect`, se a falha está na busca ou na geração |

## Requisitos

- Python 3.11 ou mais novo
- Extras: `pdf` (leitura de PDF, `pypdf`), `viz` (`scikit-learn`, `umap-learn`, `matplotlib`, para `embed_viz`) e `dev` (`pytest`)
- [Ollama](https://ollama.com) só se usar `--embedder ollama:...` ou `--generate`; o embedder `hash` roda offline
- O primeiro uso do UMAP leva alguns segundos (compilação do numba)

## Uso

```bash
cd rag-lab
pip install -e ".[pdf,viz,dev]"
python -m rag_debugger --docs examples/docs -q "quanta memória o KV cache usa?" -k 4
python -m rag_debugger --docs examples/docs -q "quanta memória o KV cache usa?" --prompt --expect kv-cache.md
python -m rag_debugger --docs examples/docs -q "..." --generate qwen2.5:7b   # também pede a resposta ao Ollama
python -m rag_eval --docs examples/docs --questions examples/questions.json -k 1 3 5 --details
python -m rag_eval compare --docs examples/docs --questions examples/questions.json --chunk-sizes 200 400 800 --overlaps 0 50 --embedders hash hash:128
python -m embed_viz --docs examples/docs --out out/chunks_pca.png
python -m embed_viz --docs examples/docs --method umap --clusters 5 -q "o que o top_p controla?" -k 3 --expect sampling.md
python -m pytest
```

O `pip install -e` é opcional: dentro da pasta `rag-lab`, os módulos já rodam com `python -m <módulo>`. Os gráficos do `embed_viz` vão para `out/` (ignorada pelo git).

Embeddings: `--embedder hash` (padrão, offline, só casa palavras iguais) ou `--embedder ollama:nomic-embed-text` (semântico; exige o modelo baixado no Ollama).

`examples/docs/` traz um pequeno corpus em português sobre tokens, KV cache, quantização, RAG e sampling, usado nos exemplos e nos testes.

> **Cuidado ao interpretar a tabela do `compare`:** com poucas perguntas, diferenças de 1 ou 2 centésimos entre configurações são ruído (uma única pergunta muda o recall em 0,07 no conjunto de exemplo). Use o conjunto de perguntas do seu próprio corpus, com dezenas de perguntas, antes de concluir que um chunk size é melhor que outro.
