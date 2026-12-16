# llm-lab

Experimentos para entender LLMs locais na prática: quantos tokens um prompt gasta, quanta VRAM um modelo precisa, como modelos diferentes respondem à mesma tarefa e o que muda com `temperature`, `top_p` e `top_k`.

## Módulos

| Módulo | O que faz |
|---|---|
| `tokenization_explorer` | Conta tokens de um texto (tiktoken ou HuggingFace) |

## Uso

```bash
cd llm-lab
pip install -e ".[tokens,dev]"
python -m tokenization_explorer "Olá, mundo!" --show-tokens
python -m pytest
```

O backend se escolhe com `--tokenizer`: `tiktoken:cl100k_base` (padrão), `tiktoken:o200k_base` ou `hf:<modelo do HuggingFace>`.
