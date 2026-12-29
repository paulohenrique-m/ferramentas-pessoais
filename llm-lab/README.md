# llm-lab

Experimentos para entender LLMs locais na prática: quantos tokens um prompt gasta, quanta VRAM um modelo precisa, como modelos diferentes respondem à mesma tarefa e o que muda com `temperature`, `top_p` e `top_k`.

## Módulos

| Módulo | O que faz |
|---|---|
| `model_benchmark` | Roda um conjunto fixo de prompts (extração JSON, resposta exata, regex) em vários modelos do Ollama, verifica cada resposta por regra (JSON válido, igualdade exata, regex) e grava os resultados no banco do `llm-inspector` |
| `sampling_playground` | Compara lado a lado as respostas de um prompt variando `temperature`, `top_p` e `top_k` em chamadas paralelas ao Ollama (mesma semente em todas as colunas) e mostra as probabilidades de cada token gerado (`logprobs`, com até 20 alternativas) |
| `vram_calculator` | Estima a VRAM de um modelo (pesos por quantização + KV cache + buffer) e compara com o valor medido pelo `pc-monitor` |
| `tokenization_explorer` | Conta tokens de um texto (tiktoken ou HuggingFace), mostra os tokens por parte de um prompt de chat (system, user, assistant e template) e quanto resta de uma janela de 4k, 8k ou 32k |

## Requisitos

- Python 3.11 ou mais novo
- [Ollama](https://ollama.com) em `http://127.0.0.1:11434` para `model_benchmark`, `sampling_playground` e `vram_calculator compare`
- Para `vram_calculator compare`: o [pc-monitor](../pc-monitor/) rodando em `http://127.0.0.1:8765` (usa o `/api/snapshot` dele)
- Para gravar o benchmark no dashboard: a pasta [llm-inspector](../llm-inspector/) ao lado desta
- `tokenization_explorer` precisa de `tiktoken` (extra `tokens`) ou `transformers` (extra `hf`); o tiktoken baixa o vocabulário na primeira execução

## Uso

```bash
cd llm-lab
pip install -e ".[tokens,dev]"
python -m tokenization_explorer "Olá, mundo!" --show-tokens
python -m tokenization_explorer chat --system "Seja breve." --user "O que é um token?" --template llama3
python -m vram_calculator weights --model qwen2.5-14b --vram 16
python -m vram_calculator estimate --model llama3.1-8b --quant Q4_K_M --context 8192 --vram 16
python -m vram_calculator compare   # com o pc-monitor rodando e um modelo carregado no Ollama
python -m model_benchmark -m qwen2.5:7b llama3.1:8b --repeats 2 --out out/bench.json   # exige o Ollama rodando; grava no llm-inspector
python -m sampling_playground -m gpt-oss:20b -p "Escreva um slogan para uma cafeteria." -t 0 0.7 1.3 --think low
python -m sampling_playground -m gpt-oss:20b -p "Complete: o céu é" -t 0 1.4 --think low --logprobs 5 --html out/sampling.html
python -m pytest
```

O `pip install -e` é opcional: dentro da pasta `llm-lab`, os módulos já rodam com `python -m <módulo>`; a instalação só serve para usá-los de outras pastas.

## Benchmark: onde os resultados ficam

`model_benchmark` grava cada execução na tabela `benchmark_runs` do banco do [llm-inspector](../llm-inspector/) (a página **Benchmark** do dashboard mostra a taxa de acerto por modelo). Se a pasta `llm-inspector` não estiver ao lado, grava em `llm-lab/data/benchmark.db`.

| Opção | Efeito |
|---|---|
| `--no-save` | Não grava no banco (só mostra e, com `--out`, salva o JSON) |
| `--db ARQUIVO` | Força um SQLite local em vez do banco do llm-inspector |
| `--think low` | Nível de raciocínio, para modelos que suportam (ex.: `gpt-oss`); sem isso o raciocínio pode consumir todos os tokens |

As checagens exigem que a resposta seja *só* o que foi pedido: texto extra, mesmo correto, reprova. O conjunto tem 8 tarefas, então uma tarefa vale 12,5 pontos percentuais; trate a taxa de acerto como indicação, não como ranking.

## Limitações do `vram_calculator`

- Só conhece 10 modelos (`python -m vram_calculator weights --help` lista os nomes). Para outros, use `weights --params N`.
- Os bits por peso de cada quantização são médias aproximadas do arquivo GGUF, com erro típico de poucos por cento.
- O buffer de computação (0,5 GiB por padrão) é uma estimativa; é o termo mais incerto da conta. Ajuste com `--compute`.
- Modelos MoE e com atenção por janela deslizante (como o `gpt-oss`) não seguem a fórmula de KV cache usada aqui, então não estão nos presets.

O backend se escolhe com `--tokenizer`: `tiktoken:cl100k_base` (padrão), `tiktoken:o200k_base` ou `hf:<modelo do HuggingFace>`.

> **Atenção à contagem do template:** os marcadores (`<|im_start|>`, `<|eot_id|>`...) só contam como 1 token se o tokenizer os conhecer. O `tiktoken:cl100k_base` não conhece os do Llama 3 nem do Qwen e os quebra em vários pedaços, o que infla a linha `template`. Para o número exato, use o tokenizer do próprio modelo: `-t hf:Qwen/Qwen2.5-7B-Instruct`.

> **Como ler os `logprobs`:** o Ollama informa a distribuição bruta do modelo em cada passo, que é a mesma para qualquer `temperature`, `top_k` ou `top_p` (verificado com `gpt-oss:20b`: probabilidades idênticas com T=0, 0,5 e 1). O sampling só decide qual token dessa distribuição é sorteado. Por isso o playground mostra a probabilidade do token escolhido e das alternativas, e marca com `*` os tokens em que o sorteio não pegou o mais provável. Em modelos com raciocínio (gpt-oss), os tokens de raciocínio ficam de fora por padrão (`--all-tokens` os inclui).
