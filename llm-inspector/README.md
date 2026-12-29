# llm-inspector

Proxy transparente para o Ollama que registra cada chamada de geração e mostra, em um dashboard, latência por percentil, tempo até o primeiro token, tokens por segundo e chamadas de ferramenta.

> **Escopo:** ferramenta de uso pessoal, para observar os modelos locais que eu uso nesta máquina. Ela guarda prompts e respostas completos no banco local (`data/requests.db`). Nada é enviado para fora da máquina.

## Visão geral

| Recurso | Descrição |
|---|---|
| Proxy transparente | Repassa todas as requisições ao Ollama sem alterá-las |
| Métricas por chamada | Duração total, tempo até o primeiro byte, carregamento do modelo, tokens e tokens/s |
| Percentis | p50, p95 e p99 por modelo, pelo método nearest-rank |
| Chamadas de ferramenta | Nome e argumentos das ferramentas chamadas pelo modelo |
| Detalhe | Corpo da requisição e texto gerado, para cada chamada |
| Benchmark | Página do dashboard com a taxa de acerto por modelo, gravada pelo `model_benchmark` do [llm-lab](../llm-lab/) |
| Armazenamento | SQLite local, em `data/requests.db` |

## Roadmap

| Fase | Descrição | Estado |
|---|---|---|
| 1 | Proxy, armazenamento e dashboard de latência e tokens/s | Implementada |
| 2 | Explorador de tokens com probabilidade e alternativas (logprobs) | Planejada: [#17](https://github.com/paulohenrique-m/ferramentas-pessoais/issues/17) |
| 3 | Logit lens e atenção com `transformers` | Opcional. A API do Ollama não expõe esses dados |

## Requisitos

- Python, com o ambiente virtual criado na pasta do projeto
- [Ollama](https://ollama.com) em execução em `http://127.0.0.1:11434`
- Um cliente que aponte para o proxy, como o opencode

## Instalação

```powershell
cd ferramentas-pessoais\llm-inspector
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Uso

Em dois terminais, a partir da pasta do projeto:

```powershell
# Terminal 1: proxy na porta 11435
.\.venv\Scripts\python.exe -m uvicorn proxy.app:app --port 11435

# Terminal 2: dashboard na porta 8501, somente nesta máquina
.\.venv\Scripts\python.exe -m streamlit run dashboard\Home.py --server.address 127.0.0.1
```

Depois, abra `http://127.0.0.1:8501`.

> **Atenção:** sem `--server.address 127.0.0.1`, o Streamlit escuta em todas as interfaces de rede e expõe prompts e respostas a outras máquinas. A correção definitiva está na issue [#4](https://github.com/paulohenrique-m/ferramentas-pessoais/issues/4).

## Configuração

Configure o cliente para usar o proxy, em vez do Ollama diretamente. No opencode, troque o `baseURL` do provedor Ollama de `http://127.0.0.1:11434` para `http://127.0.0.1:11435`. Se o provedor usar a API compatível com OpenAI, mantenha o sufixo `/v1`.

O proxy repassa qualquer caminho. As variáveis abaixo são opcionais:

| Variável | Padrão | Descrição |
|---|---|---|
| `LLM_INSPECTOR_UPSTREAM` | `http://127.0.0.1:11434` | Endereço do Ollama |
| `LLM_INSPECTOR_DB` | `data/requests.db` | Caminho do arquivo SQLite |

## Métricas

| Campo | Definição | Fonte |
|---|---|---|
| `total_ms` | Do envio da requisição até o fim da resposta | Medido pelo proxy |
| `ttft_ms` | Até o primeiro byte da resposta. Inclui o processamento do prompt | Medido pelo proxy |
| `load_ms` | Tempo de carregamento do modelo | Ollama (`load_duration`) |
| `prompt_tokens` | Tokens do prompt | Ollama (`prompt_eval_count`) ou `usage` |
| `completion_tokens` | Tokens gerados | Ollama (`eval_count`) ou `usage` |
| `tokens_per_s` | Velocidade de geração | `eval_count / eval_duration`, informado pelo Ollama |

Algumas observações:

- **Percentis** usam o método nearest-rank sobre as requisições filtradas. Percentis não são médias: não calcule a média de percentis de períodos ou modelos diferentes.
- **Amostras pequenas** tornam p95 e p99 pouco confiáveis. Com poucas requisições, eles são simplesmente o maior valor observado.
- **`tokens_per_s`** só existe nas rotas nativas do Ollama (`/api/*`). Nas rotas `/v1`, o Ollama informa apenas `usage`, então o campo fica vazio (issue [#12](https://github.com/paulohenrique-m/ferramentas-pessoais/issues/12)).
- **`ttft_ms`** mede o primeiro byte, não o primeiro conteúdo. Em modelos com raciocínio, o primeiro byte pode ser um token de raciocínio.

## Benchmark de modelos

O banco também guarda a tabela `benchmark_runs`, preenchida pelo mini-benchmark do [llm-lab](../llm-lab/). Cada linha é um prompt fixo executado em um modelo, com o resultado da checagem por regra (`passed`), a latência e a velocidade. A página **Benchmark** do dashboard mostra a taxa de acerto por modelo e tipo de tarefa e lista as falhas.

```powershell
# a partir de llm-lab (grava neste banco automaticamente quando a pasta llm-inspector está ao lado)
python -m model_benchmark -m gpt-oss:20b qwen2.5:7b
```

## Endpoints gravados

Somente estas chamadas de geração são registradas, com corpo e resposta:

- `POST /api/chat`
- `POST /api/generate`
- `POST /v1/chat/completions`
- `POST /v1/completions`

As demais chamadas são repassadas sem gravação.

## Segurança

- **O que é gravado:** prompts, respostas completas, argumentos de ferramentas e o histórico de conversa em cada requisição. Não há redação de dados sensíveis nem prazo de retenção (issue [#14](https://github.com/paulohenrique-m/ferramentas-pessoais/issues/14)).
- **Onde fica:** em `data/requests.db`. A pasta `data/` e os arquivos `*.db` estão no `.gitignore`.
- **Rede:** o proxy escuta em `127.0.0.1`. O dashboard só escapa desse limite se for iniciado sem `--server.address` (issue [#4](https://github.com/paulohenrique-m/ferramentas-pessoais/issues/4)).
- **Logs:** os arquivos `data-*.err` guardam a saída do uvicorn e do Streamlit. Eles ainda não estão no `.gitignore` (issue [#11](https://github.com/paulohenrique-m/ferramentas-pessoais/issues/11)).

## Limitações conhecidas

- Falha ao gravar no banco pode interromper a resposta ao cliente ([#3](https://github.com/paulohenrique-m/ferramentas-pessoais/issues/3)).
- Percentis podem retornar `nan` quando há valores nulos ([#5](https://github.com/paulohenrique-m/ferramentas-pessoais/issues/5)).
- Respostas longas, acima de cerca de 14 mil tokens, podem perder as métricas finais ([#6](https://github.com/paulohenrique-m/ferramentas-pessoais/issues/6)).
- O raciocínio de modelos como o gpt-oss não é gravado ([#7](https://github.com/paulohenrique-m/ferramentas-pessoais/issues/7)).
- Erros dentro do stream e requisições abortadas aparecem como sucesso ([#8](https://github.com/paulohenrique-m/ferramentas-pessoais/issues/8)).
- Chamadas de ferramenta em streaming podem ser gravadas em fragmentos ([#9](https://github.com/paulohenrique-m/ferramentas-pessoais/issues/9)).
- O dashboard mostra horários em UTC, a contagem pode aparecer como decimal e usa uma API depreciada do Streamlit ([#10](https://github.com/paulohenrique-m/ferramentas-pessoais/issues/10)).

## Desenvolvimento

O projeto ainda não tem testes automatizados (issue [#11](https://github.com/paulohenrique-m/ferramentas-pessoais/issues/11)). Para validar uma alteração, rode o proxy e faça uma chamada de teste pelo cliente, depois confira o registro no dashboard.

## Estrutura

```
proxy/app.py          proxy FastAPI: repassa as requisições e grava as métricas
db.py                 armazenamento SQLite (tabelas requests e benchmark_runs) e cálculo de percentis
dashboard/Home.py     dashboard Streamlit (latência, tokens/s, ferramentas)
dashboard/pages/      páginas extras do dashboard; 1_Benchmark.py mostra os resultados do llm-lab
requirements.txt      dependências
data/                 banco SQLite (ignorado pelo Git)
```
