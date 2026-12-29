# pc-monitor

Painel web local para observar o consumo de CPU, memória, swap, GPU e VRAM da estação de trabalho, agrupado por projeto, serviço de IA e container.

> **Escopo:** ferramenta de uso pessoal, criada para a análise dos meus próprios projetos e da IA local rodando nesta máquina. Não coleta dados de outros computadores nem de outros usuários.

## Visão geral

O objetivo é identificar, antes que o sistema trave, qual processo está pressionando a VRAM ou a RAM, principalmente durante o uso de modelos locais (Ollama e OpenCode).

| Recurso | Descrição |
|---|---|
| Métricas do sistema | CPU, RAM, swap (incluindo taxa de troca ativa), disco, uso e temperatura da GPU, VRAM |
| IA local | Modelo carregado no Ollama, divisão entre GPU e CPU/RAM, tamanho do contexto e tempo até descarregar |
| Agrupamento | Processos agrupados por projeto, IA, editor, navegador e Docker, com detalhamento por PID, VRAM e threads |
| Containers | Nome, projeto do Compose, CPU e RAM por container |
| Histórico | Gráficos dos últimos 30 minutos, empilhados por grupo, com o total da máquina como referência |
| Alertas | Aviso no painel e notificação do desktop (VRAM alta, pouca RAM, swap ativo, modelo fora da GPU, temperatura da GPU e CPU sustentada acima do limite) |
| Registro | CSV diário em `data/`, gravado a cada leitura, para análise posterior a um travamento |

## Requisitos

- Linux com Python 3.14 e [uv](https://docs.astral.sh/uv/)
- GPU NVIDIA com driver instalado (leitura via NVML); sem GPU, o painel funciona sem as métricas de VRAM
- Ollama em `127.0.0.1:11434` (opcional)
- Docker (opcional; veja [Acesso ao Docker](#acesso-ao-docker))

## Uso

```bash
cd pc-monitor
uv run pc-monitor
```

Abra <http://127.0.0.1:8765>. O consumo do próprio monitor aparece no canto superior direito (cerca de 0,1% de CPU e 100 MB de RAM nas medições feitas).

## API

O servidor também expõe os dados para outras ferramentas, sempre em `127.0.0.1`:

| Rota | Descrição |
|---|---|
| `GET /api/snapshot` | Última leitura (sistema, GPU, Ollama, Docker e grupos), em JSON. O `vram_calculator compare` do [llm-lab](../llm-lab/) usa `ollama.models[].size_vram` e `context_length` daqui |
| `GET /api/history` | Pontos do histórico em memória (janela de `history_min`) |
| `WS /ws` | Atualizações ao vivo, só para a página do painel (recusa outras origens) |

## Configuração

Toda a configuração está em [config.toml](config.toml):

- **`[alerts]`**: limites dos alertas, notificações e intervalo mínimo entre repetições.
- **`[server]`**: host, porta, intervalo de coleta, janela do histórico e gravação do CSV.
- **`[[group]]`**: regras de agrupamento. A primeira regra que casar prevalece. Os critérios são nome do processo, trecho da linha de comando, diretório de trabalho, projeto do Compose ou usuário. O campo `slot` fixa a cor do grupo.

Para acompanhar um novo projeto, basta duplicar um bloco `[[group]]` e ajustar nome e diretórios.

## Acesso ao Docker

A leitura dos containers usa o socket `/var/run/docker.sock`, o que exige que o usuário pertença ao grupo `docker`:

```bash
sudo usermod -aG docker $USER
# encerre e reinicie a sessão para aplicar
docker ps   # deve funcionar sem sudo
```

> **Atenção:** pertencer ao grupo `docker` equivale a ter acesso root à máquina. Quem acessa o socket pode iniciar um container com o sistema de arquivos do host montado e alterá-lo livremente, e isso passa a valer para qualquer programa executado por este usuário.
>
> **Decisão:** o risco foi aceito por se tratar de um ambiente de desenvolvimento local, sem exposição de rede.
>
> **Reversão:** `sudo gpasswd -d $USER docker`, seguido de novo login.

Sem essa permissão o painel continua operando: os processos dos containers são identificados pelo cgroup, porém sem nome e projeto, e a seção exibe o aviso "sem permissão no Docker".

## Segurança

As linhas de comando dos processos podem conter credenciais, por isso o acesso é restrito:

- O servidor escuta apenas em `127.0.0.1`.
- Requisições com cabeçalho `Host` diferente de `127.0.0.1` ou `localhost` são recusadas (proteção contra DNS rebinding).
- O WebSocket só aceita conexões originadas da própria página do painel, o que impede que outros sites abertos no navegador leiam os dados.

## Desenvolvimento

```bash
uv run pytest
```

A suíte cobre o agrupamento de processos, as regras de alerta, o histórico e CSV e as restrições de acesso do servidor.

## Estrutura

```
config.toml                  limites, servidor e regras de grupos
src/pc_monitor/
  collector.py               sistema (psutil), GPU (NVML), Ollama, Docker e processos
  groups.py                  classificação dos processos em grupos
  alerts.py                  regras de alerta e notificações (notify-send)
  history.py                 histórico em memória e CSV diário
  app.py                     servidor FastAPI e WebSocket
  static/                    interface (HTML, CSS e JavaScript, sem dependências externas)
tests/                       testes automatizados
data/                        CSVs gerados (ignorado pelo git)
```
