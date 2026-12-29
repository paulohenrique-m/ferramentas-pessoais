# logscope

Agrupa linhas de log por padrão e mostra os mais frequentes. Em vez de milhares de linhas quase iguais, você vê poucos padrões com a contagem de cada um.

> **Escopo:** ferramenta de uso pessoal, para analisar os logs que eu indico explicitamente. Lê apenas os arquivos passados na linha de comando (ou a entrada padrão) e não envia nada para fora da máquina.

## Visão geral

| Recurso | Descrição |
|---|---|
| Agrupamento por padrão | Valores variáveis (números, IPs, UUIDs, timestamps, hashes) viram marcadores, e linhas parecidas são somadas |
| Níveis | Reconhece DEBUG, INFO, WARN, ERROR e FATAL, com aliases (`WARNING`, `CRITICAL`) |
| Formatos | Texto livre e JSON por linha (campos `level`/`severity` e `msg`/`message`) |
| Filtros | Por nível mínimo (`--level`) e por expressão regular (`--pattern`) |
| Entrada | Arquivo ou entrada padrão (`-`), para usar com pipes |
| Saída | Texto para leitura ou JSON (`--json`), com a mensagem original da primeira ocorrência de cada grupo |

## Requisitos

- Python 3.14
- [uv](https://docs.astral.sh/uv/) (opcional; o pacote não tem dependências externas)

## Uso

```bash
cd logscope
uv run logscope examples/app.log --level error --top 5
```

Saída real com o log de exemplo incluído no projeto:

```text
10 linhas analisadas, 2 padrões distintos

  1. [     3] ERROR  User <NUM> failed login from <IP>
  2. [     2] ERROR  db timeout after <NUM>s
```

Outros exemplos:

```bash
uv run logscope app.log                        # top 10 de todos os níveis
uv run logscope app.log --pattern "timeout"    # só linhas que casam com a regex
uv run logscope app.log --json                 # saída estruturada
cat app.log | uv run logscope - --level warn   # lendo da entrada padrão
```

## Como funciona

1. Cada linha é interpretada. Linhas que começam com `{` são tratadas como JSON; as demais, como texto.
2. O nível é detectado e normalizado, então `WARNING` vira `WARN` e `CRITICAL` vira `FATAL`.
3. Um timestamp no início da linha é removido, assim como o próprio nível, que já faz parte da chave do grupo.
4. Valores variáveis são trocados por marcadores:

| Marcador | Exemplo de entrada | Resultado |
|---|---|---|
| `<UUID>` | `3f2b8c1a-1111-4222-8333-444455556666` | `<UUID>` |
| `<IP>` | `10.0.0.5:8080` | `<IP>` |
| `<HEX>` | hash com 16 ou mais caracteres hexadecimais | `<HEX>` |
| `<TS>` | `2026-01-02T10:00:00Z` | `<TS>` |
| `<NUM>` | `1234`, `30s`, `1200ms` | `<NUM>`, `<NUM>s`, `<NUM>ms` |

5. Linhas com o mesmo nível e o mesmo template entram no mesmo grupo. Os grupos são ordenados pela contagem.

## Segurança

Logs costumam conter credenciais, tokens, e-mails e identificadores de usuários. Por isso:

- A ferramenta não grava nada em disco e não faz conexões de rede.
- A saída `--json` inclui, em cada grupo, a mensagem original da primeira ocorrência (`example`), já sem o timestamp inicial e sem o nível, mas com os valores reais (números, IPs, nomes). Não compartilhe esse JSON sem revisar o conteúdo.
- Os templates também podem preservar texto sensível que não seja número, como um nome de usuário dentro de uma mensagem.

## Limitações

- A substituição é por regras, não por aprendizado. Duas mensagens que diferem por um nome (por exemplo, `slow query on usuarios` e `slow query on pedidos`) continuam em grupos separados.
- Com `--level`, linhas sem nível reconhecível são descartadas. Se o seu log não usa essas palavras, o filtro vai esvaziar a saída.
- Stack traces de várias linhas são contadas linha a linha, não como um único evento.

## Desenvolvimento

```bash
uv run pytest
```

A suíte cobre a normalização de templates, a detecção de nível, o JSON por linha, os filtros e a CLI (arquivo, entrada padrão e arquivo inexistente).

## Estrutura

```
examples/app.log             log de exemplo usado neste README
src/logscope/
  core.py                    detecção de nível, templates e agrupamento
  cli.py                     interface de linha de comando
  __init__.py                ponto de entrada `main`
tests/test_core.py           testes automatizados
```
