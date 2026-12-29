# dbq

Consulta de bancos de dados pelo terminal, em modo somente-leitura. Lista tabelas, procura colunas pelo nome, mostra relacionamentos, gera amostras com dados sensíveis mascarados, explica planos de execução e compara o schema de dois ambientes.

> **Escopo:** ferramenta de uso pessoal, para inspecionar bancos de desenvolvimento e homologação. Não altera dados em nenhuma circunstância: a leitura é garantida pela validação da consulta e pela própria sessão do banco.

## Visão geral

| Recurso | Descrição |
|---|---|
| Bancos suportados | PostgreSQL, MySQL/MariaDB, Oracle e SQLite, pela mesma linha de comando |
| Metadados | Tabelas, colunas, tipos, chaves primárias e estrangeiras, índices e estimativa de linhas |
| Busca | `search` procura tabelas e colunas pelo nome, sobre o cache de metadados |
| Relacionamentos | `relations` mostra para onde uma tabela aponta e quem aponta para ela |
| Amostra | `sample` traz algumas linhas com colunas sensíveis mascaradas |
| Consulta | `query` aceita só leitura, com limite de linhas e saída em tabela, JSON ou CSV |
| Plano | `explain` mostra o plano e avisa quando há varredura completa |
| Comparação | `diff` compara tabelas, colunas e tipos entre dois perfis |
| Diagrama | `erd` gera um diagrama ER em Mermaid, que pode ir direto para um README |

## Requisitos

- Python 3.14
- [uv](https://docs.astral.sh/uv/) (recomendado)
- Driver do banco que você vai usar, instalado como extra:

| Banco | Extra | Observação |
|---|---|---|
| SQLite | (nenhum) | Usa a biblioteca padrão |
| PostgreSQL | `postgres` | psycopg 3 |
| MySQL/MariaDB | `mysql` | PyMySQL |
| Oracle | `oracle` | python-oracledb em modo thin, sem Instant Client |

```bash
uv sync --extra postgres --extra mysql --extra oracle
```

## Configuração

O `dbq` procura `dbq.toml` na pasta atual e depois em `~/.config/dbq/dbq.toml`. Copie o exemplo:

```bash
cp dbq.toml.example dbq.toml
```

```toml
[profiles.local]
url_env = "LOCAL_DATABASE_URL"   # nome da variável de ambiente, não a senha

[masking]
patterns = ["matricula"]         # regex extras para mascaramento

[cache]
ttl_seconds = 600                # 0 desliga o cache de metadados
```

A connection string fica na variável de ambiente:

```powershell
$env:LOCAL_DATABASE_URL = "postgresql://leitor:senha@localhost:5432/app"
```

Formatos de URL:

```text
postgresql://usuario:senha@host:5432/banco
mysql://usuario:senha@host:3306/banco
oracle://usuario:senha@host:1521/?service_name=XEPDB1
sqlite:///caminho/para/arquivo.db
```

Sem `--profile`, a ferramenta usa a variável `DATABASE_URL`.

## Uso

As opções de conexão (`--profile`, `--schema`, `--refresh`, `--config`) podem ir antes ou depois do comando.

### Listar tabelas

```text
$ dbq tables --profile exemplo
clientes
itens_pedido
pedidos
produtos

$ dbq tables --profile exemplo --filter ped
itens_pedido
pedidos
```

Em bancos com muitas tabelas, a listagem mostra o limite (`--limit`, padrão 50) e avisa quantas ficaram de fora. Use `--filter` para reduzir.

### Descrever uma tabela

```text
$ dbq describe pedidos --profile exemplo
Tabela: pedidos
coluna      tipo     nulo  padrão  chave
----------  -------  ----  ------  -----
id          INTEGER  sim           PK
cliente_id  INTEGER  não           FK
criado_em   TEXT     não
status      TEXT     não   'novo'

Chaves estrangeiras:
  (cliente_id) -> clientes(id)

Índices:
  idx_pedidos_cliente (cliente_id)
```

### Procurar por nome

```text
$ dbq search email --profile exemplo
coluna   clientes.email  (TEXT)
```

### Ver relacionamentos

```text
$ dbq relations pedidos --profile exemplo
-> pedidos(cliente_id) aponta para clientes(id)
<- itens_pedido(pedido_id) aponta para pedidos(id)
```

`->` são as chaves que a tabela aponta; `<-` são as tabelas que apontam para ela.

### Amostra com mascaramento

```text
$ dbq sample clientes --n 2 --profile exemplo
(amostra limitada a 2 linhas)
id  nome        email  cpf  senha_hash  criado_em
--  ----------  -----  ---  ----------  ----------
1   Ana Souza   ***    ***  ***         2026-01-03
2   Bruno Lima  ***    ***  ***         2026-02-10
```

Colunas como `email`, `cpf`, `senha`, `token` e `cartao` aparecem com `***`. Veja a lista completa em [Segurança](#segurança).

### Consulta

```text
$ dbq query "SELECT id, nome, email FROM clientes" --format csv --profile exemplo > clientes.csv
```

- `--limit N` (padrão 100): quantas linhas trazer. Se o resultado for cortado, o aviso vai para o stderr, então o CSV ou JSON continua limpo.
- `--format table|json|csv` (padrão `table`).

### Plano de execução

```text
$ dbq explain "SELECT * FROM pedidos" --profile exemplo
2 | 0 | 216 | SCAN pedidos

AVISO: varredura completa detectada. A consulta lê a tabela inteira; considere um índice ou um filtro mais restrito.

$ dbq explain "SELECT * FROM pedidos WHERE cliente_id = 1" --profile exemplo
3 | 0 | 61 | SEARCH pedidos USING INDEX idx_pedidos_cliente (cliente_id=?)
```

`explain` aceita só `SELECT` e `WITH`. Para Oracle, não está disponível nesta versão (o plano exige escrita na `PLAN_TABLE`).

### Comparar dois ambientes

```text
$ dbq diff exemplo local
Comparando exemplo -> local
+ avaliacoes  (só em local)
+ clientes.telefone (TEXT)  (coluna só em local)
Obs.: chaves estrangeiras e índices não são comparados nesta versão.
```

`-` indica o que existe só no primeiro perfil, e `+` o que existe só no segundo.

### Diagrama ER

```text
$ dbq erd --table pedidos --profile exemplo
erDiagram
    clientes {
        INTEGER id PK
        TEXT nome
        ...
    }
    pedidos {
        INTEGER id PK
        INTEGER cliente_id FK
        ...
    }
    clientes ||--o{ pedidos : "cliente_id"
```

Sem `--table`, o diagrama traz todas as tabelas. Com `--table`, traz a tabela e seus vizinhos por chave estrangeira.

## Exemplo para testar sem servidor

Um banco SQLite de demonstração, com dados fictícios:

```bash
python examples/criar_exemplo.py
export DBQ_EXEMPLO_URL="sqlite:///$(pwd)/examples/exemplo.db"
dbq tables --profile exemplo
```

Crie um `dbq.toml` com o perfil `exemplo` (veja o `dbq.toml.example`).

## Segurança

Três camadas impedem escrita:

1. **Validação da consulta.** Só `SELECT`, `WITH`, `SHOW` e `EXPLAIN` passam. Texto entre aspas e comentários são ignorados na busca, então `SELECT 'a;b'` funciona, mas `;` fora de string é recusado. Palavras como `INSERT`, `UPDATE`, `DELETE`, `INTO`, `FOR UPDATE` e `SET` são bloqueadas, inclusive dentro de CTEs. Comentários executáveis do MySQL (`/*! ... */`) são recusados.
2. **Sessão somente-leitura no banco.** PostgreSQL e MySQL usam `READ ONLY` na sessão, Oracle na transação, e o SQLite abre o arquivo com `mode=ro` e `query_only`. Mesmo que a camada 1 falhe, o banco recusa a escrita. Isso é testado no SQLite e nos testes contra servidor.
3. **Usuário do banco.** Recomendação: use um usuário com permissão somente de leitura. As camadas acima são proteção extra, não a única.

**Mascaramento.** `sample` e `query` mascaram colunas pelo nome. A comparação é feita sem separadores, em minúsculas e **sem acentos** (os caracteres fora de `a-z` e `0-9` são descartados), então `user_email` vira `useremail`. Duas regras:

- **Contém:** `senha`, `passw`, `pwd`, `token`, `secret`, `apikey`, `credencial`, `cartao`, `cvv`. Ex.: `senha_hash` e `numero_cartao` são mascaradas.
- **Termina com** (opcionalmente seguido de dígitos): `cpf`, `cnpj`, `rg`, `email`, `telefone`, `phone`, `pin`. Ex.: `user_email` e `email2` são mascaradas, mas `telefone_fixo` não, porque não termina com `telefone`.

Padrões extras vão em `[masking]`.

Limitações do mascaramento: é baseado no nome da coluna. Uma coluna sensível com nome neutro não é detectada, e como os acentos são descartados, uma coluna chamada `cartão` (com acento) **não** é mascarada; use `cartao` ou acrescente um padrão em `[masking]`. O sufixo `rg` também casa com `org`, então pode haver falso positivo. Não há opção para desligar o mascaramento nesta versão.

**Cache.** Os metadados (nomes de tabelas, colunas e tipos, sem dados de linhas) ficam em `~/.cache/dbq` (ou em `DBQ_CACHE_DIR`), por `ttl_seconds`. Use `--refresh` para recarregar.

## Limitações

- Funções do próprio banco que tenham efeito colateral (por exemplo, funções que escrevem em arquivo) não são bloqueadas pela validação. A sessão somente-leitura impede escrita em tabelas, mas o usuário do banco deve ter permissões mínimas.
- `diff` compara tabelas, colunas, tipos e nulidade. Chaves estrangeiras e índices não entram na comparação.
- `explain` não funciona com Oracle nesta versão ([#1](https://github.com/paulohenrique-m/ferramentas-pessoais/issues/1)).
- O mascaramento não cobre dados sensíveis em colunas com nomes genéricos.
- Testado com SQLite real. PostgreSQL, MySQL e Oracle têm testes de integração, mas só rodam quando você fornece um servidor de teste (ver abaixo; o PostgreSQL real está pendente na issue [#2](https://github.com/paulohenrique-m/ferramentas-pessoais/issues/2)).

## Desenvolvimento

```bash
uv run pytest
```

Sem `uv`:

```bash
.venv\Scripts\python.exe -m pytest
```

Os testes ficam em três grupos:

- **Sem servidor:** validação de consultas, formatação, mascaramento, configuração, cache e SQL específico de cada dialeto.
- **SQLite real:** metadados, busca, relacionamentos, amostra, limite, `explain`, `erd`, `diff`, a CLI de ponta a ponta e a recusa de escrita pelo próprio banco.
- **Servidores reais:** pulados por padrão. Para rodar, defina a URL de um banco de teste, de preferência com usuário somente-leitura:

```bash
DBQ_TEST_POSTGRES_URL=postgresql://leitor:senha@localhost:5432/teste
DBQ_TEST_MYSQL_URL=mysql://leitor:senha@localhost:3306/teste
DBQ_TEST_ORACLE_URL=oracle://leitor:senha@localhost:1521/?service_name=XEPDB1
```

## Estrutura

```
dbq.toml.example             exemplo de configuração (sem senhas)
examples/criar_exemplo.py    gera um banco SQLite de demonstração
src/dbq/
  cli.py                     interface de linha de comando
  commands.py                comandos: tables, describe, search, relations, ...
  guard.py                   validação somente-leitura
  config.py                  leitura de dbq.toml e resolução de URLs
  cache.py                   cache de metadados
  masking.py                 mascaramento de colunas sensíveis
  formatting.py              tabela, JSON e CSV
  model.py                   estruturas neutras de metadados
  adapters/
    base.py                  lógica comum a todos os bancos
    registry.py              escolhe o adaptador pela URL
    postgres.py, mysql.py, oracle.py, sqlite.py
tests/                       testes automatizados
```
