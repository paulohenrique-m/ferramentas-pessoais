"""Cria examples/exemplo.db, um banco SQLite de demonstração (dados fictícios)."""

import sqlite3
from pathlib import Path

DESTINO = Path(__file__).with_name("exemplo.db")

SCHEMA = """
CREATE TABLE clientes (
    id INTEGER PRIMARY KEY,
    nome TEXT NOT NULL,
    email TEXT,
    cpf TEXT,
    senha_hash TEXT,
    criado_em TEXT
);
CREATE TABLE produtos (
    id INTEGER PRIMARY KEY,
    nome TEXT NOT NULL,
    preco REAL NOT NULL
);
CREATE TABLE pedidos (
    id INTEGER PRIMARY KEY,
    cliente_id INTEGER NOT NULL REFERENCES clientes(id),
    criado_em TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'novo'
);
CREATE TABLE itens_pedido (
    pedido_id INTEGER NOT NULL REFERENCES pedidos(id),
    produto_id INTEGER NOT NULL REFERENCES produtos(id),
    quantidade INTEGER NOT NULL,
    PRIMARY KEY (pedido_id, produto_id)
);
CREATE INDEX idx_pedidos_cliente ON pedidos(cliente_id);
"""

DADOS = """
INSERT INTO clientes (nome, email, cpf, senha_hash, criado_em) VALUES
  ('Ana Souza', 'ana@exemplo.com', '111.111.111-11', 'hash-ana', '2026-01-03'),
  ('Bruno Lima', 'bruno@exemplo.com', '222.222.222-22', 'hash-bruno', '2026-02-10'),
  ('Carla Dias', NULL, '333.333.333-33', 'hash-carla', '2026-03-22');
INSERT INTO produtos (nome, preco) VALUES
  ('Caneca', 29.90), ('Camiseta', 59.90), ('Adesivo', 4.50);
INSERT INTO pedidos (cliente_id, criado_em, status) VALUES
  (1, '2026-04-01', 'pago'), (1, '2026-04-09', 'enviado'), (2, '2026-04-11', 'novo');
INSERT INTO itens_pedido (pedido_id, produto_id, quantidade) VALUES
  (1, 1, 2), (1, 3, 5), (2, 2, 1), (3, 1, 1);
"""


def main() -> None:
    if DESTINO.exists():
        DESTINO.unlink()
    con = sqlite3.connect(DESTINO)
    con.executescript(SCHEMA + DADOS)
    con.commit()
    con.close()
    print(f"Criado: {DESTINO}")


if __name__ == "__main__":
    main()
