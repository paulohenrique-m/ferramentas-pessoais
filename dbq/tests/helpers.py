import sqlite3
from pathlib import Path

SAMPLE_SQL = """
CREATE TABLE usuarios (
    id INTEGER PRIMARY KEY,
    nome TEXT NOT NULL,
    email TEXT,
    senha_hash TEXT
);
CREATE TABLE pedidos (
    id INTEGER PRIMARY KEY,
    usuario_id INTEGER REFERENCES usuarios(id),
    total REAL
);
CREATE INDEX idx_pedidos_usuario ON pedidos(usuario_id);
INSERT INTO usuarios (nome, email, senha_hash) VALUES
    ('Ana', 'ana@exemplo.com', 'h1'),
    ('Bruno', 'bruno@exemplo.com', 'h2'),
    ('Carla', NULL, 'h3');
INSERT INTO pedidos (usuario_id, total) VALUES (1, 10.5), (1, 99.9), (2, 5.0);
"""


def build_sample_db(path: Path) -> Path:
    con = sqlite3.connect(path)
    con.executescript(SAMPLE_SQL)
    con.commit()
    con.close()
    return path
