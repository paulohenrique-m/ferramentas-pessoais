"""Estruturas neutras de metadados: iguais para qualquer banco."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Column:
    name: str
    type: str
    nullable: bool = True
    default: str | None = None
    comment: str | None = None


@dataclass(frozen=True)
class ForeignKey:
    columns: tuple[str, ...]
    ref_table: str
    ref_columns: tuple[str, ...]
    name: str | None = None


@dataclass(frozen=True)
class Index:
    name: str | None
    columns: tuple[str, ...]
    unique: bool = False


@dataclass
class Table:
    name: str
    columns: list[Column] = field(default_factory=list)
    primary_key: tuple[str, ...] = ()
    foreign_keys: list[ForeignKey] = field(default_factory=list)
    indexes: list[Index] = field(default_factory=list)
    estimated_rows: int | None = None

    def column(self, name: str) -> Column | None:
        return next((c for c in self.columns if c.name == name), None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "columns": [asdict(c) for c in self.columns],
            "primary_key": list(self.primary_key),
            "foreign_keys": [
                {"name": f.name, "columns": list(f.columns), "ref_table": f.ref_table, "ref_columns": list(f.ref_columns)}
                for f in self.foreign_keys
            ],
            "indexes": [
                {"name": i.name, "columns": list(i.columns), "unique": i.unique} for i in self.indexes
            ],
            "estimated_rows": self.estimated_rows,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Table:
        return cls(
            name=data["name"],
            columns=[Column(**c) for c in data["columns"]],
            primary_key=tuple(data["primary_key"]),
            foreign_keys=[
                ForeignKey(
                    name=f.get("name"),
                    columns=tuple(f["columns"]),
                    ref_table=f["ref_table"],
                    ref_columns=tuple(f["ref_columns"]),
                )
                for f in data["foreign_keys"]
            ],
            indexes=[
                Index(name=i.get("name"), columns=tuple(i["columns"]), unique=bool(i["unique"]))
                for i in data["indexes"]
            ],
            estimated_rows=data.get("estimated_rows"),
        )


@dataclass
class Schema:
    tables: dict[str, Table] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"tables": {name: t.to_dict() for name, t in self.tables.items()}}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Schema:
        return cls({name: Table.from_dict(t) for name, t in data["tables"].items()})
