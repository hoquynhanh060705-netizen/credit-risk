"""Explicit table contracts and SQL helpers shared by checks and pipelines."""
from dataclasses import dataclass


def qi(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def qs(value: str) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def schema(con, relation: str) -> list[tuple[str, str]]:
    return [(row[0], row[1]) for row in con.execute('DESCRIBE ' + qi(relation)).fetchall()]


def observed_sql(column: str, dtype: str) -> str:
    q = qi(column)
    return f'{q} IS NOT NULL AND NOT isnan({q})' if dtype in {'DOUBLE', 'FLOAT', 'REAL'} else f'{q} IS NOT NULL'


@dataclass(frozen=True)
class TableContract:
    keys: tuple[str, ...] = ('case_id',)
    unique: bool = True
    nonempty: bool = True


@dataclass(frozen=True)
class FeatureContract:
    name: str
    zero_when_no_history: bool = False


METADATA = frozenset({'case_id', 'target', 'date_decision', 'WEEK_NUM', 'MONTH', 'num_group1', 'num_group2'})
