import json
from pathlib import Path
from typing import Self

import polars as pl


class CategoricalEncoder:
    """Codificador ordinal determinístico para variáveis categóricas em Polars.

    Aprende mapeamentos ``{categoria: codigo}`` exclusivamente no conjunto de treino,
    reservando o código ``0`` para ``"Unknown"`` e qualquer categoria inédita em inferência.
    """

    def __init__(self, mappings: dict[str, dict[str, int]] | None = None) -> None:
        """Inicializa o encoder com mapeamentos opcionais pré-carregados.

        Args:
            mappings: Dicionário ``{coluna: {categoria: codigo}}``. Se omitido, inicia vazio.
        """
        self.mappings: dict[str, dict[str, int]] = mappings or {}

    def fit(self, df: pl.DataFrame) -> Self:
        """Aprende os mapeamentos categóricos a partir das colunas ``String`` do DataFrame.

        Args:
            df: DataFrame de treino já limpo.

        Returns:
            A própria instância ajustada.
        """
        self.mappings = {}
        string_cols = [col for col, dtype in df.schema.items() if dtype == pl.String]
        for col in string_cols:
            uniques = sorted(v for v in df[col].drop_nulls().unique().to_list() if v != "Unknown")
            mapping = {"Unknown": 0}
            for idx, value in enumerate(uniques, start=1):
                mapping[value] = idx
            self.mappings[col] = mapping
        return self

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        """Aplica os mapeamentos aprendidos convertendo colunas ``String`` para ``Int32``.

        Args:
            df: DataFrame a ser transformado (treino, teste ou inferência).

        Returns:
            DataFrame com as colunas categóricas mapeadas para inteiros.

        Raises:
            RuntimeError: Se ``transform`` for chamado antes de ``fit`` ou ``load``.
        """
        if not self.mappings:
            raise RuntimeError("Encoder ainda não foi ajustado (chame fit antes).")
        exprs = [
            pl.col(col).replace_strict(mapping, default=0, return_dtype=pl.Int32).alias(col)
            for col, mapping in self.mappings.items()
            if col in df.columns
        ]
        return df.with_columns(exprs) if exprs else df

    def save(self, path: Path) -> None:
        """Salva os mapeamentos categóricos em disco em formato JSON.

        Args:
            path: Caminho do arquivo JSON de destino.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.mappings, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Self:
        """Carrega os mapeamentos categóricos a partir de um arquivo JSON.

        Args:
            path: Caminho do arquivo JSON salvo previamente com ``save``.

        Returns:
            Instância de ``CategoricalEncoder`` pronta para ``transform``.
        """
        data: dict[str, dict[str, int]] = json.loads(path.read_text(encoding="utf-8"))
        return cls(mappings=data)
