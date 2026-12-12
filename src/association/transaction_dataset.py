"""Lectura y validación del archivo de transacciones horarias."""
import pandas as pd
import polars as pl
from mlxtend.preprocessing import TransactionEncoder

from config.rutas import RUTA_INPUT_REGLAS
from src.association.transaction_builder import TransactionBuilder


class TransactionDataset:
    """Transacciones horarias leídas de disco y convertidas a matriz binaria."""

    # Columnas cuyos valores forman los ítems de cada transacción.
    ITEM_COLUMNS = ["habitaciones_activas", "dia_semana", "tiempo_dia"]

    def __init__(self) -> None:
        """
        Lee el archivo de transacciones y revisa sus columnas y valores.

        :raises FileNotFoundError: Si no existe el archivo de transacciones.
        :raises ValueError: Si faltan columnas o hay días o franjas desconocidos.
        """
        if not RUTA_INPUT_REGLAS.exists():
            raise FileNotFoundError(
                f"No se encontró {RUTA_INPUT_REGLAS}. "
                "Primero ejecuta: python -m src.association.transaction_builder"
            )
        self.table = pl.read_csv(RUTA_INPUT_REGLAS)
        missing = [column for column in self.ITEM_COLUMNS if column not in self.table.columns]
        if missing:
            raise ValueError(f"Al archivo de transacciones le faltan las columnas: {', '.join(missing)}.")
        unknown_days = set(self.table["dia_semana"]) - set(TransactionBuilder.WEEKDAY_NAMES.values())
        if unknown_days:
            raise ValueError(f"La columna dia_semana tiene valores desconocidos: {unknown_days}.")
        time_names = {name for _, _, name in TransactionBuilder.TIME_OF_DAY_RANGES}
        unknown_times = set(self.table["tiempo_dia"]) - time_names
        if unknown_times:
            raise ValueError(f"La columna tiempo_dia tiene valores desconocidos: {unknown_times}.")

    def one_hot(self) -> pd.DataFrame:
        """
        Convierte las transacciones a su representación binaria.

        :return: Una fila por transacción y una columna booleana por ítem.
        """
        transactions = []
        for rooms, day, time_of_day in self.table.select(self.ITEM_COLUMNS).iter_rows():
            rooms_list = rooms.split(",") if rooms else []
            transactions.append(rooms_list + [day, time_of_day])
        encoder = TransactionEncoder()
        matrix = encoder.fit(transactions).transform(transactions)
        return pd.DataFrame(matrix, columns=encoder.columns_)
