"""
Construcción de las transacciones horarias a partir del archivo original de UCI.

Se ejecuta desde la raíz del proyecto con:
    python -m src.association.transaction_builder
"""
import polars as pl

from config.rutas import RUTA_ARCHIVO_CRUDO, RUTA_INPUT_REGLAS
from src.cleaning.preprocessing import cargar_crudo, castear_tipos, normalizar_nombres


class TransactionBuilder:
    """Convierte las mediciones de cada minuto en transacciones de una hora con ítems categóricos."""

    # Variables globales que se promedian en cada hora.
    GLOBAL_COLUMNS = ["global_active_power", "global_reactive_power", "voltage", "global_intensity"]

    # Ítem de cada submedidor cuando su habitación está activa.
    ROOM_ITEMS = {
        "sub_metering_1": "Cocina",
        "sub_metering_2": "Lavanderia",
        "sub_metering_3": "Climatizacion",
    }

    # Wh que debe superar cada submedidor en la hora para marcar su habitación como activa.
    # Equivale a un aparato de 100 W encendido toda la hora y deja fuera el consumo de fondo del refrigerador.
    ACTIVITY_THRESHOLD_WH = {
        "sub_metering_1": 100,
        "sub_metering_2": 100,
        "sub_metering_3": 100,
    }

    # Franjas del día como hora de inicio incluida, hora de fin excluida y nombre.
    TIME_OF_DAY_RANGES = [
        (0, 6, "Madrugada"),
        (6, 12, "Mañana"),
        (12, 15, "Mediodia"),
        (15, 20, "Tarde"),
        (20, 24, "Noche"),
    ]

    # Nombre de cada día según polars, que numera el lunes como 1.
    WEEKDAY_NAMES = {
        1: "Lunes",
        2: "Martes",
        3: "Miercoles",
        4: "Jueves",
        5: "Viernes",
        6: "Sabado",
        7: "Domingo",
    }

    # Minutos con medición que necesita una hora para conservarse.
    MIN_VALID_MINUTES = 60

    def load_minutes(self) -> pl.DataFrame:
        """
        Lee el archivo original y construye la marca de tiempo.

        :return: Una fila por minuto con la columna datetime y las variables numéricas.
        :raises FileNotFoundError: Si no existe el archivo original.
        :raises ValueError: Si al archivo le faltan columnas necesarias.
        """
        if not RUTA_ARCHIVO_CRUDO.exists():
            raise FileNotFoundError(f"No se encontró el archivo original en {RUTA_ARCHIVO_CRUDO}.")
        minutes = castear_tipos(normalizar_nombres(cargar_crudo()))
        missing = [column for column in [*self.GLOBAL_COLUMNS, *self.ROOM_ITEMS] if column not in minutes.columns]
        if missing:
            raise ValueError(f"Al archivo original le faltan las columnas: {', '.join(missing)}.")
        return minutes

    def group_by_hour(self, minutes: pl.DataFrame) -> pl.DataFrame:
        """
        Promedia las variables globales y suma la energía de cada submedidor por hora.
        Descarta las horas con menos minutos medidos que el mínimo.

        :param minutes: Una fila por minuto, como la devuelve load_minutes.
        :return: Una fila por hora completa con la columna minutos_validos.
        """
        hours = (
            minutes
            .sort("datetime")
            .group_by_dynamic("datetime", every="1h")
            .agg(
                pl.col(self.GLOBAL_COLUMNS).mean(),
                pl.col(list(self.ROOM_ITEMS)).sum(),
                # El conteo ignora los nulos, así que da los minutos con medición.
                pl.col("global_active_power").count().alias("minutos_validos"),
            )
            .rename({"datetime": "hora"})
            .filter(pl.col("minutos_validos") >= self.MIN_VALID_MINUTES)
        )
        return hours

    def add_items(self, hours: pl.DataFrame) -> pl.DataFrame:
        """
        Agrega las habitaciones activas, el día de la semana y el tiempo del día.

        :param hours: Una fila por hora, como la devuelve group_by_hour.
        :return: Las mismas horas con las columnas habitaciones_activas, dia_semana y tiempo_dia.
        """
        hour_to_time_of_day = {
            hour: name
            for start, end, name in self.TIME_OF_DAY_RANGES
            for hour in range(start, end)
        }
        active_rooms = [
            pl.when(pl.col(column) > self.ACTIVITY_THRESHOLD_WH[column]).then(pl.lit(item))
            for column, item in self.ROOM_ITEMS.items()
        ]
        transactions = (
            hours
            .with_columns(
                pl.concat_str(active_rooms, separator=",", ignore_nulls=True).alias("habitaciones_activas"),
                pl.col("hora").dt.weekday().replace_strict(self.WEEKDAY_NAMES).alias("dia_semana"),
                pl.col("hora").dt.hour().replace_strict(hour_to_time_of_day).alias("tiempo_dia"),
            )
        )
        return transactions

    def build(self) -> pl.DataFrame:
        """
        Carga, agrupa por hora, agrega los ítems y guarda las transacciones.

        :return: Las transacciones que se guardaron en el archivo de entrada de las reglas.
        """
        transactions = self.add_items(self.group_by_hour(self.load_minutes()))
        transactions.write_csv(RUTA_INPUT_REGLAS)
        print(f"Se guardaron {transactions.height:,} transacciones en {RUTA_INPUT_REGLAS}")
        for item in self.ROOM_ITEMS.values():
            support = transactions["habitaciones_activas"].str.contains(item).mean()
            print(f"{item} activa en {support:.2%} de las horas")
        return transactions


if __name__ == "__main__":
    TransactionBuilder().build()
