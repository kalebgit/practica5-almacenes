"""
Análisis del umbral de actividad de cada habitación.

Se ejecuta desde la raíz del proyecto con:
    python -m src.association.activity_threshold
"""
import matplotlib.pyplot as plt
import polars as pl

from config.rutas import RUTA_GRAPHS, RUTA_PROYECTO
from src.association.transaction_builder import TransactionBuilder
from src.eda.distribuciones import COLOR_DATOS, COLOR_NORMAL, COLOR_TEXTO


class ActivityThresholdAnalysis:
    """Muestra cuánta energía consume cada submedidor por hora y cómo cambia el soporte según el umbral."""

    # Cuantiles que describen la energía de una hora típica.
    QUANTILES = [0.10, 0.25, 0.50, 0.75, 0.90]

    # Umbrales candidatos en Wh por hora.
    CANDIDATE_THRESHOLDS = [0, 5, 10, 20, 50, 100, 160, 200, 320, 500, 1000]

    # Bordes de los intervalos del histograma en Wh por hora; cada uno duplica al anterior
    # para que todos midan lo mismo en escala logarítmica y sus conteos sean comparables.
    HISTOGRAM_EDGES = [5, 10, 20, 40, 80, 160, 320, 640, 1280, 2560, 5120]

    # Gráfica del soporte según el umbral, dentro de la carpeta de gráficas.
    OUTPUT_FILE = "umbral_actividad.png"

    # Gráfica del histograma de Wh por hora, dentro de la carpeta de gráficas.
    HISTOGRAM_FILE = "umbral_histograma.png"

    def __init__(self) -> None:
        """
        Carga las mismas horas completas que usan las transacciones.

        :raises FileNotFoundError: Si no existe el archivo original.
        :raises ValueError: Si al archivo original le faltan columnas.
        """
        builder = TransactionBuilder()
        self.rooms = builder.ROOM_ITEMS
        self.hours = builder.group_by_hour(builder.load_minutes())

    def quantile_table(self) -> pl.DataFrame:
        """
        Calcula los Wh por hora de cada submedidor en cada cuantil.

        :return: Una fila por habitación y una columna por cuantil.
        """
        rows = []
        for column, item in self.rooms.items():
            row = {"habitacion": item}
            for quantile in self.QUANTILES:
                row[f"p{int(quantile * 100)}"] = self.hours[column].quantile(quantile)
            rows.append(row)
        return pl.DataFrame(rows)

    def support_table(self) -> pl.DataFrame:
        """
        Calcula la fracción de horas en que cada habitación supera cada umbral candidato.

        :return: Una fila por umbral y una columna de soporte por habitación.
        """
        rows = []
        for threshold in self.CANDIDATE_THRESHOLDS:
            row = {"umbral_wh": threshold}
            for column, item in self.rooms.items():
                row[item] = (self.hours[column] > threshold).mean()
            rows.append(row)
        return pl.DataFrame(rows)

    def histogram_table(self) -> pl.DataFrame:
        """
        Cuenta las horas de cada habitación en cada intervalo de Wh por hora.

        :return: Una fila por intervalo y una columna de horas por habitación.
        """
        rows = []
        for low, high in zip(self.HISTOGRAM_EDGES[:-1], self.HISTOGRAM_EDGES[1:]):
            row = {"desde_wh": low, "hasta_wh": high}
            for column, item in self.rooms.items():
                row[item] = ((self.hours[column] >= low) & (self.hours[column] < high)).sum()
            rows.append(row)
        return pl.DataFrame(rows)

    def draw_histogram(self) -> None:
        """
        Dibuja el histograma de Wh por hora de cada habitación con su umbral actual y guarda la gráfica.
        """
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
        for ax, (column, item) in zip(axes, self.rooms.items()):
            ax.hist(self.hours[column], bins=self.HISTOGRAM_EDGES, color=COLOR_DATOS)
            ax.axvline(TransactionBuilder.ACTIVITY_THRESHOLD_WH, color=COLOR_NORMAL,
                       linestyle="--", label="Umbral actual")
            ax.set(title=item, xlabel="Wh por hora", ylabel="Horas", xscale="log")
            ax.legend()
        fig.suptitle("Energía por hora de cada habitación, sin las horas con menos de 5 Wh",
                     color=COLOR_TEXTO, x=0.01, ha="left")
        fig.tight_layout()
        path = RUTA_GRAPHS / self.HISTOGRAM_FILE
        fig.savefig(path, dpi=150)
        print(f"Gráfica guardada en {path.relative_to(RUTA_PROYECTO)}")

    def draw(self, supports: pl.DataFrame) -> None:
        """
        Dibuja el soporte de cada habitación según el umbral y guarda la gráfica.

        :param supports: Tabla de soportes, como la devuelve support_table.
        """
        fig, ax = plt.subplots(figsize=(8, 4.5))
        positive = supports.filter(pl.col("umbral_wh") > 0)
        for item in self.rooms.values():
            ax.plot(positive["umbral_wh"], positive[item], marker="o", label=item)
        ax.set(title="Horas activas según el umbral", xlabel="Umbral (Wh por hora)",
               ylabel="Soporte", xscale="log", ylim=(0, 1))
        ax.legend()
        fig.suptitle("Umbral de actividad por habitación", color=COLOR_TEXTO, x=0.01, ha="left")
        fig.tight_layout()
        path = RUTA_GRAPHS / self.OUTPUT_FILE
        fig.savefig(path, dpi=150)
        print(f"Gráfica guardada en {path.relative_to(RUTA_PROYECTO)}")


if __name__ == "__main__":
    pl.Config.set_float_precision(3)
    analysis = ActivityThresholdAnalysis()
    print("Wh por hora de cada submedidor")
    print(analysis.quantile_table())
    supports = analysis.support_table()
    print("Soporte de cada habitación según el umbral")
    print(supports)
    analysis.draw(supports)
    print("Horas de cada habitación por intervalo de Wh")
    print(analysis.histogram_table())
    analysis.draw_histogram()
