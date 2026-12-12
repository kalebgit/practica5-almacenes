"""
Gráfica de itemsets frecuentes y tiempos de Apriori contra FP-Growth.

Se ejecuta desde la raíz del proyecto con:
    python -m src.association.comparison_plot
"""
import matplotlib.pyplot as plt
import polars as pl

from config.rutas import RUTA_COMPARACION_ALGORITMOS, RUTA_GRAPHS, RUTA_PROYECTO
from src.association.rule_miner import RuleMiner
from src.eda.distribuciones import COLOR_DATOS, COLOR_NORMAL, COLOR_TEXTO


class ComparisonPlot:
    """Dibuja la tabla comparativa de Apriori y FP-Growth según el soporte mínimo."""

    # Archivo de salida dentro de la carpeta de gráficas.
    OUTPUT_FILE = "apriori_fpgrowth_comparacion.png"

    def __init__(self) -> None:
        """
        Lee la tabla comparativa que guarda algorithm_comparison.

        :raises FileNotFoundError: Si no existe la tabla comparativa.
        """
        if not RUTA_COMPARACION_ALGORITMOS.exists():
            raise FileNotFoundError(
                f"No se encontró {RUTA_COMPARACION_ALGORITMOS}. "
                "Primero ejecuta: python -m src.association.algorithm_comparison"
            )
        self.comparison = pl.read_csv(RUTA_COMPARACION_ALGORITMOS)

    def draw(self) -> None:
        """
        Dibuja el número de itemsets frecuentes, el tiempo de ejecución y el número de reglas
        según el soporte mínimo, con una línea en el soporte elegido. Guarda la gráfica en la carpeta de gráficas.
        """
        support = self.comparison["soporte_minimo"]
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))

        axes[0].plot(support, self.comparison["itemsets_apriori"], marker="o", color=COLOR_DATOS, label="Apriori")
        axes[0].plot(support, self.comparison["itemsets_fpgrowth"], marker="x", linestyle="", color=COLOR_NORMAL,
                     label="FP-Growth")
        axes[0].set(title="Itemsets frecuentes", ylabel="Número de itemsets")
        axes[0].legend()

        axes[1].plot(support, self.comparison["tiempo_apriori"], marker="o", color=COLOR_DATOS, label="Apriori")
        axes[1].plot(support, self.comparison["tiempo_fpgrowth"], marker="s", color=COLOR_NORMAL, label="FP-Growth")
        axes[1].set(title="Tiempo de ejecución (mediana)", ylabel="Segundos")
        axes[1].legend()

        axes[2].plot(support, self.comparison["reglas"], marker="o", color=COLOR_DATOS, label="Todas")
        axes[2].plot(support, self.comparison["reglas_lift_menor_igual_1"], marker="s", color=COLOR_NORMAL,
                     label="Lift ≤ 1, sin asociación positiva")
        axes[2].set(title=f"Reglas con confianza de al menos {RuleMiner.MIN_CONFIDENCE}", ylabel="Número de reglas")
        axes[2].legend()

        for ax in axes:
            ax.axvline(RuleMiner.MIN_SUPPORT, color=COLOR_TEXTO, linestyle=":")
            ax.set(xlabel="Soporte mínimo, escala logarítmica", xscale="log")

        fig.suptitle(f"Apriori contra FP-Growth según el soporte mínimo; punteada, el elegido: {RuleMiner.MIN_SUPPORT}",
                     color=COLOR_TEXTO, x=0.01, ha="left")
        fig.tight_layout()
        path = RUTA_GRAPHS / self.OUTPUT_FILE
        fig.savefig(path, dpi=150)
        print(f"Gráfica guardada en {path.relative_to(RUTA_PROYECTO)}")


if __name__ == "__main__":
    ComparisonPlot().draw()
