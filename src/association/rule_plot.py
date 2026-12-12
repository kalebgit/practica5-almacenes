"""
Gráfica de soporte contra confianza de las reglas, coloreadas por lift.

Se ejecuta desde la raíz del proyecto con:
    python -m src.association.rule_plot
"""
import matplotlib.pyplot as plt
import polars as pl

from config.rutas import RUTA_GRAPHS, RUTA_PROYECTO, RUTA_REGLAS
from src.eda.distribuciones import COLOR_TEXTO


class RulePlot:
    """Dibuja las reglas guardadas para comparar soporte, confianza y lift."""

    # Archivo de salida dentro de la carpeta de gráficas.
    OUTPUT_FILE = "reglas_soporte_confianza.png"

    def __init__(self) -> None:
        """
        Lee la tabla de reglas que guarda rule_miner.

        :raises FileNotFoundError: Si no existe la tabla de reglas.
        :raises ValueError: Si la tabla de reglas está vacía.
        """
        if not RUTA_REGLAS.exists():
            raise FileNotFoundError(
                f"No se encontró {RUTA_REGLAS}. "
                "Primero ejecuta: python -m src.association.rule_miner"
            )
        self.rules = pl.read_csv(RUTA_REGLAS)
        if self.rules.height == 0:
            raise ValueError("La tabla de reglas está vacía; revisa el soporte y la confianza mínimos.")

    def draw(self) -> None:
        """
        Dibuja cada regla como un punto de soporte contra confianza, coloreado por su lift.
        Guarda la gráfica en la carpeta de gráficas.
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        points = ax.scatter(self.rules["soporte"], self.rules["confianza"],
                            c=self.rules["lift"], cmap="viridis", s=40)
        fig.colorbar(points, label="Lift")

        ax.set(title=f"{self.rules.height} reglas con lift mayor que 1",
               xlabel="Soporte", ylabel="Confianza")
        fig.suptitle("Confianza alta no significa asociación fuerte",
                     color=COLOR_TEXTO, x=0.01, ha="left")
        fig.tight_layout()
        path = RUTA_GRAPHS / self.OUTPUT_FILE
        fig.savefig(path, dpi=150)
        print(f"Gráfica guardada en {path.relative_to(RUTA_PROYECTO)}")


if __name__ == "__main__":
    RulePlot().draw()
