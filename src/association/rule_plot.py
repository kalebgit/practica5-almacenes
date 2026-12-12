"""
Gráfica de soporte contra confianza de las reglas, coloreadas por su consecuente.

Se ejecuta desde la raíz del proyecto con:
    python -m src.association.rule_plot
"""
import matplotlib.pyplot as plt
import polars as pl

from config.rutas import RUTA_GRAPHS, RUTA_PROYECTO, RUTA_REGLAS
from src.eda.distribuciones import COLOR_DATOS, COLOR_TEXTO


class RulePlot:
    """Dibuja las reglas guardadas para comparar soporte, confianza y lift."""

    # Archivo de salida dentro de la carpeta de gráficas.
    OUTPUT_FILE = "reglas_soporte_confianza.png"

    # Grupos de reglas según su consecuente, con el color de cada uno.
    CONSEQUENT_GROUPS = {
        "Climatización": "#8f8f8a",
        "Cocina": COLOR_DATOS,
        "Otro consecuente": "#d6d6d2",
    }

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
        Dibuja cada regla como un punto de soporte contra confianza, coloreado según su consecuente,
        con el lift máximo de cada grupo en la leyenda. Guarda la gráfica en la carpeta de gráficas.
        """
        groups = self.rules.with_columns(
            pl.when(pl.col("consecuente").is_in(["Climatización", "Cocina"]))
            .then(pl.col("consecuente"))
            .otherwise(pl.lit("Otro consecuente"))
            .alias("grupo")
        )
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        for group, color in self.CONSEQUENT_GROUPS.items():
            rules = groups.filter(pl.col("grupo") == group)
            ax.scatter(rules["soporte"], rules["confianza"], color=color, s=30,
                       label=f"⇒ {group}: lift máximo {rules['lift'].max():.1f}")
        ax.set(title=f"{self.rules.height} reglas con lift mayor que 1", xlabel="Soporte", ylabel="Confianza")
        ax.legend()
        fig.suptitle("Confianza alta no significa asociación fuerte",
                     color=COLOR_TEXTO, x=0.01, ha="left")
        fig.tight_layout()
        path = RUTA_GRAPHS / self.OUTPUT_FILE
        fig.savefig(path, dpi=150)
        print(f"Gráfica guardada en {path.relative_to(RUTA_PROYECTO)}")


if __name__ == "__main__":
    RulePlot().draw()
