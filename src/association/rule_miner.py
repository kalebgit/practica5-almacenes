"""
Generación de reglas de asociación y filtrado por confianza y lift.

Se ejecuta desde la raíz del proyecto con:
    python -m src.association.rule_miner
"""
import pandas as pd
import polars as pl
from mlxtend.frequent_patterns import apriori, association_rules

from config.rutas import RUTA_PROYECTO, RUTA_REGLAS
from src.association.transaction_builder import TransactionBuilder
from src.association.transaction_dataset import TransactionDataset


class RuleMiner:
    """Genera las reglas de los itemsets frecuentes y conserva las de asociación positiva."""

    # Soporte mínimo de los itemsets frecuentes.
    MIN_SUPPORT = 0.01

    # Confianza mínima: la regla debe cumplirse en al menos una de cada cinco horas con su antecedente.
    # Es un piso bajo a propósito; la fuerza de la asociación la decide el lift.
    MIN_CONFIDENCE = 0.2

    # Confianzas mínimas candidatas para elegir el umbral.
    CANDIDATE_CONFIDENCES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]

    # Lift que debe superar una regla para tener asociación positiva.
    MIN_LIFT = 1

    def __init__(self, binary: pd.DataFrame) -> None:
        """
        Guarda las transacciones de las que salen las reglas.

        :param binary: Transacciones en representación binaria, una columna por ítem.
        """
        self.binary = binary

    def all_rules(self) -> pl.DataFrame:
        """
        Genera todas las reglas de los itemsets frecuentes, sin filtrar por confianza.

        :return: Una fila por regla con antecedente, consecuente, soporte, confianza y lift.
        """
        itemsets = apriori(self.binary, min_support=self.MIN_SUPPORT, use_colnames=True)
        rules = association_rules(itemsets, num_itemsets=len(self.binary), metric="confidence", min_threshold=0)
        return pl.DataFrame({
            "antecedente": [", ".join(sorted(items)) for items in rules["antecedents"]],
            "consecuente": [", ".join(sorted(items)) for items in rules["consequents"]],
            "soporte": rules["support"],
            "confianza": rules["confidence"],
            "lift": rules["lift"],
        })

    def confidence_table(self, rules: pl.DataFrame) -> pl.DataFrame:
        """
        Cuenta cuántas reglas quedan con cada confianza mínima candidata.

        :param rules: Todas las reglas, como las devuelve all_rules.
        :return: Una fila por confianza con el total de reglas y las que tienen lift mayor que 1.
        """
        rows = []
        for confidence in self.CANDIDATE_CONFIDENCES:
            kept = rules.filter(pl.col("confianza") >= confidence)
            rows.append({
                "confianza_minima": confidence,
                "reglas": kept.height,
                "reglas_lift_mayor_1": kept.filter(pl.col("lift") > self.MIN_LIFT).height,
            })
        return pl.DataFrame(rows)

    def consequent_table(self, rules: pl.DataFrame) -> pl.DataFrame:
        """
        Resume las reglas con lift mayor que 1 según su consecuente, antes de filtrar por confianza.

        :param rules: Todas las reglas, como las devuelve all_rules.
        :return: Una fila por consecuente con el número de reglas, la confianza máxima y el lift máximo.
        """
        summary = (
            rules
            .filter(pl.col("lift") > self.MIN_LIFT)
            .group_by("consecuente")
            .agg(
                pl.len().alias("reglas"),
                pl.col("confianza").max().alias("confianza_maxima"),
                pl.col("lift").max().alias("lift_maximo"),
            )
            .sort("reglas", descending=True)
        )
        return summary

    def strong_rules(self, rules: pl.DataFrame) -> pl.DataFrame:
        """
        Conserva las reglas con confianza mínima y lift mayor que 1, ordenadas por lift y luego por confianza.
        Marca cuáles incluyen al menos una habitación.

        :param rules: Todas las reglas, como las devuelve all_rules.
        :return: Las reglas que pasan ambos filtros, con la columna tiene_habitacion.
        """
        rooms = "|".join(TransactionBuilder.ROOM_ITEMS.values())
        strong = (
            rules
            .with_columns(
                (pl.col("antecedente").str.contains(rooms) | pl.col("consecuente").str.contains(rooms))
                .alias("tiene_habitacion")
            )
            .filter(pl.col("confianza") >= self.MIN_CONFIDENCE)
            .filter(pl.col("lift") > self.MIN_LIFT)
            .sort(["lift", "confianza"], descending=True)
        )
        return strong


if __name__ == "__main__":
    pl.Config.set_float_precision(3)
    pl.Config.set_tbl_rows(30)
    pl.Config.set_fmt_str_lengths(50)
    miner = RuleMiner(TransactionDataset().one_hot())
    rules = miner.all_rules()
    print(f"Reglas generadas con soporte mínimo {miner.MIN_SUPPORT}: {rules.height}")
    print(miner.confidence_table(rules))
    print("Reglas con lift mayor que 1 según su consecuente")
    print(miner.consequent_table(rules).head(10))
    strong = miner.strong_rules(rules)
    print(strong.head(15))
    strong.write_csv(RUTA_REGLAS)
    print(f"Se guardaron {strong.height} reglas en {RUTA_REGLAS.relative_to(RUTA_PROYECTO)}")
