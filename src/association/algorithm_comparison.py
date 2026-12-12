"""
Ejecución de Apriori y FP-Growth con distintos soportes mínimos.

Se ejecuta desde la raíz del proyecto con:
    python -m src.association.algorithm_comparison
"""
import time
from typing import Callable

import pandas as pd
import polars as pl
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth

from config.rutas import RUTA_COMPARACION_ALGORITMOS, RUTA_PROYECTO
from src.association.rule_miner import RuleMiner
from src.association.transaction_dataset import TransactionDataset


class AlgorithmComparison:
    """Compara los itemsets frecuentes y los tiempos de Apriori y FP-Growth."""

    # Soportes mínimos que se prueban, de muy bajo a muy alto.
    MIN_SUPPORTS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5]

    # Veces que se ejecuta cada algoritmo; se reporta la mediana del tiempo.
    REPETITIONS = 5

    def __init__(self, binary: pd.DataFrame) -> None:
        """
        Guarda las transacciones sobre las que se ejecutan los algoritmos.

        :param binary: Transacciones en representación binaria, una columna por ítem.
        """
        self.binary = binary

    def run_algorithm(self, algorithm: Callable, min_support: float) -> tuple[pd.DataFrame, float]:
        """
        Ejecuta un algoritmo varias veces con el mismo soporte mínimo.

        :param algorithm: La función apriori o fpgrowth de mlxtend.
        :param min_support: Soporte mínimo que debe cumplir un itemset para ser frecuente.
        :return: Los itemsets frecuentes y la mediana del tiempo en segundos.
        """
        times = []
        for _ in range(self.REPETITIONS):
            start = time.perf_counter()
            itemsets = algorithm(self.binary, min_support=min_support, use_colnames=True)
            times.append(time.perf_counter() - start)
        return itemsets, sorted(times)[self.REPETITIONS // 2]

    def count_rules(self, itemsets: pd.DataFrame) -> tuple[int, int]:
        """
        Cuenta las reglas que cumplen la confianza mínima de RuleMiner.

        :param itemsets: Itemsets frecuentes con su soporte.
        :return: El total de reglas y cuántas de ellas tienen lift menor o igual que 1.
        """
        if len(itemsets) == 0 or itemsets["itemsets"].map(len).max() < 2:
            return 0, 0
        rules = association_rules(itemsets, num_itemsets=len(self.binary),
                                  metric="confidence", min_threshold=RuleMiner.MIN_CONFIDENCE)
        return len(rules), int((rules["lift"] <= RuleMiner.MIN_LIFT).sum())

    def compare(self) -> pl.DataFrame:
        """
        Ejecuta ambos algoritmos con cada soporte mínimo y arma la tabla comparativa.

        :return: Una fila por soporte mínimo con itemsets, si coinciden, tiempos y número de reglas.
        """
        rows = []
        for min_support in self.MIN_SUPPORTS:
            apriori_itemsets, apriori_time = self.run_algorithm(apriori, min_support)
            fpgrowth_itemsets, fpgrowth_time = self.run_algorithm(fpgrowth, min_support)
            rules, rules_without_association = self.count_rules(apriori_itemsets)
            rows.append({
                "soporte_minimo": min_support,
                "itemsets_apriori": len(apriori_itemsets),
                "itemsets_fpgrowth": len(fpgrowth_itemsets),
                "coinciden": set(apriori_itemsets["itemsets"]) == set(fpgrowth_itemsets["itemsets"]),
                "max_len": int(apriori_itemsets["itemsets"].map(len).max()) if len(apriori_itemsets) else 0,
                "tiempo_apriori": apriori_time,
                "tiempo_fpgrowth": fpgrowth_time,
                "reglas": rules,
                "reglas_lift_menor_igual_1": rules_without_association,
            })
        return pl.DataFrame(rows)


if __name__ == "__main__":
    comparison = AlgorithmComparison(TransactionDataset().one_hot()).compare()
    print(comparison)
    comparison.write_csv(RUTA_COMPARACION_ALGORITMOS)
    print(f"Tabla guardada en {RUTA_COMPARACION_ALGORITMOS.relative_to(RUTA_PROYECTO)}")
