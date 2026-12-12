"""
Ejecución de Apriori y FP-Growth con distintos soportes mínimos.

Se ejecuta desde la raíz del proyecto con:
    python -m src.association.algorithm_comparison
"""
import time

import pandas as pd
import polars as pl
from mlxtend.frequent_patterns import apriori, fpgrowth

from config.rutas import RUTA_COMPARACION_ALGORITMOS
from src.association.transaction_dataset import TransactionDataset


class AlgorithmComparison:
    """Compara los itemsets frecuentes y los tiempos de Apriori y FP-Growth."""

    # Soportes mínimos que se prueban, de muy bajo a muy alto.
    MIN_SUPPORTS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5]

    # Veces que se ejecuta cada algoritmo; se reporta la mediana del tiempo.
    REPETITIONS = 5

    def __init__(self, binary: pd.DataFrame) -> None:
        """
        :param binary: Transacciones en representación binaria, una columna por ítem.
        """
        self.binary = binary

    def run_algorithm(self, algorithm, min_support: float) -> tuple[pd.DataFrame, float]:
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

    def compare(self) -> pl.DataFrame:
        """
        Ejecuta ambos algoritmos con cada soporte mínimo y arma la tabla comparativa.

        :return: Una fila por soporte mínimo con el número de itemsets, si coinciden y los tiempos.
        """
        rows = []
        for min_support in self.MIN_SUPPORTS:
            apriori_itemsets, apriori_time = self.run_algorithm(apriori, min_support)
            fpgrowth_itemsets, fpgrowth_time = self.run_algorithm(fpgrowth, min_support)
            rows.append({
                "soporte_minimo": min_support,
                "itemsets_apriori": len(apriori_itemsets),
                "itemsets_fpgrowth": len(fpgrowth_itemsets),
                "coinciden": set(apriori_itemsets["itemsets"]) == set(fpgrowth_itemsets["itemsets"]),
                # Con un soporte muy alto puede no haber ningún itemset frecuente.
                "max_len": int(apriori_itemsets["itemsets"].map(len).max()) if len(apriori_itemsets) else 0,
                "tiempo_apriori": apriori_time,
                "tiempo_fpgrowth": fpgrowth_time,
            })
        return pl.DataFrame(rows)


if __name__ == "__main__":
    comparison = AlgorithmComparison(TransactionDataset().one_hot()).compare()
    print(comparison)
    comparison.write_csv(RUTA_COMPARACION_ALGORITMOS)
    print(f"Tabla guardada en {RUTA_COMPARACION_ALGORITMOS}")
