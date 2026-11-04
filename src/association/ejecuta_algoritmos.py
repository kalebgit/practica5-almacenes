"""
Práctica 6.

Paso 4:
    Ejecución de Apriori y FP-Growth con distintos min_support

Este script se ejecuta desde la raíz del proyecto con:
    python -m src.association.ejecuta_algoritmos
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from config.rutas import (  
    RUTA_INPUT_REGLAS,
    RUTA_COMPARACION_ALGORITMOS,
)

import pandas as pd
import polars as pl

from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, fpgrowth

import time

# Soportes mínimos a probar
SOPORTES = [0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5]

# Número de veces que se ejecuta un algoritmo 
REPETICIONES = 5

def seccion(titulo: str) -> None:
    """Imprime un título de sección con formato."""
    print(f"\n=== {titulo} ===")

def cargar_transacciones() -> list[list[str]]:
    """
    Lee input_reglas_asociacion y arma cada hora como lista de ítems
    ejemplo: ['Lavanderia', 'Climatizacion', 'Sabado', 'Tarde']
    """
    df = pl.read_csv(RUTA_INPUT_REGLAS, try_parse_dates=True)
    transacciones = df.select(
        pl.concat_list(
            pl.col("habitaciones_activas").str.split(",").list.filter(pl.element() != ""),
            pl.col("dia_semana"),
            pl.col("tiempo_dia"),
        ).alias("items")
    )["items"].to_list()
    print(f"Se cargaron {len(transacciones):,} transacciones")
    return transacciones

def codificar(transacciones: list[list[str]]) -> pd.DataFrame:
    """
    Representación binaria. Una fila por transacción, una columna por ítem
    """
    te = TransactionEncoder()
    matriz = te.fit(transacciones).transform(transacciones)
    binaria = pd.DataFrame(matriz, columns=te.columns_)
    print(
        f"{binaria.shape[1]} items creados\n"
        f"{list(binaria.columns)}"
    )
    return binaria

def ejecuta_algoritmo(algoritmo, binaria: pd.DataFrame, min_sup: float) -> tuple[pd.DataFrame, float]:
    """
    Ejecuta algoritmo (apriori o fpgrowth) con minimo soporte de min_sup.
    El algoritmo se ejecuta REPETICIONES veces para tener una medida más estable del tiempo.
    """
    tiempos = []
    for _ in range(REPETICIONES):
        inicio = time.perf_counter()
        itemsets = algoritmo(binaria, min_support=min_sup, use_colnames=True)
        tiempos.append(time.perf_counter() - inicio)
    return itemsets, sorted(tiempos)[REPETICIONES // 2]

def compara_algoritmos(binaria: pd.DataFrame) -> pl.DataFrame:
    """
    Ejecuta apriori y fpgrowth para cada soporte
    """
    filas = []
    for s in SOPORTES:
        itemset_a, tiempo_a = ejecuta_algoritmo(apriori, binaria, s)
        itemset_fp, tiempo_fp = ejecuta_algoritmo(fpgrowth, binaria, s)
        filas.append({
                "soporte_minimo": s,
                "itemsets_apriori": len(itemset_a),
                "itemsets_fpgrowth": len(itemset_fp),
                "coinciden": set(itemset_a["itemsets"]) == set(itemset_fp["itemsets"]),
                "max_len": int(itemset_a["itemsets"].map(len).max()) if len(itemset_a) else 0,
                "tiempo_apriori": tiempo_a,
                "tiempo_fpgrowth": tiempo_fp,
            })
    comparacion = pl.DataFrame(filas)
    print(comparacion)
    return comparacion

if __name__ == "__main__":
    seccion("Transacciones")
    binaria = codificar(cargar_transacciones())
    seccion("Ejecutando Apriori y FP-Growth...")
    comparacion = compara_algoritmos(binaria)
    comparacion.write_csv(RUTA_COMPARACION_ALGORITMOS)
    print(f"\nSe guardaron {comparacion.height:,} soportes en \n{RUTA_COMPARACION_ALGORITMOS}")

