#!/usr/bin/env bash
# Ejecuta en orden los scripts de la práctica 6.
# Antes hay que activar el entorno virtual con: source .venv/bin/activate
set -e
cd "$(dirname "$0")/.."

echo "== Análisis del umbral de actividad =="
python -m src.association.activity_threshold

echo "== Pasos 1 a 3: transacciones =="
python -m src.association.transaction_builder

echo "== Paso 4: Apriori y FP-Growth =="
python -m src.association.algorithm_comparison
python -m src.association.comparison_plot

echo "== Paso 5: reglas y lift =="
python -m src.association.rule_miner
python -m src.association.rule_plot

echo "== Paso 6: interpretación =="
python -m src.association.rule_interpretation
