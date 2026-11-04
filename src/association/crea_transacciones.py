"""
Práctica 6.

Pasos 1 a 3: 
    Construcción de las transacciones horarias.

Este script se ejecuta desde la raíz del proyecto con:
    python -m src.association.crea_transacciones
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

import polars as pl
from config.rutas import RUTA_INPUT_REGLAS
from src.cleaning.preprocessing import (
    cargar_crudo,
    castear_tipos,
    normalizar_nombres
)

# Columnas numéricas restantes del dataset
COLUMNAS = [
    "global_active_power",
    "global_reactive_power",
    "voltage",
    "global_intensity",
]

# Item correspondiente al sub-medidor
HABITACIONES = {
    "sub_metering_1": "Cocina",
    "sub_metering_2": "Lavanderia",
    "sub_metering_3": "Climatizacion",
}

# Tiempo del día
# [inicio, fin) y nombre
TIEMPO = [
    (0, 6, "Madrugada"),
    (6, 12, "Mañana"),
    (12, 15, "Mediodia"),
    (15, 20, "Tarde"),
    (20, 24, "Noche"),
]

HORA_A_TIEMPO = {
    h : nombre
    for ini, fin, nombre in TIEMPO 
        for h in range(ini, fin)
}

# Días de la semana
# Correspondientes con polars
DIAS = {
    1: "Lunes",
    2: "Martes",
    3: "Miercoles",
    4: "Jueves",
    5: "Viernes",
    6: "Sabado",
    7: "Domingo",
}

# Umbral de actividad, Wh acumulados en la hora. 
# Nota: Con 0 se marca como activa cualquier hora con un consumo mínimo
UMBRAL_ACTIVIDAD_WH = 0

def seccion(titulo: str) -> None:
    """Imprime un título de sección con formato."""
    print(f"\n=== {titulo} ===")

def cargar_datos() -> pl.DataFrame:
    """
    Carga dataset con datetime y tipos correctos
    """
    df = cargar_crudo()
    df = normalizar_nombres(df)
    df = castear_tipos(df)
    print(f"Registros: {df.height:,}\n")
    return df

def agrupar_por_hora(df: pl.DataFrame) -> pl.DataFrame:
    """
    Resume los registros minuto a minuto de cada hora
    """
    horas = (
        df.sort("datetime")
        .group_by_dynamic("datetime", every="1h")
        .agg(
            pl.col(COLUMNAS).mean(),
            pl.col(list(HABITACIONES)).sum(),
            # minutos con medición (count ignora null)
            pl.col(COLUMNAS[0]).count().alias("minutos_validos"),
        )
        .rename({"datetime" : "hora"})
    )
    print(f"Horas: {horas.height:,}\n")
    return horas

def filtrar_horas_incompletas(df: pl.DataFrame, min_minutos_validos: int = 60) -> pl.DataFrame:
    """
    Descarta las horas con menos de min_minutos_validos minutos medidos
    """
    completas = df.filter(pl.col("minutos_validos") >= min_minutos_validos)
    descartadas = df.height - completas.height
    print(
        f"Umbral: {min_minutos_validos} min\n"
        f"Descartadas: {descartadas:,} ({descartadas / df.height:.2%})\n"
    )
    return completas        

def agregar_items(df: pl.DataFrame) -> pl.DataFrame:
    """
    Agrega columnas habitaciones_activas, dia_semana, tiempo_dia
    """
    habitaciones_activas = pl.concat_list([
            pl.when(pl.col(col) > UMBRAL_ACTIVIDAD_WH).then(pl.lit(item))
            for col, item in HABITACIONES.items()
        ]).list.drop_nulls().list.join(",")
    transacciones = df.with_columns(
            habitaciones_activas.alias("habitaciones_activas"),
            pl.col("hora").dt.weekday().replace_strict(DIAS).alias("dia_semana"),
            pl.col("hora").dt.hour().replace_strict(HORA_A_TIEMPO).alias("tiempo_dia"),
        )

    soporte = transacciones.select((pl.col(list(HABITACIONES)) > UMBRAL_ACTIVIDAD_WH).mean()).row(0)
    for item, sop in zip(HABITACIONES.values(), soporte):
        print(f"{item} activa en {sop:6.2%} de las horas")
    return transacciones

def guardar(df: pl.DataFrame) -> None:
    """
    Guarda las transacciones en RUTA_INPUT_REGLAS (CSV)
    """
    columnas = [
        "hora",
        *COLUMNAS,
        *HABITACIONES,
        "minutos_validos",
        "habitaciones_activas",
        "dia_semana",
        "tiempo_dia"
    ]
    df.select(columnas).write_csv(RUTA_INPUT_REGLAS)
    print(f"\nSe guardaron {df.height:,} transacciones en \n{RUTA_INPUT_REGLAS}")

def crea_transacciones(df):
    """
    Una transacción equivale a una hora de actividad en el hogar
    """
    horas = agrupar_por_hora(df)
    horas_validadas = filtrar_horas_incompletas(horas)
    transacciones = agregar_items(horas_validadas)
    guardar(transacciones)

if __name__ == "__main__":
    seccion("Transacciones")
    df = cargar_datos()
    crea_transacciones(df)
