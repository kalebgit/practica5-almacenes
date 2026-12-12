# Práctica 6: Reglas de asociación sobre consumo eléctrico doméstico

Curso de Almacenes y Minería de Datos, Facultad de Ciencias, UNAM.

## Descripción

Se busca qué habitaciones del hogar se usan juntas y en qué días y franjas del
día. Las mediciones minuto a minuto se convierten en transacciones de una hora
con ítems categóricos, y sobre ellas se ejecutan Apriori y FP-Growth y se
generan reglas con soporte, confianza y lift.

El notebook [`notebooks/practica6.ipynb`](notebooks/practica6.ipynb) muestra el
resultado de cada paso y es la base de la presentación
[`presentacion/practica6.pdf`](presentacion/practica6.pdf) (7 diapositivas).

## Contenido

1. [Dataset](#dataset)
2. [Estructura del proyecto](#estructura-del-proyecto)
3. [Instalación](#instalación)
4. [Ejecución](#ejecución)
5. [Construcción de las transacciones](#construcción-de-las-transacciones)
6. [Decisiones](#decisiones)
7. [Resultados](#resultados)
8. [Entregables](#entregables)

## Dataset

**Individual Household Electric Power Consumption**, del UCI Machine Learning Repository
(Hebrail y Berard, 2012).
<https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption>

Mediciones de un solo hogar en Sceaux, Francia: 2,075,259 registros, uno por
minuto, del 2006-12-16 al 2010-11-26. El archivo `household_power_consumption.txt`
está separado por `;` y marca los faltantes con `?`.

| Variable | Descripción | Unidad |
|---|---|---|
| `Date`, `Time` | Fecha y hora de la medición | Sin unidad |
| `Global_active_power` | Potencia activa global, promedio por minuto | kW |
| `Global_reactive_power` | Potencia reactiva global, promedio por minuto | kW |
| `Voltage` | Voltaje, promedio por minuto | V |
| `Global_intensity` | Intensidad de corriente global, promedio por minuto | A |
| `Sub_metering_1` | Cocina (lavavajillas, horno, microondas) | Wh |
| `Sub_metering_2` | Lavandería (lavadora, secadora, refrigerador, luz) | Wh |
| `Sub_metering_3` | Calentador de agua y aire acondicionado | Wh |

## Estructura del proyecto

La práctica se integra al proyecto de las prácticas anteriores; estos son los
archivos que usa:

```
proyecto/
|-- config/
|   |-- rutas.py                      # Rutas centralizadas, incluidas las de la Práctica 6
|-- data/
|   |-- data-raw/                     # Archivo original de UCI (no se versiona ni se modifica)
|   |-- data-processed/               # Transacciones, comparación de algoritmos y reglas
|-- graphs/                           # Gráficas generadas por los scripts
|-- notebooks/
|   |-- practica6.ipynb               # Resultado de cada paso, base de la presentación
|-- presentacion/
|   |-- practica6.tex, practica6.pdf  # Presentación de 7 diapositivas
|-- scripts/
|   |-- practica6.sh                  # Ejecuta en orden todos los programas
|-- src/
|   |-- cleaning/preprocessing.py     # Lectura del crudo y marca de tiempo (de la Práctica 5)
|   |-- association/                  # Transacciones, Apriori, FP-Growth y reglas
|-- README.md
|-- requirements.txt
```

## Instalación

### Entorno

Requiere Python 3.11 o más reciente (las versiones de `requirements.txt` no
existen para Python 3.9).

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Datos

El archivo original supera los límites de GitHub, por lo que no se incluye en el repositorio.

1. Descargar el `.zip` desde la liga de UCI (sección [Dataset](#dataset)).
2. Descomprimirlo y colocar `household_power_consumption.txt` en `data/data-raw/`.

## Ejecución

Con el entorno activado y `household_power_consumption.txt` en `data/data-raw/`
(ver [Instalación](#instalación)), desde la raíz del proyecto:

```bash
./scripts/practica6.sh
```

El script ejecuta en orden los siguientes programas; cada uno también se puede
ejecutar por separado con `python -m`:

| # | Programa | Lee | Guarda |
|---|---|---|---|
| 1 | `src.association.activity_threshold` | `data-raw/household_power_consumption.txt` | `graphs/umbral_actividad.png`, `graphs/umbral_histograma.png` |
| 2 | `src.association.transaction_builder` | `data-raw/household_power_consumption.txt` | `data-processed/input_reglas_asociacion.csv` |
| 3 | `src.association.algorithm_comparison` | `input_reglas_asociacion.csv` | `data-processed/comparacion_apriori_fpgrowth.csv`, `data-processed/comparacion_items_ampliados.csv` |
| 4 | `src.association.comparison_plot` | `comparacion_apriori_fpgrowth.csv` | `graphs/apriori_fpgrowth_comparacion.png` |
| 5 | `src.association.rule_miner` | `input_reglas_asociacion.csv` | `data-processed/reglas_asociacion.csv` |
| 6 | `src.association.rule_plot` | `reglas_asociacion.csv` | `graphs/reglas_soporte_confianza.png` |
| 7 | `src.association.rule_interpretation` | `input_reglas_asociacion.csv`, `reglas_asociacion.csv` | `graphs/habitaciones_dia_franja.png`, `graphs/consumo_por_combinacion.png`, `graphs/reglas_principales.png` |

El programa 1 no es obligatorio para generar los datos: solo respalda la
elección del umbral de actividad.

## Construcción de las transacciones

- **Transacción:** una hora. Se promedian las variables globales y se suman los
  Wh de cada submedidor. Solo se conservan las horas con sus 60 minutos medidos,
  para que una hora incompleta no parezca de bajo consumo.
- **Ítems de habitación:** una habitación entra en la canasta
  (`habitaciones_activas`) si su submedidor supera **160 Wh en la hora**.

  | Submedidor | Ítem |
  |---|---|
  | `sub_metering_1` | Cocina |
  | `sub_metering_2` | Lavandería |
  | `sub_metering_3` | Climatización |

  No se usa `> 0` porque el consumo de fondo (por ejemplo, el refrigerador en la
  lavandería) marcaría como activa casi cualquier hora y daría ítems con soporte
  cercano al 100 %. El corte de 160 Wh está donde empieza el valle entre el
  consumo de fondo y el uso real en el histograma de cada habitación
  (`graphs/umbral_histograma.png`).
- **Día de la semana** (`dia_semana`): de Lunes a Domingo.
- **Tiempo del día** (`tiempo_dia`), con la hora de inicio incluida y la de fin
  excluida:

  | Franja | Horas |
  |---|---|
  | Madrugada | 00:00 a 05:59 |
  | Mañana | 06:00 a 11:59 |
  | Mediodía | 12:00 a 14:59 |
  | Tarde | 15:00 a 19:59 |
  | Noche | 20:00 a 23:59 |

En total hay 15 ítems: 3 habitaciones, 7 días y 5 franjas.

## Decisiones

- **Apriori contra FP-Growth:** se prueban 11 soportes mínimos, de 0.005 a 0.5,
  y se reporta la mediana de 5 ejecuciones. Los dos algoritmos encuentran los
  mismos itemsets con todos los soportes. Con estos 15 ítems Apriori es más
  rápido: cada hora tiene un solo día y una sola franja, así que solo pueden
  existir 383 itemsets (8 combinaciones de habitaciones × 8 opciones de día ×
  6 de franja, menos el vacío), y con soporte bajo no hay explosión.
- **Comparación con más ítems:** para medir los algoritmos con más ítems se
  repite la comparación de tiempos con 46 (la hora exacta y el mes en lugar de
  la franja), con soportes de 0.01 a 0.0002. Esta versión no se usa para
  generar reglas. Al bajar el soporte, el tiempo de Apriori crece más de 10
  veces y el de FP-Growth menos del doble; con soporte de 0.0005 o menos,
  FP-Growth es más rápido. Los tiempos cambian unas milésimas en cada
  ejecución, pero estas conclusiones se mantienen.
- **Soporte mínimo de 0.01:** con soportes más altos se pierden reglas de la cocina y la
  lavandería, que son las habitaciones menos frecuentes; con soportes muy bajos
  aparecen itemsets apoyados en pocas horas, que pueden deberse al azar.
- **Confianza mínima de 0.2:** con 0.5 solo quedarían reglas hacia la
  climatización, que está activa en cerca del 44 % de las horas. La confianza se
  usa como piso bajo y la fuerza de la asociación la decide el lift.
- **Lift mayor que 1,** con las reglas ordenadas por lift y luego por confianza.
- **Prueba chi² de cada regla:** con una tabla de 2 × 2 (horas con y sin el
  antecedente, con y sin el consecuente) se calcula la probabilidad de ver esa
  asociación si fueran independientes. Una regla es significativa si su valor p
  es menor que 0.05 dividido entre el número de reglas (corrección de
  Bonferroni, porque al probar 88 reglas algunas pasarían por azar). Las reglas
  no significativas se conservan en el CSV, porque cumplen lift mayor que 1,
  pero no se interpretan.

## Resultados

`data-processed/reglas_asociacion.csv` tiene 88 reglas, con antecedente,
consecuente, soporte, confianza, lift, `p_valor`, `tiene_habitacion` y
`significativa`. 74 reglas incluyen al menos una habitación; las 14 restantes
son solo de calendario (por ejemplo, Lunes ⇒ Tarde), tienen lift casi igual a 1
y reflejan cómo se reparten las horas entre días y franjas, no un hábito del
hogar.

65 de las 88 reglas son significativas. Las 23 que no lo son tienen lift menor
que 1.1: las 14 de solo calendario y 9 con habitación, como Cocina ⇒ Tarde o
Viernes ⇒ Climatización. Las reglas principales que se interpretan salen solo
de las significativas.

La interpretación de las reglas principales y su beneficio están en el notebook
y en la presentación.

## Entregables

| Entregable | Archivo |
|---|---|
| Presentación de 7 diapositivas | `presentacion/practica6.pdf` (fuente: `practica6.tex`) |
| Script completo | `scripts/practica6.sh` y `src/association/` |
| Notebook (opcional) | `notebooks/practica6.ipynb` |
| Dataset de entrada | `data/data-processed/input_reglas_asociacion.csv` |
| Tabla de reglas | `data/data-processed/reglas_asociacion.csv` |
| Comparación de algoritmos | `data/data-processed/comparacion_apriori_fpgrowth.csv`, `data/data-processed/comparacion_items_ampliados.csv` |
