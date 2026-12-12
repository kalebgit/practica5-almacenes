"""
Interpretación de las reglas: cuándo se usa cada habitación y cuánto consume el hogar en las horas de cada regla.

Se ejecuta desde la raíz del proyecto con:
    python -m src.association.rule_interpretation
"""
import matplotlib.pyplot as plt
import polars as pl

from config.rutas import RUTA_GRAPHS, RUTA_INPUT_REGLAS, RUTA_PROYECTO, RUTA_REGLAS
from src.association.transaction_builder import TransactionBuilder
from src.eda.distribuciones import COLOR_DATOS, COLOR_TEXTO


class RuleInterpretation:
    """Relaciona las reglas encontradas con el horario de uso y el consumo del hogar."""

    # Reglas principales que se interpretan, sin repetir el mismo conjunto de ítems.
    TOP_RULES = 6

    # Color de lo que sirve de contexto en las gráficas.
    COLOR_CONTEXT = "#b8b8b3"

    # Gráfica de uso de cada habitación por día y franja, dentro de la carpeta de gráficas.
    HEATMAP_FILE = "habitaciones_dia_franja.png"

    # Gráfica del consumo según la combinación de habitaciones activas, dentro de la carpeta de gráficas.
    COMBINATION_FILE = "consumo_por_combinacion.png"

    # Gráfica de las reglas principales, dentro de la carpeta de gráficas.
    TOP_RULES_FILE = "reglas_principales.png"

    def __init__(self) -> None:
        """
        Lee las transacciones y las reglas guardadas.

        :raises FileNotFoundError: Si falta el archivo de transacciones o el de reglas.
        :raises ValueError: Si la tabla de reglas no marca cuáles tienen habitación o son significativas.
        """
        for path, command in [(RUTA_INPUT_REGLAS, "transaction_builder"), (RUTA_REGLAS, "rule_miner")]:
            if not path.exists():
                raise FileNotFoundError(
                    f"No se encontró {path.relative_to(RUTA_PROYECTO)}. "
                    f"Primero ejecuta: python -m src.association.{command}"
                )
        self.transactions = (
            pl.read_csv(RUTA_INPUT_REGLAS)
            .with_columns(pl.col("habitaciones_activas").fill_null(""))
            .with_columns(pl.col("hora").str.to_datetime())
        )
        self.rules = pl.read_csv(RUTA_REGLAS)
        missing = [column for column in ["tiene_habitacion", "significativa", "p_valor"] if column not in self.rules.columns]
        if missing:
            raise ValueError(f"A la tabla de reglas le faltan las columnas {', '.join(missing)}; vuelve a ejecutar rule_miner.")
        self.days = list(TransactionBuilder.WEEKDAY_NAMES.values())
        self.times = [name for _, _, name in TransactionBuilder.TIME_OF_DAY_RANGES]
        self.years = (self.transactions["hora"].max() - self.transactions["hora"].min()).days / 365.25
        self.overall_power = self.transactions["global_active_power"].mean()

    def item_condition(self, item: str) -> pl.Expr:
        """
        Construye la condición que cumple una hora cuando contiene el ítem.

        :param item: Una habitación, un día o una franja del día.
        :return: Expresión booleana sobre las transacciones.
        """
        if item in self.days:
            return pl.col("dia_semana") == item
        if item in self.times:
            return pl.col("tiempo_dia") == item
        return pl.col("habitaciones_activas").str.contains(item)

    def itemset_condition(self, itemset: str) -> pl.Expr:
        """
        Construye la condición que cumple una hora cuando contiene todos los ítems del conjunto.

        :param itemset: Ítems separados por coma, como vienen en la tabla de reglas.
        :return: Expresión booleana sobre las transacciones.
        """
        return pl.all_horizontal([self.item_condition(item) for item in itemset.split(", ")])

    def room_usage(self) -> pl.DataFrame:
        """
        Calcula en qué fracción de las horas de cada día y franja está activa cada habitación.

        :return: Una fila por día y franja con una columna de uso por habitación.
        """
        rooms = list(TransactionBuilder.ROOM_ITEMS.values())
        usage = (
            self.transactions
            .group_by("dia_semana", "tiempo_dia")
            .agg([self.item_condition(room).mean().alias(room) for room in rooms])
        )
        return usage

    def combination_power(self) -> pl.DataFrame:
        """
        Mide el consumo del hogar según la combinación de habitaciones activas en la hora.

        :return: Una fila por combinación con sus horas al año, la potencia media del hogar
            y la potencia media del submedidor de lavandería.
        """
        combinations = (
            self.transactions
            .with_columns(pl.col("habitaciones_activas").replace("", "Ninguna"))
            .group_by("habitaciones_activas")
            .agg(
                pl.len().alias("horas"),
                pl.col("global_active_power").mean().alias("potencia_media_kw"),
                (pl.col("sub_metering_2") / 1000).mean().alias("lavanderia_kw"),
            )
            .with_columns(
                (pl.col("horas") / self.years).alias("horas_por_anio"),
                (pl.col("potencia_media_kw") / self.overall_power).alias("veces_el_promedio"),
            )
            .sort("potencia_media_kw")
        )
        return combinations

    def top_rules(self) -> pl.DataFrame:
        """
        Toma las reglas significativas con habitación de mayor lift, sin repetir el mismo conjunto de ítems.
        Compara la potencia en las horas de la regla con la de las horas del antecedente sin el consecuente,
        y separa qué parte del aumento es el consumo de las habitaciones del consecuente y qué parte es el resto
        del hogar. Una habitación activa consume por definición más que el umbral, así que solo el resto
        mide si el hogar consume más de lo que suman esas habitaciones.

        :return: Una fila por regla con lift, confianza, valor p, horas al año, las dos potencias medias
            y el aumento separado en habitaciones del consecuente y resto del hogar.
        """
        item_to_column = {item: column for column, item in TransactionBuilder.ROOM_ITEMS.items()}
        rows = []
        seen = set()
        for antecedent, consequent, support, confidence, lift, p_value in (
            self.rules
            .filter(pl.col("tiene_habitacion") & pl.col("significativa"))
            .select("antecedente", "consecuente", "soporte", "confianza", "lift", "p_valor")
            .iter_rows()
        ):
            items = frozenset(antecedent.split(", ") + consequent.split(", "))
            if items in seen:
                continue
            seen.add(items)
            with_consequent = self.transactions.filter(
                self.itemset_condition(antecedent) & self.itemset_condition(consequent)
            )
            without_consequent = self.transactions.filter(
                self.itemset_condition(antecedent) & ~self.itemset_condition(consequent)
            )
            # Wh en una hora entre 1000 es la potencia media de la hora en kW.
            consequent_rooms = [item_to_column[item] for item in consequent.split(", ") if item in item_to_column]
            rooms_power = (pl.sum_horizontal(consequent_rooms) / 1000) if consequent_rooms else pl.lit(0.0)
            increase = (with_consequent["global_active_power"].mean()
                        - without_consequent["global_active_power"].mean())
            rooms_increase = (with_consequent.select(rooms_power).to_series().mean()
                              - without_consequent.select(rooms_power).to_series().mean())
            rows.append({
                "regla": f"{antecedent} ⇒ {consequent}",
                "soporte": support,
                "confianza": confidence,
                "lift": lift,
                "p_valor": p_value,
                "horas_por_anio": with_consequent.height / self.years,
                "potencia_regla_kw": with_consequent["global_active_power"].mean(),
                "potencia_sin_consecuente_kw": without_consequent["global_active_power"].mean(),
                "veces_el_promedio": with_consequent["global_active_power"].mean() / self.overall_power,
                "aumento_kw": increase,
                "aumento_habitaciones_consecuente_kw": rooms_increase,
                "aumento_resto_kw": increase - rooms_increase,
            })
            if len(rows) == self.TOP_RULES:
                break
        return pl.DataFrame(rows)

    def save(self, fig: plt.Figure, file_name: str) -> None:
        """
        Guarda una figura en la carpeta de gráficas.

        :param fig: Figura de matplotlib ya dibujada.
        :param file_name: Nombre del archivo dentro de la carpeta de gráficas.
        """
        fig.tight_layout()
        path = RUTA_GRAPHS / file_name
        fig.savefig(path, dpi=150)
        print(f"Gráfica guardada en {path.relative_to(RUTA_PROYECTO)}")

    def draw_room_usage(self, usage: pl.DataFrame) -> None:
        """
        Dibuja un mapa de calor de día por franja para cada habitación y guarda la gráfica.

        :param usage: Tabla de uso, como la devuelve room_usage.
        """
        rooms = list(TransactionBuilder.ROOM_ITEMS.values())
        fig, axes = plt.subplots(1, len(rooms), figsize=(12, 4))
        for ax, room in zip(axes, rooms):
            grid = [
                [
                    usage.filter((pl.col("dia_semana") == day) & (pl.col("tiempo_dia") == time))[room].item()
                    for time in self.times
                ]
                for day in self.days
            ]
            image = ax.imshow(grid, cmap="Blues", vmin=0, aspect="auto")
            for row, values in enumerate(grid):
                for column, value in enumerate(values):
                    ax.text(column, row, f"{value:.0%}", ha="center", va="center",
                            color="white" if value > max(map(max, grid)) * 0.6 else COLOR_TEXTO)
            ax.set(title=room, xticks=range(len(self.times)), yticks=range(len(self.days)))
            ax.set_xticklabels(self.times, rotation=30)
            ax.set_yticklabels(self.days)
            fig.colorbar(image, ax=ax)
        fig.suptitle("Fracción de horas con la habitación activa; cada mapa tiene su propia escala",
                     color=COLOR_TEXTO, x=0.01, ha="left")
        self.save(fig, self.HEATMAP_FILE)

    def draw_combination_power(self, combinations: pl.DataFrame) -> None:
        """
        Dibuja la potencia media del hogar por combinación de habitaciones activas y guarda la gráfica.
        Resalta la combinación de mayor consumo.

        :param combinations: Tabla de combinaciones, como la devuelve combination_power.
        """
        highest = combinations["potencia_media_kw"].max()
        colors = [COLOR_DATOS if power == highest else self.COLOR_CONTEXT
                  for power in combinations["potencia_media_kw"]]
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        bars = ax.barh(combinations["habitaciones_activas"], combinations["potencia_media_kw"], color=colors)
        for bar, power, hours in zip(bars, combinations["potencia_media_kw"], combinations["horas_por_anio"]):
            ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2,
                    f"{power:.1f} kW, {hours:.0f} h al año", va="center", color=COLOR_TEXTO)
        ax.axvline(self.overall_power, color=COLOR_TEXTO, linestyle=":")
        ax.set(xlabel="Potencia media del hogar (kW); punteada, el promedio", xlim=(0, highest * 1.6))
        fig.suptitle("Consumo según las habitaciones activas", color=COLOR_TEXTO, x=0.01, ha="left")
        self.save(fig, self.COMBINATION_FILE)

    def draw_top_rules(self, top: pl.DataFrame) -> None:
        """
        Dibuja, para cada regla principal, la potencia en las horas del antecedente sin el consecuente
        y en las horas de la regla completa. Guarda la gráfica.

        :param top: Tabla de reglas principales, como la devuelve top_rules.
        """
        ordered = top.sort("potencia_regla_kw")
        positions = range(ordered.height)
        fig, ax = plt.subplots(figsize=(6.5, 4.2))
        ax.barh([position + 0.2 for position in positions], ordered["potencia_sin_consecuente_kw"],
                height=0.4, color=self.COLOR_CONTEXT)
        ax.barh([position - 0.2 for position in positions], ordered["potencia_regla_kw"],
                height=0.4, color=COLOR_DATOS)
        ax.set(yticks=positions, xlabel="Potencia media del hogar (kW)")
        ax.set_yticklabels(ordered["regla"])
        fig.suptitle("Gris: antecedente sin consecuente; azul: regla completa", color=COLOR_TEXTO, x=0.01, ha="left")
        self.save(fig, self.TOP_RULES_FILE)


if __name__ == "__main__":
    pl.Config.set_float_precision(3)
    pl.Config.set_fmt_str_lengths(60)
    pl.Config.set_tbl_rows(40)
    pl.Config.set_tbl_cols(20)
    interpretation = RuleInterpretation()
    usage = interpretation.room_usage()
    print("Uso de cada habitación por día y franja")
    print(usage.sort("dia_semana", "tiempo_dia"))
    interpretation.draw_room_usage(usage)
    print(f"Años de registro: {interpretation.years:.1f}; potencia media: {interpretation.overall_power:.2f} kW")
    combinations = interpretation.combination_power()
    print("Consumo según las habitaciones activas")
    print(combinations)
    interpretation.draw_combination_power(combinations)
    top = interpretation.top_rules()
    print("Reglas principales")
    print(top)
    interpretation.draw_top_rules(top)
