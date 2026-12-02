from pathlib import Path
import json
import csv

import numpy as np
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "resultados/e23_subset_10GB"
OUTPUT = ROOT / "resultados/analisis_subset_e23"

OUTPUT.mkdir(parents=True, exist_ok=True)

data = json.loads(
    (INPUT / "predicciones.json").read_text(
        encoding="utf-8"
    )
)

records = data["imagenes"]

assert len(records) == 3113
assert len({r["imagen"] for r in records}) == 3113

expected_hash = (
    "01345a45e96537f50c1808c0b18c621428"
    "b9fbead6479766e05bfdd1800384f0"
)

assert data["checkpoint_sha256"] == expected_hash

for r in records:

    total = r["ancho"] * r["alto"]

    assert total > 0
    assert 0 <= r["pixeles_predichos"] <= total
    assert (INPUT / r["imagen"]).is_file()

    r["pixeles_totales"] = total

    r["cobertura_porcentaje"] = (
        100 * r["pixeles_predichos"] / total
    )

coverage = np.array([
    r["cobertura_porcentaje"] for r in records
])

positive = coverage[coverage > 0]

n = len(records)
detected = len(positive)
empty = n - detected


def statistics(values):

    if len(values) == 0:
        return None

    return {
        "minimo": float(values.min()),
        "maximo": float(values.max()),
        "media": float(values.mean()),
        "mediana": float(np.median(values)),
        "desviacion_estandar": float(values.std()),
        "q1": float(np.percentile(values, 25)),
        "q3": float(np.percentile(values, 75)),
        "p95": float(np.percentile(values, 95))
    }


ordered = sorted(
    records,
    key=lambda r: r["cobertura_porcentaje"]
)

nonempty = [
    r for r in ordered
    if r["pixeles_predichos"] > 0
]

total_pixels = sum(
    r["pixeles_totales"] for r in records
)

predicted_pixels = sum(
    r["pixeles_predichos"] for r in records
)

summary = {
    "checkpoint_sha256": data["checkpoint_sha256"],
    "arquitectura": data["arquitectura"],
    "umbral": data["umbral"],
    "factor_reduccion": data["factor_reduccion"],
    "dispositivo": data["dispositivo"],
    "imagenes": n,
    "segundos": data["segundos"],
    "imagenes_por_segundo": n / data["segundos"],
    "ms_por_imagen": 1000 * data["segundos"] / n,
    "con_detecciones": detected,
    "sin_detecciones": empty,
    "porcentaje_con_detecciones": 100 * detected / n,
    "porcentaje_sin_detecciones": 100 * empty / n,
    "pixeles_totales": total_pixels,
    "pixeles_predichos": predicted_pixels,
    "cobertura_global_porcentaje": (
        100 * predicted_pixels / total_pixels
    ),
    "cobertura_todas": statistics(coverage),
    "cobertura_con_detecciones": statistics(positive),
    "cinco_mayor_cobertura": ordered[-5:][::-1],
    "cinco_menor_cobertura_positiva": nonempty[:5]
}

(OUTPUT / "resumen_subset.json").write_text(
    json.dumps(summary, indent=2),
    encoding="utf-8"
)

with (OUTPUT / "cobertura_por_imagen.csv").open(
    "w", newline="", encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(records[0].keys())
    )

    writer.writeheader()
    writer.writerows(records)


# Grafica 1: presencia de detecciones.

plt.figure(figsize=(8, 5))

bars = plt.bar(
    ["Con detecciones", "Sin detecciones"],
    [detected, empty],
    color=["#7665B5", "#A8A8A8"]
)

plt.bar_label(bars, padding=4)
plt.ylabel("Cantidad de imagenes")
plt.title("Detecciones de E23 en el conjunto extendido")
plt.ylim(0, max(detected, empty) * 1.15)
plt.tight_layout()

plt.savefig(
    OUTPUT / "distribucion_detecciones.png",
    dpi=200
)

plt.close()


# Grafica 2: cobertura en imagenes no vacias.

if detected > 0:

    plt.figure(figsize=(9, 5))

    plt.hist(
        positive,
        bins=40,
        color="#7665B5",
        edgecolor="white"
    )

    plt.axvline(
        np.median(positive),
        color="#D14D72",
        linestyle="--",
        label="Mediana"
    )

    plt.xlabel("Superficie segmentada (%)")
    plt.ylabel("Frecuencia")
    plt.title("Distribucion de cobertura de E23")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        OUTPUT / "histograma_cobertura.png",
        dpi=200
    )

    plt.close()


print(json.dumps(summary, indent=2))

print(f"\nResultados guardados en: {OUTPUT}")