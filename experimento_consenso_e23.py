from pathlib import Path
import json

import numpy as np
from PIL import Image
from scipy import ndimage


ROOT = Path(__file__).resolve().parent

MASKS = ROOT / "datasets/vt/masks_png"
BASELINE = ROOT / "resultados/e23_validacion"
VOTES = ROOT / "resultados/desacuerdo_e23"
OUTPUT = ROOT / "resultados/experimento_consenso_e23"

names = (
    ROOT / "particiones/piloto/validacion.txt"
).read_text(encoding="utf-8").splitlines()

assert len(names) == len(set(names)) == 42

variants = [
    "e23_original",
    "consenso_libre",
    "consenso_conectado"
]

totals = {
    v: {"tp": 0, "fp": 0, "fn": 0,
        "recuperados": 0,
        "recuperados_anotados": 0,
        "recuperados_fuera_referencia": 0}
    for v in variants
}

records = []

for v in variants:
    (OUTPUT / v).mkdir(
        parents=True, exist_ok=True
    )


def load_binary(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L")) > 0


def ratio(a, b):
    return a / b if b else None


def metrics(tp, fp, fn):
    return {
        "precision": ratio(tp, tp + fp),
        "sensibilidad": ratio(tp, tp + fn),
        "dice": ratio(2 * tp, 2 * tp + fp + fn),
        "iou": ratio(tp, tp + fp + fn)
    }


# Conectividad de ocho vecinos.
structure = np.ones((3, 3), dtype=bool)

for i, name in enumerate(names, start=1):

    ref = load_binary(MASKS / name)
    base = load_binary(BASELINE / name)

    with Image.open(VOTES / f"votos_{name}") as image:
        votes = np.array(image.convert("RGB"))

    assert ref.shape == base.shape
    assert votes.shape[:2] == base.shape

    # Identificar las categorias de votos.
    black = np.all(votes == [0, 0, 0], axis=2)
    red = np.all(votes == [239, 68, 68], axis=2)
    yellow = np.all(votes == [250, 204, 21], axis=2)
    green = np.all(votes == [34, 197, 94], axis=2)

    assert np.all(black | red | yellow | green)

    # Candidatos respaldados por dos o tres redes.
    consensus = yellow | green

    # Variante 1: conservar E23.
    original = base.copy()

    # Variante 2: aceptar todo el consenso.
    free = base | consensus

    # Variante 3: aceptar consenso conectado a E23.
    connected = ndimage.binary_propagation(
        base,
        structure=structure,
        mask=free
    )

    assert np.all(~base | connected)
    assert np.all(~connected | free)

    predictions = {
        "e23_original": original,
        "consenso_libre": free,
        "consenso_conectado": connected
    }

    record = {"imagen": name, "resultados": {}}

    for variant, pred in predictions.items():

        tp = int((pred & ref).sum())
        fp = int((pred & ~ref).sum())
        fn = int((~pred & ref).sum())

        added = pred & ~base

        counts = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "recuperados": int(added.sum()),
            "recuperados_anotados": int(
                (added & ref).sum()
            ),
            "recuperados_fuera_referencia": int(
                (added & ~ref).sum()
            )
        }

        for key, value in counts.items():
            totals[variant][key] += value

        record["resultados"][variant] = {
            **counts,
            **metrics(tp, fp, fn)
        }

        Image.fromarray(
            pred.astype(np.uint8) * 255
        ).save(OUTPUT / variant / name)

    records.append(record)

    print(f"[{i}/{len(names)}] {name}")


# Verificar que reproducimos el E23 original.
assert totals["e23_original"]["tp"] == 1276175
assert totals["e23_original"]["fp"] == 898769
assert totals["e23_original"]["fn"] == 712252

results = {}

print("\nRESULTADOS GLOBALES")

for variant, counts in totals.items():

    m = metrics(
        counts["tp"],
        counts["fp"],
        counts["fn"]
    )

    results[variant] = {**counts, **m}

    print(f"\n{variant}")

    for key, value in m.items():
        print(f"{key}: {value:.6f}")

    print(
        "Pixeles recuperados:",
        counts["recuperados"]
    )

    print(
        "Recuperados anotados:",
        counts["recuperados_anotados"]
    )

    print(
        "Recuperados fuera de referencia:",
        counts["recuperados_fuera_referencia"]
    )


report = {
    "imagenes": len(names),
    "umbral_original": 0.57,
    "votos_minimos": 2,
    "conectividad": 8,
    "resultados": results,
    "por_imagen": records
}

path = OUTPUT / "metricas_consenso.json"

path.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print(f"\nResultados guardados en: {path}")