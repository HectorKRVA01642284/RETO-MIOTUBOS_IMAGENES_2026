from pathlib import Path
import json
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent

MASKS = ROOT / "datasets/vt/masks_png"
PREDICTIONS = ROOT / "resultados/e23_validacion"
PARTITION = ROOT / "particiones/piloto/validacion.txt"

names = PARTITION.read_text(
    encoding="utf-8"
).splitlines()

assert len(names) == len(set(names)) == 42

TP = 0
FP = 0
FN = 0

records = []

for name in names:
    reference = np.asarray(
        Image.open(MASKS / name).convert("L")
    ) > 0

    prediction = np.asarray(
        Image.open(PREDICTIONS / name).convert("L")
    ) > 0

    if reference.shape != prediction.shape:
        raise ValueError(f"Dimensiones incompatibles: {name}")

    tp = int(np.count_nonzero(reference & prediction))
    fp = int(np.count_nonzero(~reference & prediction))
    fn = int(np.count_nonzero(reference & ~prediction))

    TP += tp
    FP += fp
    FN += fn

    records.append({
        "imagen": name,
        "tp": tp,
        "fp": fp,
        "fn": fn
    })


def divide(a, b):
    return a / b if b else None


precision = divide(TP, TP + FP)
recall = divide(TP, TP + FN)
dice = divide(2 * TP, 2 * TP + FP + FN)
iou = divide(TP, TP + FP + FN)

results = {
    "modelo": "E23",
    "particion": "validacion",
    "referencia": "PNG",
    "imagenes": len(names),
    "pixeles": {
        "tp": TP,
        "fp": FP,
        "fn": FN
    },
    "metricas_micro": {
        "precision": precision,
        "sensibilidad": recall,
        "dice": dice,
        "iou": iou
    },
    "resultados_por_imagen": records
}

destination = PREDICTIONS / "metricas_validacion.json"

destination.write_text(
    json.dumps(results, indent=2),
    encoding="utf-8"
)

print("\n=== EVALUACION GLOBAL E23 ===")
print(f"Imagenes: {len(names)}")
print(f"TP: {TP:,}")
print(f"FP: {FP:,}")
print(f"FN: {FN:,}")
print(f"Precision: {precision:.6f}")
print(f"Sensibilidad: {recall:.6f}")
print(f"Dice: {dice:.6f}")
print(f"IoU: {iou:.6f}")
print(f"\nResultados guardados en: {destination}")