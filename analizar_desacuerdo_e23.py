from pathlib import Path
import json

import numpy as np
from PIL import Image
import torch

from unet import build_model, probability_maps


ROOT = Path(__file__).resolve().parent

CHECKPOINT = ROOT / "modelos/miotubos-e23-provisional.pt"
IMAGES = ROOT / "resultados/entrada_validacion"
MASKS = ROOT / "datasets/vt/masks_png"
BASELINE = ROOT / "resultados/e23_validacion"
OUTPUT = ROOT / "resultados/desacuerdo_e23"

OUTPUT.mkdir(parents=True, exist_ok=True)

torch.set_num_threads(6)
torch.backends.cudnn.deterministic = True

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

cp = torch.load(
    CHECKPOINT,
    map_location="cpu",
    weights_only=True
)

assert cp["arquitectura"] == "ensemble_swin"
assert not cp.get("inferencia_tta")
assert not cp.get("inferencia_teselas")

model = build_model(
    cp["arquitectura"],
    cp["media"],
    cp["std"]
)

model.load_state_dict(cp["modelo"])
model.to(device, memory_format=torch.channels_last).eval()

factor = cp["factor_reduccion"]
threshold = np.float32(cp["umbral"])

networks = {
    "unet": model.base.members[0],
    "resnet18": model.base.members[1],
    "swin": model.candidate,
    "ensemble": model
}

totals = {
    name: {"tp": 0, "fp": 0, "fn": 0}
    for name in networks
}

rescued = 0
suppressed = 0
disagreement = 0
baseline_difference = 0

names = (
    ROOT / "particiones/piloto/validacion.txt"
).read_text(encoding="utf-8").splitlines()

assert len(names) == len(set(names)) == 42

print(f"Dispositivo: {device}")
print(f"Umbral: {threshold:.2f}")
print(f"Alpha Swin: {model.alpha.item():.4f}")
print(f"Imagenes: {len(names)}")

with torch.inference_mode():

    for i, name in enumerate(names, start=1):

        with Image.open(IMAGES / name) as image:
            width, height = image.size

            assert width % factor == 0
            assert height % factor == 0

            raw = np.array(
                image.convert("L").resize(
                    (width // factor, height // factor),
                    Image.Resampling.BOX
                )
            )

        with Image.open(MASKS / name) as image:
            ref = np.asarray(image.convert("L")) > 0

        assert ref.shape == (height, width)

        predictions = {}

        for label, network in networks.items():

            probability = probability_maps(
                network,
                [raw],
                cp["media"],
                cp["std"],
                device
            )[0]

            mask = probability >= threshold

            pred = np.repeat(
                np.repeat(mask, factor, axis=0),
                factor,
                axis=1
            )

            predictions[label] = pred

            totals[label]["tp"] += int(
                (pred & ref).sum()
            )

            totals[label]["fp"] += int(
                (pred & ~ref).sum()
            )

            totals[label]["fn"] += int(
                (~pred & ref).sum()
            )

        u = predictions["unet"]
        r = predictions["resnet18"]
        s = predictions["swin"]
        e = predictions["ensemble"]

        any_positive = u | r | s
        all_positive = u & r & s

        # Positivos anotados detectados por alguna red
        # individual, pero descartados por el ensemble.
        rescued += int(
            (any_positive & ~e & ref).sum()
        )

        # Positivos fuera de referencia que el
        # ensemble consigue descartar.
        suppressed += int(
            (any_positive & ~e & ~ref).sum()
        )

        disagreement += int(
            (any_positive & ~all_positive).sum()
        )

        # Verificar contra la inferencia anterior.
        with Image.open(BASELINE / name) as image:
            baseline = np.asarray(image.convert("L")) > 0

        baseline_difference += int(
            (baseline != e).sum()
        )

        # Mapa de votos de las tres redes.
        votes = (
            u.astype(np.uint8)
            + r.astype(np.uint8)
            + s.astype(np.uint8)
        )

        colors = np.array([
            [0, 0, 0],
            [239, 68, 68],
            [250, 204, 21],
            [34, 197, 94]
        ], dtype=np.uint8)

        vote_map = Image.fromarray(colors[votes])
        vote_map.save(OUTPUT / f"votos_{name}")

        print(f"[{i}/{len(names)}] {name}")


def metrics(counts):
    tp = counts["tp"]
    fp = counts["fp"]
    fn = counts["fn"]

    def divide(a, b):
        return a / b if b else None

    return {
        "precision": divide(tp, tp + fp),
        "sensibilidad": divide(tp, tp + fn),
        "dice": divide(2 * tp, 2 * tp + fp + fn),
        "iou": divide(tp, tp + fp + fn)
    }


report = {
    "imagenes": len(names),
    "umbral": float(threshold),
    "alpha_swin": model.alpha.item(),
    "resultados": {
        name: {
            **counts,
            **metrics(counts)
        }
        for name, counts in totals.items()
    },
    "positivos_anotados_descartados": rescued,
    "positivos_fuera_referencia_suprimidos": suppressed,
    "pixeles_con_desacuerdo": disagreement,
    "diferencias_con_inferencia_previa": baseline_difference
}

print("\n=== RESULTADOS POR RED ===")

for name, counts in totals.items():
    print(f"\n{name.upper()}")

    for metric, value in metrics(counts).items():
        formatted = (
            f"{value:.6f}" if value is not None else "N/A"
        )
        print(f"{metric}: {formatted}")

print("\n=== DESACUERDO ===")
print(f"Positivos anotados descartados: {rescued:,}")
print(f"Positivos fuera de referencia suprimidos: {suppressed:,}")
print(f"Pixeles con desacuerdo: {disagreement:,}")
print(f"Diferencias con inferencia previa: {baseline_difference:,}")

destination = OUTPUT / "metricas_desacuerdo.json"

destination.write_text(
    json.dumps(report, indent=2),
    encoding="utf-8"
)

print(f"\nResultados guardados en: {destination}")