from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent

IMAGES = ROOT / "resultados/entrada_validacion"
MASKS = ROOT / "datasets/vt/masks_png"
PREDICTIONS = ROOT / "resultados/e23_validacion"
VOTES = ROOT / "resultados/desacuerdo_e23"
OUTPUT = ROOT / "resultados/paneles_desacuerdo_e23"

OUTPUT.mkdir(parents=True, exist_ok=True)

W, H = 864, 648
HEADER = 45
FOOTER = 100
GAP = 12

ALPHA = 0.55

try:
    font = ImageFont.truetype("arial.ttf", 24)
    small_font = ImageFont.truetype("arial.ttf", 18)
except OSError:
    font = ImageFont.load_default()
    small_font = font

names = (
    ROOT / "particiones/piloto/validacion.txt"
).read_text(encoding="utf-8").splitlines()

assert len(names) == len(set(names)) == 42


def load_binary(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("L")) > 0


def visible_mask(mask):
    return Image.fromarray(
        mask.astype(np.uint8) * 255
    ).convert("RGB")


for i, name in enumerate(names, start=1):

    with Image.open(IMAGES / name) as image:
        original = image.convert("RGB")

    ref = load_binary(MASKS / name)
    pred = load_binary(PREDICTIONS / name)

    with Image.open(VOTES / f"votos_{name}") as image:
        votes = np.array(image.convert("RGB"))

    raw = np.array(original)

    assert ref.shape == pred.shape == raw.shape[:2]
    assert votes.shape == raw.shape

    # Superponer exclusivamente los pixeles
    # detectados por al menos una red.
    active = np.any(votes != 0, axis=2)

    overlay = raw.copy()

    overlay[active] = (
        (1 - ALPHA) * raw[active]
        + ALPHA * votes[active]
    ).astype(np.uint8)

    overlay = Image.fromarray(overlay)

    # Metricas de E23 por imagen.
    tp = int((pred & ref).sum())
    fp = int((pred & ~ref).sum())
    fn = int((~pred & ref).sum())

    def fmt(a, b):
        return f"{a / b:.4f}" if b else "N/A"

    precision = fmt(tp, tp + fp)
    recall = fmt(tp, tp + fn)
    dice = fmt(2 * tp, 2 * tp + fp + fn)
    iou = fmt(tp, tp + fp + fn)

    # Conteo de pixeles por numero de votos.
    one = int(np.all(
        votes == [239, 68, 68], axis=2
    ).sum())

    two = int(np.all(
        votes == [250, 204, 21], axis=2
    ).sum())

    three = int(np.all(
        votes == [34, 197, 94], axis=2
    ).sum())

    assert one + two + three == int(active.sum())

    # Construccion del panel.
    panel = Image.new(
        "RGB",
        (
            2 * W + GAP,
            2 * (H + HEADER) + GAP + FOOTER
        ),
        (22, 22, 26)
    )

    draw = ImageDraw.Draw(panel)

    sections = [
        ("Imagen original", original),
        ("Mascara de referencia", visible_mask(ref)),
        ("Prediccion E23", visible_mask(pred)),
        ("Concordancia entre redes", overlay)
    ]

    for j, (title, image) in enumerate(sections):

        x = (j % 2) * (W + GAP)
        y = (j // 2) * (H + HEADER + GAP)

        draw.text(
            (x + 12, y + 10),
            title,
            font=font,
            fill="white"
        )

        resampling = (
            Image.Resampling.NEAREST
            if j in (1, 2)
            else Image.Resampling.LANCZOS
        )

        panel.paste(
            image.resize((W, H), resampling),
            (x, y + HEADER)
        )

    y = 2 * (H + HEADER) + GAP + 8

    draw.text(
        (12, y),
        f"Precision: {precision} | Sensibilidad: {recall}"
        f" | Dice: {dice} | IoU: {iou}",
        font=small_font,
        fill="white"
    )

    legend = [
        ((239, 68, 68), f"1 red: {one:,}"),
        ((250, 204, 21), f"2 redes: {two:,}"),
        ((34, 197, 94), f"3 redes: {three:,}")
    ]

    for j, (color, label) in enumerate(legend):

        x = 12 + j * 350

        draw.rectangle(
            (x, y + 32, x + 20, y + 52),
            fill=color
        )

        draw.text(
            (x + 30, y + 30),
            label,
            font=small_font,
            fill="white"
        )

    panel.save(
        OUTPUT / f"panel_{name}"
    )

    print(f"[{i}/{len(names)}] {name}")

print(f"\n{len(names)} paneles guardados en:")
print(OUTPUT)