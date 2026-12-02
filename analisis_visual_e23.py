
from pathlib import Path
import json
import numpy as np
from PIL import Image, ImageDraw

# 1. Rutas de nuestros archivos
ROOT = Path(__file__).resolve().parent

IMAGES = ROOT / "datasets/vt/images"
MASKS = ROOT / "datasets/vt/masks_png"
PREDICTIONS = ROOT / "resultados/primera_inferencia"
OUTPUT = ROOT / "resultados/analisis_visual_e23"

OUTPUT.mkdir(parents=True, exist_ok=True)

# 2. Leer el manifiesto de predicciones
manifest = json.loads(
    (PREDICTIONS / "predicciones.json").read_text(
        encoding="utf-8"
    )
)

# 3. Procesar cada imagen
for item in manifest["imagenes"]:
    name = item["imagen"]

    original = Image.open(IMAGES / name).convert("RGB")
    reference = Image.open(MASKS / name).convert("L")
    prediction = Image.open(PREDICTIONS / name).convert("L")

    # Comprobar dimensiones
    if not original.size == reference.size == prediction.size:
        raise ValueError(f"Dimensiones incompatibles: {name}")

    # Convertir las máscaras a valores booleanos
    ref = np.array(reference) > 0
    pred = np.array(prediction) > 0

    # Normalizar las mascaras para su visualizacion
    reference = Image.fromarray(ref.astype(np.uint8) * 255)
    prediction = Image.fromarray(pred.astype(np.uint8) * 255)

    # 4. Clasificar los píxeles
    tp = ref & pred
    fp = ~ref & pred
    fn = ref & ~pred

    # 5. Crear mapa de errores
    comparison = np.zeros((*ref.shape, 3), dtype=np.uint8)

    comparison[tp] = [34, 197, 94]   # Verde: TP
    comparison[fp] = [239, 68, 68]   # Rojo: FP
    comparison[fn] = [59, 130, 246]  # Azul: FN

    comparison = Image.fromarray(comparison)

        # Superponer los resultados sobre la imagen original
    overlay = np.array(original).copy()
    alpha = 0.55

    for region, color in [
        (tp, [34, 197, 94]),
        (fp, [239, 68, 68]),
        (fn, [59, 130, 246])
    ]:
        overlay[region] = (
            (1 - alpha) * overlay[region]
            + alpha * np.array(color)
        ).astype(np.uint8)

    overlay = Image.fromarray(overlay)
    overlay.save(OUTPUT / f"overlay_{name}")

    # 6. Calcular métricas
    TP = int(tp.sum())
    FP = int(fp.sum())
    FN = int(fn.sum())

    precision = TP / (TP + FP) if TP + FP else None
    recall = TP / (TP + FN) if TP + FN else None
    dice = 2 * TP / (2 * TP + FP + FN) if 2 * TP + FP + FN else None
    iou = TP / (TP + FP + FN) if TP + FP + FN else None

    def fmt(value):
        return f"{value:.4f}" if value is not None else "N/A"

    # 7. Construir panel visual
    w, h = 864, 648
    pad = 20
    header = 30

    canvas = Image.new(
        "RGB",
        (2 * w + 3 * pad, 2 * h + 3 * pad + 2 * header + 70),
        "#18202c"
    )

    draw = ImageDraw.Draw(canvas)

    panels = [
        ("Imagen original", original),
        ("Mascara de referencia", reference),
        ("Prediccion E23", prediction),
        ("Comparacion de errores", comparison)
    ]

    for i, (title, image) in enumerate(panels):
        col = i % 2
        row = i // 2

        x = pad + col * (w + pad)
        y = pad + row * (h + pad + header)

        draw.text((x, y), title, fill="white")

        resampling = (
            Image.Resampling.LANCZOS
            if i == 0
            else Image.Resampling.NEAREST
        )

        canvas.paste(
            image.convert("RGB").resize((w, h), resampling),
            (x, y + header)
        )

    footer = canvas.height - 65

    draw.text(
        (pad, footer),
        f"Precision: {fmt(precision)} | Recall: {fmt(recall)} "
        f"| Dice: {fmt(dice)} | IoU: {fmt(iou)}",
        fill="white"
    )

    draw.text(
        (pad, footer + 25),
        "Verde: TP | Rojo: FP | Azul: FN",
        fill="white"
    )

    # 8. Guardar resultados
    destination = OUTPUT / f"panel_{name}"
    canvas.save(destination)

    print(f"\nImagen: {name}")
    print(f"Precision: {fmt(precision)}")
    print(f"Sensibilidad: {fmt(recall)}")
    print(f"Dice: {fmt(dice)}")
    print(f"IoU: {fmt(iou)}")
    print(f"Panel guardado: {destination}")

print("\nAnalisis visual completado.")
