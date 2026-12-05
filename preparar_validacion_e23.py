"""Prepara las 42 entradas de validación que usa el análisis de E23."""

from pathlib import Path
from shutil import copyfile


def main():
    root = Path(__file__).resolve().parent
    names = (root / "particiones/piloto/validacion.txt").read_text(
        encoding="utf-8"
    ).splitlines()
    if len(names) != 42 or len(set(names)) != 42:
        raise ValueError("La partición de validación debe contener 42 nombres únicos.")

    dataset = root / "datasets/vt"
    for subdir in ("images", "masks_png"):
        missing = [name for name in names if not (dataset / subdir / name).is_file()]
        if missing:
            raise FileNotFoundError(
                f"Faltan {len(missing)} archivos en {dataset / subdir}: {missing[0]}"
            )

    destination = root / "resultados/entrada_validacion"
    extra = {path.name for path in destination.glob("*.png")} - set(names)
    if extra:
        raise ValueError(f"Mueve los PNG ajenos a la partición fuera de {destination}.")
    destination.mkdir(parents=True, exist_ok=True)
    for name in names:
        copyfile(dataset / "images" / name, destination / name)
    print(f"Preparadas {len(names)} imágenes en {destination}")


if __name__ == "__main__":
    main()
