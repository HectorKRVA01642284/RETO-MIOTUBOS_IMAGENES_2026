"""Ejecuta la reproducción de E23 desde la raíz del repositorio."""

import argparse
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
CHECKPOINT = 'modelos/miotubos-e23-provisional.pt'


def run(script, *args):
    command = [sys.executable, script, *args]
    print('> ' + ' '.join(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('flujo', choices=['validacion', 'paneles', 'subset'])
    args = parser.parse_args()

    if args.flujo == 'validacion':
        run('preparar_validacion_e23.py')
        run('descargar_modelo.py')
        run('predecir_checkpoint.py', CHECKPOINT,
            'resultados/entrada_validacion', 'resultados/e23_validacion')
        run('evaluar_e23_validacion.py')
        run('analizar_desacuerdo_e23.py')
        run('experimento_consenso_e23.py')
    elif args.flujo == 'paneles':
        votes = ROOT / 'resultados/desacuerdo_e23/metricas_desacuerdo.json'
        if not votes.is_file():
            parser.error('ejecuta primero el flujo validacion')
        run('descargar_modelo.py')
        run('predecir_checkpoint.py', CHECKPOINT, 'datasets/vt/images',
            'resultados/primera_inferencia', '--limite', '3')
        run('analisis_visual_e23.py')
        run('visualizar_desacuerdo_e23.py')
    else:
        if not any((ROOT / 'datasets/subset_10GB').glob('*.png')):
            parser.error('coloca los PNG directamente en datasets/subset_10GB/')
        run('descargar_modelo.py')
        run('predecir_checkpoint.py', CHECKPOINT,
            'datasets/subset_10GB', 'resultados/e23_subset_10GB')
        run('analizar_subset_e23.py')


if __name__ == '__main__':
    main()
