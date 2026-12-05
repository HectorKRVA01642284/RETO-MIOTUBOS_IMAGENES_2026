# Segmentación de miotubos en imágenes de microscopía

## Reproducción de los resultados finales

El modelo seleccionado **E23** pondera U-Net propia (25 %), U-Net con ResNet-18 (25 %) y Swin-T (50 %). Genera máscaras binarias 0/255 al tamaño original, con reducción por 4 y umbral 0.57.

| Referencia en las 42 imágenes de validación | Precisión | Sensibilidad |
|---|---:|---:|
| PNG, evaluación original | 58.68 % | 64.18 % |
| YOLO, evaluación complementaria | 61.35 % | 64.99 % |

Las dos evaluaciones comparan las mismas predicciones con referencias distintas. La validación se reutilizó para seleccionar el modelo. En la reproducción PNG de Elisheba el Dice fue 0.613049. La [metodología final](docs/08-analisis-experimental-final.md) describe también el desacuerdo, el consenso, el procesamiento de 3,113 imágenes y los límites de interpretación.

- [Comandos para reproducir la evaluación y el análisis](docs/08-analisis-experimental-final.md#8-reproducibilidad-y-evidencias)
- [Métricas, CSV y gráficas publicadas](experimentos/analisis-final/)
- [Configuración y SHA-256 del checkpoint](configuracion/modelo-provisional.json)
- [Checkpoint en Releases](https://github.com/HectorKRVA01642284/RETO-MIOTUBOS_IMAGENES_2026/releases/tag/modelo-provisional-e23)

### Inferencia rápida

Desde la raíz del repositorio, activa un entorno virtual con Python 3.12. PyTorch usa CUDA si está disponible o CPU en caso contrario.

```bash
python -m pip install -r requirements-modelo.txt
python descargar_modelo.py
python predecir_checkpoint.py modelos/miotubos-e23-provisional.pt ruta/a/imagenes resultados/demo --limite 3
```

El descargador verifica el checkpoint de Releases. El exportador escribe las máscaras y un manifiesto en la carpeta de salida. Para procesar todos los PNG de la carpeta, omite `--limite 3`. La exportación original se verificó con lote 2 y el exportador portátil usado en la reproducción trabaja con lote 1.

Los datasets se descargan desde OneDrive institucional. Los 42 paneles comparativos pueden regenerarse localmente y quedan bajo `resultados/`, excluida por Git.

## Reproducir el análisis completo

Activa un entorno virtual con Python 3.12. Descarga los datos de
[OneDrive institucional](https://tecmx-my.sharepoint.com/shared?listurl=https%3A%2F%2Ftecmx%2Dmy%2Esharepoint%2Ecom%2Fpersonal%2Fgildardo%5Fsanchez%5Ftec%5Fmx1%2FDocuments&id=%2Fpersonal%2Fgildardo%5Fsanchez%5Ftec%5Fmx1%2FDocuments%2FMiotubos%5F2026&share=cgr%2DJdPhqM5oTJVDem32ysYjEgUCyPb9d42UTHNkbTutAy8ZUw) con tu cuenta del curso y descomprímelos
hasta obtener estas rutas:

| Ruta local | Contenido |
|---|---|
| `datasets/vt/images/` | Imágenes de microscopía del conjunto etiquetado |
| `datasets/vt/masks_png/` | Máscaras de referencia con los mismos nombres |
| `datasets/subset_10GB/` | PNG del conjunto extendido, directamente en la carpeta |

```bash
python -m pip install -r requirements-analisis.txt
python reproducir_e23.py validacion
python reproducir_e23.py paneles
python reproducir_e23.py subset
```

- **Validación** prepara las 42 imágenes fijas y ejecuta evaluación PNG, desacuerdo y consenso.
- **Paneles** es opcional y se ejecuta después de validación. Genera los paneles visuales y los 42 mapas comparativos en local.
- **Subset** es opcional e independiente de la validación. Exporta máscaras y calcula la cobertura sin evaluar exactitud biológica.

Los comandos escriben en `resultados/`. Compara los JSON y las gráficas generadas con
[las evidencias publicadas](experimentos/analisis-final/). La [guía experimental](docs/08-analisis-experimental-final.md#8-reproducibilidad-y-evidencias) contiene los comandos individuales y sus salidas.

## Piloto histórico

El [informe del piloto](docs/informe-final.md) y sus registros se conservan como antecedentes.
La [versión histórica del repositorio](https://github.com/HectorKRVA01642284/RETO-MIOTUBOS_IMAGENES_2026/tree/70ac9ac) conserva los scripts del piloto y la presentación de avance.
