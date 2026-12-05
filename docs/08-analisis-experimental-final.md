# 08. Análisis experimental final del modelo E23

## 1. Objetivo y alcance

Reproducir la inferencia del modelo provisional E23, caracterizar sus errores respecto de las anotaciones disponibles, explorar una estrategia de consenso espacial y evaluar su capacidad de procesamiento sobre el conjunto extendido. Los experimentos no implican reentrenamiento ni modificación de los pesos del modelo.

La evaluación cuantitativa utiliza las 42 imágenes de validación de la partición piloto. Dado que esta partición ya se utilizó para seleccionar el modelo, los resultados no constituyen una evaluación independiente de generalización.

## 2. Reproducción del modelo provisional

Se utilizó el checkpoint `modelos/miotubos-e23-provisional.pt`, correspondiente al ensamble de tres arquitecturas: U-Net propia (25 %), U-Net con ResNet-18 (25 %) y Swin-T con decodificador de segmentación (50 %). La combinación se realiza sobre las probabilidades por píxel:

$$p_{E23}=0.25p_{UNet}+0.25p_{ResNet18}+0.50p_{Swin}.$$

Las imágenes originales de 2592 × 1944 píxeles se convierten a escala de grises y se reducen a 648 × 486 mediante remuestreo BOX. Se aplica la normalización definida por el checkpoint, un umbral de 0.57 y una expansión de la máscara binaria mediante vecino más cercano hasta la resolución original. No se utiliza inferencia por teselas ni TTA.

**Entorno de reproducción:** Python 3.12.10, PyTorch 2.11.0+cu130, torchvision 0.26.0+cu130, NVIDIA GeForce RTX 5070 Laptop GPU, CUDA.

**SHA-256 del checkpoint:** `01345a45e96537f50c1808c0b18c621428b9fbead6479766e05bfdd1800384f0`.

### Resultados sobre validación PNG

| Métrica | E23 original | Reproducción |
|---|---:|---:|
| Precisión | 58.6768 % | 58.6762 % |
| Sensibilidad | 64.1803 % | 64.1801 % |
| Dice | 0.613053 | 0.613049 |
| IoU | 0.442016 | 0.442012 |

La reproducción obtuvo 1,276,175 verdaderos positivos (TP), 898,769 falsos positivos (FP) y 712,252 falsos negativos (FN), definidos respecto de las máscaras PNG disponibles. Las métricas se calculan acumulando los conteos de píxeles de las 42 imágenes (microagregación):

- Precisión = TP / (TP + FP).
- Sensibilidad = TP / (TP + FN).
- Dice = 2TP / (2TP + FP + FN).
- IoU = TP / (TP + FP + FN).

La exportación original se verificó con lote 2 y esta reproducción utilizó el exportador portátil con lote 1. Las diferencias absolutas frente a la ejecución original son inferiores a 0.00001 en las cuatro métricas expresadas como proporciones. Esto respalda la reproducibilidad de la inferencia y evaluación del checkpoint, no la del entrenamiento completo. No se determinó la causa exacta de las pequeñas diferencias numéricas.

El exportador procesó las 42 imágenes en 5.644 s (7.44 imágenes/s). El tiempo incluye lectura, procesamiento, escritura y cálculo del hash del checkpoint, pero excluye la carga inicial del modelo.

## 3. Análisis visual de errores

Se realizó una inspección exploratoria de tres imágenes del conjunto `vt`, seleccionadas por orden alfabético. No se afirma que pertenezcan a la partición de validación. Se generaron paneles con imagen original, referencia, predicción y superposición de coincidencias (verde), predicciones fuera de la referencia (rojo) y omisiones respecto de la referencia (azul).

| Imagen (prefijo del identificador) | Precisión | Sensibilidad | Dice | IoU |
|---|---:|---:|---:|---:|
| 002bbf6f | 0.0000 | No definida | 0.0000 | 0.0000 |
| 0062917b | 0.3737 | 0.6092 | 0.4633 | 0.3014 |
| 00538475 | 0.5455 | 0.9003 | 0.6794 | 0.5144 |

Se observaron predicciones sobre estructuras alargadas fuera de los contornos anotados, discontinuidades y omisiones parciales. Algunas referencias tienen geometría rectangular o cobertura aparentemente parcial. En el primer ejemplo, la referencia está vacía y el modelo predice 6,832 píxeles positivos; la sensibilidad no está definida porque no existen positivos anotados.

Estas observaciones sugieren posibles limitaciones de las anotaciones y de la segmentación. Sin revisión especializada no puede determinarse si las regiones fuera de la referencia son miotubos reales o errores del modelo.

## 4. Desacuerdo entre arquitecturas

Se obtuvieron las predicciones individuales de los tres integrantes del ensamble sobre las mismas 42 imágenes de validación, con el mismo preprocesamiento y umbral de 0.57. Se verificó que las máscaras del ensamble coincidieran exactamente con las obtenidas en la reproducción anterior (cero diferencias de píxeles).

| Arquitectura | Precisión | Sensibilidad | Dice | IoU |
|---|---:|---:|---:|---:|
| U-Net propia | 36.61 % | 77.79 % | 0.4978 | 0.3314 |
| U-Net ResNet-18 | 46.00 % | 72.22 % | 0.5621 | 0.3909 |
| Swin-T | 58.15 % | 62.10 % | 0.6006 | 0.4292 |
| E23 | 58.68 % | 64.18 % | 0.6130 | 0.4420 |

El ensamble presenta el mayor Dice y la mayor precisión de esta comparación controlada. La U-Net propia presenta la mayor sensibilidad. No se optimizaron umbrales individuales, por lo que la tabla no representa el máximo desempeño posible de cada arquitectura.

Se construyó un mapa de votos por píxel: negro (ninguna red), rojo (una), amarillo (dos) y verde (tres). Se registraron 3,233,296 píxeles con desacuerdo. Los votos binarios describen coincidencia entre redes, no incertidumbre probabilística calibrada.

De los 712,252 positivos anotados omitidos por E23, 423,965 (59.52 %) fueron detectados por al menos una red individual. Al mismo tiempo, el ensamble suprimió 2,280,563 píxeles positivos de la unión de las redes situados fuera de la referencia. Por tanto, recuperar indiscriminadamente las predicciones individuales podría aumentar considerablemente las detecciones fuera de la referencia.

Se generaron 42 paneles comparativos con la imagen original, referencia PNG, predicción E23 y mapa de votos superpuesto, acompañados de métricas por imagen.

## 5. Experimento de consenso espacial

### Hipótesis

Las regiones respaldadas por al menos dos arquitecturas y conectadas espacialmente a la predicción E23 podrían recuperar omisiones sin incorporar tantas regiones aisladas como una unión libre.

### Metodología

Sea B la máscara binaria original de E23 y C la máscara de píxeles con al menos dos votos positivos. Se compararon tres estrategias:

1. E23 original: B.
2. Consenso libre: unión de B y C.
3. Consenso conectado: propagación binaria desde B dentro de la unión de B y C, con conectividad de ocho vecinos.

La tercera estrategia conserva los componentes del consenso libre alcanzables desde la máscara original. Ambas estrategias son aditivas: no eliminan píxeles positivos de E23. Se verificó la inclusión de la máscara original en la conectada y de esta última en la libre. Se utilizaron las predicciones existentes, sin entrenamiento ni inferencia adicional.

### Resultados

| Estrategia | Precisión | Sensibilidad | Dice | IoU |
|---|---:|---:|---:|---:|
| E23 original | 58.68 % | 64.18 % | 0.613049 | 0.442012 |
| Consenso libre | 49.04 % | 73.63 % | 0.588688 | 0.417121 |
| Consenso conectado | 50.29 % | 72.94 % | 0.595369 | 0.423861 |

| Estrategia | Píxeles añadidos | Dentro de referencia | Fuera de referencia |
|---|---:|---:|---:|
| Consenso libre | 810,512 | 187,858 | 622,654 |
| Consenso conectado | 708,976 | 174,247 | 534,729 |

El consenso conectado aumenta la sensibilidad en 8.76 puntos porcentuales respecto de E23. Frente al consenso libre, evita incorporar 87,925 píxeles fuera de la referencia a costa de recuperar 13,611 positivos anotados menos. La conectividad mejora el balance respecto de la unión libre, pero no supera el Dice ni la precisión de E23.

**Decisión:** conservar E23 sin modificaciones como modelo provisional final. La conectividad constituye una estrategia exploratoria prometedora para estudiar omisiones, pero no demuestra una mejora global ni confirma continuidad biológica.

## 6. Inferencia sobre el conjunto extendido

Se aplicó el mismo checkpoint y configuración a las 3,113 imágenes PNG de `datasets/subset_10GB`. Se verificó la existencia de 3,113 máscaras y registros únicos en el manifiesto.

| Indicador | Resultado |
|---|---:|
| Imágenes procesadas | 3,113 |
| Tiempo total del exportador | 370.500 s |
| Rendimiento medio | 8.402 imágenes/s |
| Tiempo medio por imagen | 119.017 ms |
| Imágenes con detecciones | 807 (25.92 %) |
| Imágenes sin detecciones | 2,306 (74.08 %) |
| Píxeles procesados | 15,685,933,824 |
| Píxeles predichos positivos | 21,180,240 |
| Cobertura global predicha | 0.135027 % |

La prueba demuestra la capacidad operativa del exportador sobre este conjunto. El tiempo corresponde al flujo de exportación y no exclusivamente al cómputo de la red. No se dispone de referencias completas y confiables para calcular precisión, sensibilidad, Dice o IoU del conjunto extendido.

Como antecedente, la U-Net piloto procesó 3,113 imágenes en 117.8 s (26.4 imágenes/s), con 1,381 imágenes no vacías. E23 produce 574 imágenes no vacías menos. La comparación es descriptiva: las ejecuciones utilizaron hardware y procedimientos distintos y no se realizó una comparación pareada de las máscaras. Una menor cantidad de detecciones no implica necesariamente mayor precisión.

## 7. Distribución de cobertura predicha

La cobertura de cada imagen se calculó a partir del manifiesto de inferencia:

$$c_i=100\frac{n_{positivos,i}}{ancho_i\cdot alto_i}.$$

| Estadístico (%) | Todas las imágenes | Solo imágenes no vacías |
|---|---:|---:|
| Mínimo | 0 | 0.000318 |
| Primer cuartil | 0 | 0.053981 |
| Mediana | 0 | 0.221955 |
| Media | 0.135027 | 0.520866 |
| Tercer cuartil | 0.003175 | 0.708098 |
| Percentil 95 | 0.893728 | 2.087398 |
| Máximo | 4.374333 | 4.374333 |
| Desviación estándar poblacional | 0.428645 | 0.712595 |

La distribución presenta una concentración de valores nulos y una cola hacia coberturas mayores. El mínimo positivo observado es de 16 píxeles, consistente con la expansión de un píxel de la resolución reducida mediante vecino más cercano.

La imagen con mayor cobertura predicha fue `2024-08-16_00-44-12_A3_03_03_Best.png`, con 220,416 píxeles positivos (4.374333 %).

La cobertura predicha no equivale a la cobertura biológica real. Las máscaras vacías pueden corresponder a ausencia de miotubos, omisiones del modelo o imágenes de calidad insuficiente. Tampoco se infiere una evolución biológica temporal a partir de estos resultados.

## 8. Reproducibilidad y evidencias

El [README](../README.md#reproducir-el-análisis-completo) reúne la instalación y los comandos del ejecutor. Los pasos individuales se documentan aquí para inspeccionar o repetir cada etapa.

Para repetir la inferencia y el análisis, usa Python 3.12 en un entorno virtual. Consulta el [acceso institucional a los datos](../README.md#reproducir-el-análisis-completo). Coloca la carpeta que contiene directamente `images/` y `masks_png/` en `datasets/vt/`, y los PNG del conjunto extendido en `datasets/subset_10GB/`. Ejecuta desde la raíz del repositorio:

```bash
python -m pip install -r requirements-analisis.txt
python descargar_modelo.py
python preparar_validacion_e23.py
python predecir_checkpoint.py modelos/miotubos-e23-provisional.pt resultados/entrada_validacion resultados/e23_validacion
python evaluar_e23_validacion.py
python analizar_desacuerdo_e23.py
python experimento_consenso_e23.py
```

Para recrear los paneles visuales iniciales y los 42 paneles de desacuerdo:

```bash
python predecir_checkpoint.py modelos/miotubos-e23-provisional.pt datasets/vt/images resultados/primera_inferencia --limite 3
python analisis_visual_e23.py
python visualizar_desacuerdo_e23.py
```

Para la prueba de escala y el análisis de cobertura:

```bash
python predecir_checkpoint.py modelos/miotubos-e23-provisional.pt datasets/subset_10GB resultados/e23_subset_10GB
python analizar_subset_e23.py
```

Los resultados publicados se encuentran en [experimentos/analisis-final](../experimentos/analisis-final/). Los datasets, el checkpoint y las salidas generadas permanecen fuera de Git. Los paneles de desacuerdo quedan como salidas locales opcionales.

| Evidencia | Ruta relativa |
|---|---|
| Métricas de reproducción | `resultados/e23_validacion/metricas_validacion.json` |
| Paneles visuales iniciales | `resultados/analisis_visual_e23/` |
| Métricas de desacuerdo | `resultados/desacuerdo_e23/metricas_desacuerdo.json` |
| Paneles comparativos | `resultados/paneles_desacuerdo_e23/` |
| Métricas de consenso | `resultados/experimento_consenso_e23/metricas_consenso.json` |
| Manifiesto extendido | `resultados/e23_subset_10GB/predicciones.json` |
| Resumen estadístico | `resultados/analisis_subset_e23/resumen_subset.json` |
| Cobertura por imagen | `resultados/analisis_subset_e23/cobertura_por_imagen.csv` |
| Distribución de detecciones | `resultados/analisis_subset_e23/distribucion_detecciones.png` |
| Histograma de cobertura | `resultados/analisis_subset_e23/histograma_cobertura.png` |

## 9. Limitaciones y trabajo futuro

- Las métricas dependen de la calidad y exhaustividad de las máscaras de referencia. Las regiones no anotadas no pueden considerarse automáticamente errores biológicos del modelo.
- La validación reutilizada permite comparar estrategias, pero no estimar de forma independiente su generalización. Se requiere una evaluación final separada, con control de posibles dependencias entre campos y muestras.
- La reducción espacial de cuatro veces puede limitar la representación de estructuras delgadas y bordes finos; su impacto específico requiere evaluación controlada.
- Las nuevas anotaciones exploratorias asistidas por IA no se incorporaron como referencia cuantitativa final debido a la falta de revisión especializada. La propuesta de etiquetado adicional con LabelMe se deja como trabajo futuro.
- Se recomienda construir una muestra independiente del conjunto extendido con anotaciones completas revisadas por especialistas, incluyendo campos positivos, negativos y de calidad variable, y evaluar el modelo sin ajustar sus parámetros sobre esa muestra.

## 10. Conclusiones

La reproducción del checkpoint E23 confirmó la consistencia de sus métricas sobre las 42 imágenes de validación. El análisis de desacuerdo permitió identificar omisiones recuperables por integrantes individuales del ensamble, mientras que el experimento de consenso espacial mostró que recuperar dichas regiones implica un compromiso entre sensibilidad y precisión. E23 se conserva por presentar el mejor Dice entre las tres estrategias comparadas.

La inferencia de 3,113 imágenes demuestra viabilidad operativa sobre el conjunto extendido, con un rendimiento de 8.402 imágenes por segundo en el entorno utilizado. Sin embargo, la exactitud de estas predicciones fuera de la partición piloto permanece sin cuantificar. La prioridad siguiente es mejorar y validar las referencias de segmentación antes de formular conclusiones sobre generalización o utilidad biológica.
