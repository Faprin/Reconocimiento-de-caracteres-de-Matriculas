# Segmentación y reconocimiento de caracteres de placas de matrícula

Trabajo final de **Visión por Computador** (Grado en Ingeniería Informática, Universidad de Huelva).

El objetivo es un algoritmo que reciba la ruta de una imagen de una placa de matrícula española,
segmente cada letra y número y los reconozca. El resultado se muestra en una ventana con la imagen
original, el centroide y el *bounding box* de cada carácter, y como título la matrícula reconocida
(por ejemplo, `H2462Y`).

## Entorno

- Python en cuadernos Jupyter (extensión Jupyter de VS Code).
- Librerías: `numpy`, `matplotlib` y `OpenCV`, además de las funciones facilitadas en las prácticas
  de la asignatura.

## Material

El material lo facilita el profesor y está copiado en `datos/Material_Imagenes_Plantillas/`. Las 20 fotos de la ampliación están en `datos/Imagenes_Ampliacion/`. Todas las rutas son relativas a esta carpeta, así que el proyecto funciona en cuanto se descomprime.

| Carpeta | Contenido |
|---|---|
| `00_Plantillas/plantillas.npz` | Array `object` de tamaño 26×7: 26 caracteres × 7 orientaciones (-9, -6, -3, 0, 3, 6 y 9°), cada una una matriz lógica de unos 71×42 píxeles |
| `01_Training/` | 5 imágenes de entrenamiento (`9014FCF`, `8585GBX`, `H0853Z`, `H2305AB` y `H2305AB` con un fuerte defecto de iluminación) |
| `02_Test/` | 20 imágenes de prueba |
| `matriculasTrabajo.txt` | Matrícula real de cada imagen (*ground truth*) |

Los caracteres que pueden aparecer son `0123456789ABCDFGHKLNRSTXYZ`. El índice de una plantilla es
`plantillas[i_caracter, i_angulo]`; por ejemplo, `plantillas[0, 0]` es el `0` a -9° y
`plantillas[25, 6]` la `Z` a 9°.

## Fase 1: segmentación de caracteres

El algoritmo se diseña y se ajusta **solo con las imágenes de entrenamiento**, y cada parámetro debe
justificarse. Esas imágenes cubren los casos que hay que resolver: iluminación distinta, un defecto
fuerte de iluminación, suciedad en pequeños grupos de píxeles, caracteres muy juntos o casi en el
borde y píxeles de carácter con valores anómalos.

1. **Preprocesamiento**
   - Trabajar con la **componente roja**: en ella el logo de la UE es tan oscuro como los caracteres.
   - Antes de binarizar, filtro de **Gauss 9×9** y **dilatación 5×5** (tamaños para una imagen de
     175×1092; se escalan con `s = columnas / 1092`). Así los píxeles oscuros de ruido no se
     cuentan como carácter.
2. **Binarización**: comparar, en las imágenes de entrenamiento, estas estrategias y elegir la que
   mejor funcione:
   - segmentación local, y segmentación local validada con un filtro de desviación típica local,
     sobre la imagen original;
   - corrección de la iluminación (fondo) y después segmentación global o local de la imagen corregida.
3. **Selección de los caracteres** en la imagen binaria:
   - los caracteres están centrados y siempre tienen píxeles en la fila central;
   - entre las agrupaciones centradas, los caracteres y el logo de la UE son las de más píxeles;
   - el logo de la UE siempre está a la izquierda de los caracteres, así que se descarta.
4. **Posprocesamiento**: que la segmentación final de cada carácter sea lo más fiel posible a la
   teórica. Cada carácter se guarda como una matriz binaria (0 y 1) con su *bounding box*.

## Fase 2: reconocimiento de caracteres

Se usa **ajuste de plantillas** (*template matching*) con correlación 2D normalizada:

```
            Σ Σ [M1(x,y) − mean(M1)] · [M2(x,y) − mean(M2)]
corr = ───────────────────────────────────────────────────────────────
        sqrt( Σ Σ [M1(x,y) − mean(M1)]² · Σ Σ [M2(x,y) − mean(M2)]² )
```

El *bounding box* de cada carácter se redimensiona al tamaño de cada plantilla antes de comparar, y
el carácter reconocido es el de la plantilla con la correlación más alta (sobre las 26×7).

### Análisis de resultados (entrenamiento y test)

- Tasa de acierto.
- Influencia de la rotación: tasa de acierto usando solo las plantillas a 0° y errores que aparecen.
- Robustez: media y desviación del número de plantillas válidas del carácter real, y media y
  desviación de la diferencia entre la correlación máxima del carácter real y la del siguiente carácter.
- Los 5 casos más conflictivos según el número de plantillas y los valores de correlación.
- Tiempo de cálculo.

## Ampliación: segmentación de la placa

La ampliación es opcional. Añade una etapa previa `funcion_segmenta_placa` que recorta la placa a
partir de la foto completa del coche (imágenes en `datos/Imagenes_Ampliacion`).
Se basa en proyecciones sobre la componente horizontal del gradiente:

1. **Imagen de trabajo**: reducir a 120 columnas, pasar a intensidad y aplicar `Ilog = 100 + 20·log(I+1)`.
2. **Bordes horizontales de la placa**: Prewitt horizontal (con 1/6), filtro de orden (percentil 80,
   vecindad 3×24), Otsu, filtro de mínimos 3×24, quitar regiones de 300 píxeles o menos, elegir la
   región con el menor cociente std(IFM)/std(I) (IFM = filtro de máximos 1×9), filtro de máximos
   3×24 y filas mínima y máxima con un margen de ±3.
3. **Bordes verticales de la placa**: sobre la componente azul de esas filas, filtro de máximos
   vertical, Prewitt, filtro de mínimos vertical, proyección por columnas, media móvil de 3, máximos
   locales (separación mínima 4, *padding* de 5) y máximos significativos (más del 50 % del segundo
   máximo). El primero y el último dan las columnas de la placa.
4. **Recorte**: pasar las coordenadas a la resolución original, quitar un 5 % de columnas (la mitad
   por cada lado) y recortar la imagen en color.

## Estructura del programa

El enunciado fija esta estructura de funciones:

```python
Ic_placa = funcion_segmenta_placa(Ic_orig)          # solo en la ampliación

IsegEtiq, numObjetos, centroides, contornos = \
    funcion_segmenta_caracteres_matricula(Ic_placa, flagFiguras)

prediccion, angulos, datos = \
    funcion_reconoce_caracteres_matricula(IsegEtiq, numObjetos, contornos)

representa_resultados_segmentacion_reconocimiento(Ic_placa, prediccion, centroides, contornos)
```

Con `flagFiguras=True`, la segmentación abre ventanas con todas las figuras intermedias.

El flujo completo está en `funcion_reconocer_caracteres_completo.py`, que importa las funciones anteriores:

```python
from funcion_reconocer_caracteres_completo import funcion_reconocer_caracteres_completo

# Foto del coche (ampliación): recorta la placa, segmenta, reconoce y representa
prediccion, angulos, datos = funcion_reconocer_caracteres_completo('datos/Imagenes_Ampliacion/09.JPG')

# Placa ya recortada (training y test de la parte obligatoria)
prediccion, angulos, datos = funcion_reconocer_caracteres_completo(
    'datos/Material_Imagenes_Plantillas/02_Test/Test_01.jpg', recortar_placa=False)
```

También se puede ejecutar desde la terminal: `python funcion_reconocer_caracteres_completo.py` procesa
las 20 fotos de la ampliación, o las fotos que se le pasen como argumentos.

## Evaluación y entrega

- **Defensa**: del 14 de diciembre de 2026 al 14 de enero de 2027. La fecha se pide en el foro de la
  asignatura.
- **Entrega**: un comprimido con la presentación y el código, subido a Moodle al menos 2 días antes
  de la defensa.
- **Duración**: unos 20 minutos (30 con la ampliación), más preguntas sobre el trabajo y el código.
- **Estructura de la presentación**: objetivo, segmentación de la placa (si se hace la ampliación),
  segmentación de caracteres, reconocimiento (con su análisis cuantitativo), conclusiones globales y
  valoración personal. En las diapositivas se muestran entradas y salidas, no código.

| Apartado | Puntos |
|---|---|
| Presentación | 2 |
| Segmentación de caracteres: preprocesamiento 0,5 · binarización 1,5 · selección de caracteres 1 · posprocesamiento 1 | 4 |
| Reconocimiento: metodología 1 · análisis de resultados 3 | 4 |
| Ampliación: presentación 0,5 · segmentación de la placa 1,5 | +2 |
