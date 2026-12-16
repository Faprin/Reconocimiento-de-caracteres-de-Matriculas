import os
import sys
import glob
import cv2

from funcion_segmenta_placa import funcion_segmenta_placa
from funcion_segmenta_caracteres_matricula import funcion_segmenta_caracteres_matricula
from funcion_reconoce_caracteres_matricula import funcion_reconoce_caracteres_matricula
from funcion_representa_resultados_segmentacion_reconocimiento import representa_resultados_segmentacion_reconocimiento

CARPETA = os.path.dirname(os.path.abspath(__file__))


def funcion_reconocer_caracteres_completo(ruta, recortar_placa=True, flagFiguras=False):
    # recortar_placa=True: la imagen es la foto del coche (ampliación)
    # recortar_placa=False: la imagen ya es la placa recortada (training y test de la parte obligatoria)

    # 1. Lectura de la imagen de entrada
    Ic_orig = cv2.cvtColor(cv2.imread(ruta), cv2.COLOR_BGR2RGB)

    # 2. Imagen en color con la placa recortada
    if recortar_placa:
        Ic_placa = funcion_segmenta_placa(Ic_orig)
    else:
        Ic_placa = Ic_orig

    # 3. Segmentación de caracteres
    IsegEtiq, numObjetos, centroides, contornos = funcion_segmenta_caracteres_matricula(Ic_placa, flagFiguras)

    # 4. Reconocimiento de caracteres
    prediccion, angulos, datos = funcion_reconoce_caracteres_matricula(IsegEtiq, numObjetos, contornos)

    # 5. Representación de la información
    representa_resultados_segmentacion_reconocimiento(Ic_placa, prediccion, centroides, contornos)

    return prediccion, angulos, datos


if __name__ == '__main__':
    # Uso: python funcion_reconocer_caracteres_completo.py [foto1.JPG foto2.JPG ...]
    # Sin argumentos procesa las 20 fotos de la ampliación
    rutas = sys.argv[1:]
    if len(rutas) == 0:
        rutas = sorted(glob.glob(os.path.join(CARPETA, 'datos', 'Imagenes_Ampliacion', '*.JPG')))

    for ruta in rutas:
        prediccion, angulos, datos = funcion_reconocer_caracteres_completo(ruta)
        print(os.path.basename(ruta), prediccion)
