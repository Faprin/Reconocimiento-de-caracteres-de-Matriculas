import os
import cv2
import numpy as np

from funcion_correlacion_entre_matrices import funcion_correlacion_entre_matrices

CARACTERES = '0123456789ABCDFGHKLNRSTXYZ'
ANGULOS = [-9, -6, -3, 0, 3, 6, 9]

# Ruta relativa a este archivo, para que funcione se ejecute desde donde se ejecute
CARPETA = os.path.dirname(os.path.abspath(__file__))
RUTA_PLANTILLAS = os.path.join(CARPETA, 'datos', 'Material_Imagenes_Plantillas', '00_Plantillas', 'plantillas.npz')


def funcion_reconoce_caracteres_matricula(IsegEtiq, numObjetos, contornos):
    plantillas = np.load(RUTA_PLANTILLAS, allow_pickle=True)['plantillas']
    prediccion = ''
    angulos = []

    # devolvemos tantas dimensiones como objetos tenga la matricula, es decir, una matriz de corr por caracter detectasdo
    datos = np.zeros((numObjetos, len(CARACTERES), len(ANGULOS)))

    for k in range(numObjetos):

        # obtenemos el caracter
        f_min, f_max, c_min, c_max = contornos[k]
        caracter = (IsegEtiq[f_min:f_max + 1, c_min:c_max + 1] == k + 1).astype(np.uint8)

        for i in range(len(CARACTERES)):
            for j in range(len(ANGULOS)):
                plantilla = plantillas[i, j]
                height, width = plantilla.shape
                resize = cv2.resize(caracter, (width, height), interpolation=cv2.INTER_NEAREST)
                datos[k, i, j] = funcion_correlacion_entre_matrices(resize, plantilla)

        index = np.argmax(datos[k])
        i, j = np.unravel_index(index, datos[k].shape)
        prediccion += CARACTERES[i]
        angulos.append(ANGULOS[j])

    return prediccion, angulos, datos
