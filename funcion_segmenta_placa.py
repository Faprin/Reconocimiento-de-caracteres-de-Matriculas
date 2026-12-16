import cv2
import numpy as np
from scipy import ndimage
from scipy.signal import find_peaks

# El enunciado pide trabajar con una imagen reducida a 120 columnas
COLUMNAS = 120

PREWITT = np.array([[-1, 0, 1],
                    [-1, 0, 1],
                    [-1, 0, 1]]) / 6

# Vecindad de 3 filas y 24 columnas (20 % de las 120 columnas)
V_PLACA = np.ones((3, 24), np.uint8)
AREA_MINIMA = 300


def umbral_otsu(m):
    # Llevamos M al rango 0-255 para poder usar cv2.threshold y devolvemos
    # el umbral en la escala original de M
    minimo = m.min()
    maximo = m.max()
    M8 = np.round(255 * (m - minimo) / (maximo - minimo)).astype(np.uint8)
    umbral, _ = cv2.threshold(M8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return minimo + umbral * (maximo - minimo) / 255


COLUMNAS = 120

def funcion_segmenta_placa(Ic_orig):
    # Imagen de trabajo (Intensidad y resize)
    filas = round(Ic_orig.shape[0] * COLUMNAS / Ic_orig.shape[1])
    Ic_red = cv2.resize(Ic_orig, (COLUMNAS, filas), interpolation=cv2.INTER_AREA)

    I = cv2.cvtColor(Ic_red, cv2.COLOR_RGB2GRAY).astype(np.float64)
    Ilog = 100 + 20 * np.log(I + 1)

    # Contornos horizontales (PREWITT y el percentil 80)
    G = np.abs(cv2.filter2D(Ilog, -1, PREWITT))
    P80 = ndimage.percentile_filter(G, 80, size=(3, 24))
    Ib = (P80 > umbral_otsu(P80)).astype(np.uint8)
    Ib = cv2.erode(Ib, V_PLACA)
    n, etiquetas, stats, _ = cv2.connectedComponentsWithStats(Ib)

    # La placa es la región con menor cociente entre la desviación típica
    # después y antes del filtro de máximos
    IFM = cv2.dilate(I, np.ones((1, 9), np.uint8), borderType=cv2.BORDER_REFLECT)
    placa = 0
    menor_cociente = np.inf
    for e in range(1, n):
        if stats[e, cv2.CC_STAT_AREA] <= AREA_MINIMA:
            continue
        region = etiquetas == e
        cociente = IFM[region].std() / I[region].std()
        if cociente < menor_cociente:
            menor_cociente = cociente
            placa = e

    region = cv2.dilate((etiquetas == placa).astype(np.uint8), V_PLACA)
    filas_region = np.where(region.any(axis=1))[0]
    fila_min_placa = max(filas_region[0] - 3, 0)
    fila_max_placa = min(filas_region[-1] + 3, filas - 1)

    # Contornos verticales
    Ired = Ic_red[fila_min_placa:fila_max_placa + 1, :, 2].astype(np.float64)
    varilla = np.ones((Ired.shape[0], 1), np.uint8)
    I_max = cv2.dilate(Ired, varilla, borderType=cv2.BORDER_REFLECT)
    G_v = np.abs(cv2.filter2D(I_max, -1, PREWITT))
    I_min = cv2.erode(G_v, varilla, borderType=cv2.BORDER_REFLECT)

    proyecciones = I_min.mean(axis=0)
    ampliado = np.pad(proyecciones, 1, mode='reflect')
    suavizado = (ampliado[:-2] + ampliado[1:-1] + ampliado[2:]) / 3

    maximos, _ = find_peaks(np.pad(suavizado, 5, mode='symmetric'), distance=4)
    maximos = maximos - 5
    maximos = maximos[(maximos >= 0) & (maximos < COLUMNAS)]
    valores = suavizado[maximos]
    segundo = np.sort(valores)[-2]
    significativos = maximos[valores > 0.5 * segundo]
    columna_min_placa = significativos[0]
    columna_max_placa = significativos[-1]

    # Recorte en la resolución original
    escala = Ic_orig.shape[1] / COLUMNAS
    f_min = round(fila_min_placa * escala)
    f_max = round((fila_max_placa + 1) * escala) - 1
    c_min = round(columna_min_placa * escala)
    c_max = round((columna_max_placa + 1) * escala) - 1

    recorte = round(0.05 * (c_max - c_min + 1) / 2)
    c_min = c_min + recorte
    c_max = c_max - recorte

    return Ic_orig[f_min:f_max + 1, c_min:c_max + 1]
