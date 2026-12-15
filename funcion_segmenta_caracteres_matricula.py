import cv2
import numpy as np
import matplotlib.pyplot as plt

# Imagen de referencia del enunciado: 175x1092. Los tamaños de los filtros se
# escalan con s = columnas / COLUMNAS_REFERENCIA
COLUMNAS_REFERENCIA = 1092
AREA_MINIMA = 1000
AREA_HUECO = 500


def tama_w(s, kernel=9):
    """
    El kernel debe de ser impar. Si tenemos una imágen más ancha, la ventana tambíen será más grande y abarcará la misma parte que para la imagen de referencia
    """
    tam = int(round(kernel * s))
    return tam if tam%2 != 0 else tam + 1


def gauss_y_dilatacion(Ic):
    s = Ic.shape[1] / COLUMNAS_REFERENCIA
    comp_roja = Ic[:, :, 0].astype(np.float64)

    # Gauss
    W_gauss = tama_w(s)
    sigma = W_gauss/5
    I_gauss = cv2.GaussianBlur(comp_roja, (W_gauss, W_gauss), sigmaX=sigma, sigmaY=sigma)

    # Filtro de máximos
    W_dil = tama_w(s, 5)
    v_dil = np.ones((W_dil, W_dil), np.uint8)
    I_pre = cv2.dilate(I_gauss, v_dil)

    return I_pre


def umbral_otsu(I):
    I = np.clip(np.round(I), 0, 255).astype(np.uint8)
    umbral, _ = cv2.threshold(I, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return umbral


def binarizar_correccion(I, W_fondo, modo='division'):
    V_fondo = np.ones((W_fondo, W_fondo), np.uint8)
    F = cv2.erode(cv2.dilate(I, V_fondo), V_fondo)
    if modo == 'division':
        I_corr = 255 * (1 - I / np.maximum(F, 1))
    else:
        I_corr = F - I
    return I_corr > umbral_otsu(I_corr)


def seleccionar_caracteres(Ib, s):
    filas = Ib.shape[0]

    # Sacamos los componentes y etiquetas con stats
    _, etiquetas, stats, _ = cv2.connectedComponentsWithStats(Ib.astype(np.uint8), connectivity=8)

    # Objetos que cortan la fila central
    fila_centro = filas // 2
    centrales = [e for e in np.unique(etiquetas[fila_centro]) if e > 0]

    # Nos quedamos con los que superan el área mínima (escalada a la imagen)
    indices = [e for e in centrales if stats[e, cv2.CC_STAT_AREA] > AREA_MINIMA * s**2]

    # ordenamos de izquierda a derecha
    orden = np.argsort(stats[indices, cv2.CC_STAT_LEFT])
    indices = np.array(indices)[orden]

    return etiquetas, indices[1:] # evitamos el logo de la union


def rellenar_huecos(caracter, area_max):
    filas, cols = caracter.shape

    # Etiquetamos el fondo con vecindad 4: con vecindad 8 el fondo se escaparía
    # por las diagonales entre los píxeles del trazo y un hueco no quedaría cerrado
    fondo = (~caracter).astype(np.uint8)
    n, etiquetas_fondo, stats, _ = cv2.connectedComponentsWithStats(fondo, connectivity=4)

    relleno = caracter.copy()
    for k in range(1, n):
        x = stats[k, cv2.CC_STAT_LEFT]
        y = stats[k, cv2.CC_STAT_TOP]
        ancho = stats[k, cv2.CC_STAT_WIDTH]
        alto = stats[k, cv2.CC_STAT_HEIGHT]
        area = stats[k, cv2.CC_STAT_AREA]

        # El fondo que toca el borde de la imagen es el exterior del carácter, no un hueco
        toca_borde = x == 0 or y == 0 or x + ancho == cols or y + alto == filas

        if not toca_borde and area < area_max:
            relleno[etiquetas_fondo == k] = True

    return relleno


def funcion_segmenta_caracteres_matricula(Ic_placa, flagFiguras=False):
    filas, cols = Ic_placa.shape[:2]
    s = cols / COLUMNAS_REFERENCIA

    # Procesamiento: componente roja, Gauss y filtro de máximos
    I_pre = gauss_y_dilatacion(Ic_placa)

    # Binarización: corrección de iluminación por división y Otsu
    Ib = binarizar_correccion(I_pre, tama_w(s, 51))

    # Segmentación: objetos grandes que cortan la fila central, sin el logo
    etiquetas, caracteres = seleccionar_caracteres(Ib, s)

    # Posprocesamiento: rellenar huecos pequeños y recuperar el grosor que quitó el filtro de máximos.
    # Imagen etiquetada de 1 a numObjetos, de izquierda a derecha
    W_dil = tama_w(s, 5)
    v_dil = np.ones((W_dil, W_dil), np.uint8)

    numObjetos = len(caracteres)
    IsegEtiq = np.zeros((filas, cols), np.int32)
    for k, e in enumerate(caracteres, start=1):
        caracter = rellenar_huecos(etiquetas == e, AREA_HUECO * s**2)
        caracter = cv2.dilate(caracter.astype(np.uint8), v_dil) > 0
        IsegEtiq[caracter & (IsegEtiq == 0)] = k   # si dos caracteres dilatados se tocan, no se pisan

    # Centroides y bounding box de cada carácter
    centroides = np.zeros((numObjetos, 2))
    contornos = np.zeros((numObjetos, 4), int)
    for k in range(1, numObjetos + 1):
        f, c = np.nonzero(IsegEtiq == k)
        centroides[k - 1] = [c.mean(), f.mean()]                  # columna, fila
        contornos[k - 1] = [f.min(), f.max(), c.min(), c.max()]   # fila_min, fila_max, col_min, col_max

    if flagFiguras:
        fig, ax = plt.subplots(4, 1, figsize=(10, 8))

        ax[0].imshow(Ic_placa[:, :, 0], cmap='gray')
        ax[0].set_title('Componente roja')

        ax[1].imshow(I_pre, cmap='gray')
        ax[1].set_title('Gauss y filtro de máximos')

        ax[2].imshow(Ib, cmap='gray')
        ax[2].set_title('Binarización (corrección por división y Otsu)')

        ax[3].imshow(IsegEtiq, cmap='nipy_spectral')
        ax[3].set_title(f'Caracteres segmentados: {numObjetos}')

        for a in ax:
            a.axis('off')
        plt.tight_layout()
        plt.show()

    return IsegEtiq, numObjetos, centroides, contornos