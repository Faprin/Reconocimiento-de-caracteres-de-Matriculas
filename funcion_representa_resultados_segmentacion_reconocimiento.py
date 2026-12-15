import matplotlib.pyplot as plt


def representa_resultados_segmentacion_reconocimiento(Ic_placa, prediccion, centroides, contornos):
    plt.figure(figsize=(10, 3))
    plt.imshow(Ic_placa)

    for k in range(len(contornos)):
        f_min, f_max, c_min, c_max = contornos[k]
        x, y = centroides[k]

        # Bounding box y centroide
        caja = plt.Rectangle((c_min, f_min), c_max - c_min, f_max - f_min, fill=False, color='lime', linewidth=2)
        plt.gca().add_patch(caja)
        plt.plot(x, y, 'r+', markersize=12)

    plt.title(f'Matrícula reconocida: {prediccion}')
    plt.axis('off')
    plt.show()
