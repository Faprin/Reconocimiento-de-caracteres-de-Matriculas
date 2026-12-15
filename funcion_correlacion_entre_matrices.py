import numpy as np


def funcion_correlacion_entre_matrices(Matriz1, Matriz2):
    # Las plantillas son matrices lógicas: las pasamos a float para poder restar la media
    A = Matriz1.astype(np.float64) - Matriz1.mean()
    B = Matriz2.astype(np.float64) - Matriz2.mean()

    return np.sum(A * B) / np.sqrt(np.sum(A**2) * np.sum(B**2))
