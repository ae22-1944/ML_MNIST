"""
Asignación: MNIST - INF-383-01
Red neuronal densa con Keras (TensorFlow) para clasificar dígitos escritos a mano.

El script hace, en orden:
  1. Carga el conjunto MNIST (60 000 entrenamiento, 10 000 prueba).
  2. Muestra 10 imágenes de entrenamiento con su etiqueta.
  3. Preprocesa: normaliza píxeles a [0, 1] y convierte etiquetas a one-hot.
  4. Construye la red: entrada + 2 capas ocultas + salida softmax (10 clases).
  5. Entrena y guarda la curva de pérdida y precisión.
  6. Evalúa en el conjunto de prueba (precisión y pérdida).
  7. Muestra 20 imágenes de prueba aleatorias con valor real y predicho.
  8. Calcula y guarda la matriz de confusión.

Salidas (en la misma carpeta del script):
  - muestras_entrenamiento.png
  - curvas_entrenamiento.png
  - predicciones_prueba.png
  - matriz_confusion.png
  - resultados.txt

Ejecución:  python3 mnist_red_neuronal.py
"""

import os
import random

import numpy as np
import matplotlib
matplotlib.use("Agg")  # Guarda figuras en archivo; no abre ventanas.
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Semillas fijas para que los resultados sean reproducibles.
SEMILLA = 42
random.seed(SEMILLA)
np.random.seed(SEMILLA)
tf.random.set_seed(SEMILLA)

# Carpeta donde se guardan las capturas y el archivo de resultados.
CARPETA = os.path.dirname(os.path.abspath(__file__))

EPOCAS = 10
TAMANO_LOTE = 128
NUM_CLASES = 10


def ruta(nombre):
    """Devuelve la ruta completa de un archivo de salida dentro de la carpeta."""
    return os.path.join(CARPETA, nombre)


def mostrar_muestras_entrenamiento(x, y, cantidad=10):
    """Muestra las primeras 'cantidad' imágenes de entrenamiento con su etiqueta."""
    fig, ejes = plt.subplots(2, 5, figsize=(10, 4.5))
    for i, eje in enumerate(ejes.flat):
        eje.imshow(x[i], cmap="gray")
        eje.set_title(f"Etiqueta: {y[i]}")
        eje.axis("off")
    fig.suptitle("Muestras del conjunto de entrenamiento")
    fig.tight_layout()
    fig.savefig(ruta("muestras_entrenamiento.png"), dpi=120)
    plt.close(fig)


def construir_modelo():
    """
    Red densa con la API secuencial de Keras:
      - Entrada: imagen 28x28 aplanada a 784 valores.
      - Oculta 1: 128 neuronas, activación ReLU.
      - Oculta 2: 64 neuronas, activación ReLU.
      - Salida: 10 neuronas con softmax (probabilidad por cada dígito).
    """
    modelo = keras.Sequential(
        [
            layers.Input(shape=(28, 28)),       # capa de entrada
            layers.Flatten(),                    # 28x28 -> 784
            layers.Dense(128, activation="relu"),  # capa oculta 1
            layers.Dense(64, activation="relu"),   # capa oculta 2
            layers.Dense(NUM_CLASES, activation="softmax"),  # capa de salida
        ],
        name="mnist_mlp",
    )
    modelo.compile(
        optimizer="adam",
        loss="categorical_crossentropy",  # pérdida para clasificación multiclase con one-hot
        metrics=["accuracy"],
    )
    return modelo


def graficar_entrenamiento(historial):
    """Guarda las curvas de pérdida y precisión durante el entrenamiento."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    ax1.plot(historial.history["loss"], label="entrenamiento")
    ax1.set_title("Pérdida por época")
    ax1.set_xlabel("Época")
    ax1.set_ylabel("Pérdida")
    ax1.legend()

    ax2.plot(historial.history["accuracy"], label="entrenamiento")
    ax2.set_title("Precisión por época")
    ax2.set_xlabel("Época")
    ax2.set_ylabel("Precisión")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(ruta("curvas_entrenamiento.png"), dpi=120)
    plt.close(fig)


def mostrar_predicciones(x_test, y_real, y_pred, cantidad=20):
    """Elige 'cantidad' imágenes aleatorias del test y muestra real vs predicho."""
    indices = random.sample(range(len(x_test)), cantidad)
    fig, ejes = plt.subplots(4, 5, figsize=(11, 10))
    for eje, idx in zip(ejes.flat, indices):
        color = "green" if y_real[idx] == y_pred[idx] else "red"
        eje.imshow(x_test[idx], cmap="gray")
        eje.set_title(f"Real: {y_real[idx]}  Pred: {y_pred[idx]}", color=color)
        eje.axis("off")
    fig.suptitle("20 predicciones aleatorias del conjunto de prueba (verde = acierto)")
    fig.tight_layout()
    fig.savefig(ruta("predicciones_prueba.png"), dpi=120)
    plt.close(fig)
    return indices


def matriz_confusion_manual(y_real, y_pred, num_clases=NUM_CLASES):
    """
    Construye la matriz de confusión con numpy.
    Filas = valor real, columnas = valor predicho.
    matriz[i, j] = cuántas veces el real era i y el modelo dijo j.
    """
    matriz = np.zeros((num_clases, num_clases), dtype=int)
    for real, pred in zip(y_real, y_pred):
        matriz[real, pred] += 1
    return matriz


def graficar_matriz_confusion(matriz):
    """Dibuja la matriz de confusión con los valores numéricos en cada celda."""
    fig, eje = plt.subplots(figsize=(8, 7))
    imagen = eje.imshow(matriz, cmap="Blues")
    fig.colorbar(imagen, ax=eje)
    eje.set_xticks(range(NUM_CLASES))
    eje.set_yticks(range(NUM_CLASES))
    eje.set_xlabel("Valor predicho")
    eje.set_ylabel("Valor real")
    eje.set_title("Matriz de confusión (conjunto de prueba)")
    umbral = matriz.max() / 2
    for i in range(NUM_CLASES):
        for j in range(NUM_CLASES):
            eje.text(
                j, i, matriz[i, j],
                ha="center", va="center",
                color="white" if matriz[i, j] > umbral else "black",
                fontsize=8,
            )
    fig.tight_layout()
    fig.savefig(ruta("matriz_confusion.png"), dpi=120)
    plt.close(fig)


def main():
    # 1. Carga de datos
    print("Cargando MNIST...")
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    print(f"Entrenamiento: {x_train.shape}, Prueba: {x_test.shape}")

    # 2. Muestras de entrenamiento con etiqueta
    mostrar_muestras_entrenamiento(x_train, y_train, cantidad=10)

    # 3. Preprocesamiento
    # Normalizar: píxeles de 0..255 a 0..1 (en float32).
    x_train_n = x_train.astype("float32") / 255.0
    x_test_n = x_test.astype("float32") / 255.0
    # Etiquetas a one-hot: el 3 pasa a [0,0,0,1,0,0,0,0,0,0].
    y_train_oh = keras.utils.to_categorical(y_train, NUM_CLASES)
    y_test_oh = keras.utils.to_categorical(y_test, NUM_CLASES)

    # 4. Modelo
    modelo = construir_modelo()
    modelo.summary()

    # 5. Entrenamiento con todo el conjunto de entrenamiento
    historial = modelo.fit(
        x_train_n, y_train_oh,
        epochs=EPOCAS,
        batch_size=TAMANO_LOTE,
        verbose=2,
    )
    graficar_entrenamiento(historial)

    # 6. Evaluación en el conjunto de prueba
    perdida, precision = modelo.evaluate(x_test_n, y_test_oh, verbose=0)
    resumen = (
        f"Precisión en prueba: {precision:.4f} ({precision * 100:.2f}%)\n"
        f"Pérdida en prueba:   {perdida:.4f}\n"
    )
    print(resumen)

    # 7. Predicciones: probabilidades -> clase con mayor probabilidad (argmax)
    probabilidades = modelo.predict(x_test_n, verbose=0)
    y_pred = np.argmax(probabilidades, axis=1)

    indices = mostrar_predicciones(x_test, y_test, y_pred, cantidad=20)
    lineas_muestras = ["\nMuestras aleatorias del test (índice, real, predicho):"]
    for idx in indices:
        lineas_muestras.append(f"  idx={idx:5d}  real={y_test[idx]}  predicho={y_pred[idx]}")
    print("\n".join(lineas_muestras))

    # 8. Matriz de confusión
    matriz = matriz_confusion_manual(y_test, y_pred)
    graficar_matriz_confusion(matriz)
    texto_matriz = "\nMatriz de confusión (filas = real, columnas = predicho):\n"
    texto_matriz += np.array2string(matriz, max_line_width=120)
    print(texto_matriz)

    # Guardar todos los resultados en un archivo de texto
    with open(ruta("resultados.txt"), "w", encoding="utf-8") as archivo:
        archivo.write(resumen)
        archivo.write("\n".join(lineas_muestras) + "\n")
        archivo.write(texto_matriz + "\n")

    print("Listo. Archivos guardados en:", CARPETA)


if __name__ == "__main__":
    main()
