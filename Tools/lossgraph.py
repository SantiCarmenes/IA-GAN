# Archivo: plot_losses.py

import matplotlib.pyplot as plt

def read_losses(file_path):
    """
    Lee las pérdidas (losses) de un archivo de texto y las organiza en listas.

    :param file_path: Ruta al archivo que contiene las pérdidas.
    :return: Listas de épocas, pérdidas del discriminador y pérdidas del generador.
    """
    epochs = []
    d_losses = []
    g_losses = []

    try:
        with open(file_path, 'r') as f:
            for line in f:
                # Extraer valores de cada línea usando índices conocidos
                parts = line.strip().split(' ')
                epoch = int(parts[0].split('/')[0])  # Epoch actual
                d_loss = float(parts[3].replace('[', '').replace(']', ''))
                g_loss = float(parts[6].replace('[', '').replace(']', ''))

                # Añadir a las listas
                epochs.append(epoch)
                d_losses.append(d_loss)
                g_losses.append(g_loss)
    except Exception as e:
        print(f"Error leyendo el archivo: {e}")
        return [], [], []

    return epochs, d_losses, g_losses

def plot_losses(epochs, d_losses, g_losses):
    """
    Genera una gráfica de las pérdidas (losses) a lo largo de las épocas.

    :param epochs: Lista de números de épocas.
    :param d_losses: Lista de pérdidas del discriminador.
    :param g_losses: Lista de pérdidas del generador.
    """
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, d_losses, label="Discriminator Loss (D loss)", color='red', alpha=0.7)
    plt.plot(epochs, g_losses, label="Generator Loss (G loss)", color='blue', alpha=0.7)

    plt.title("Pérdidas del Generador y Discriminador a lo largo de las épocas")
    plt.xlabel("Época")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    # Mostrar la gráfica
    plt.show()

# Flujo principal
if __name__ == "__main__":
    # Ruta al archivo de pérdidas
    file_path = "D:/Documentos/Facultad/Inteligencia Artificial/TP Final/Archivos/loss_v5.txt"  # Cambiar por la ruta a tu archivo

    # Leer las pérdidas
    epochs, d_losses, g_losses = read_losses(file_path)

    if epochs and d_losses and g_losses:
        # Graficar las pérdidas
        plot_losses(epochs, d_losses, g_losses)
    else:
        print("No se encontraron datos para graficar.")
