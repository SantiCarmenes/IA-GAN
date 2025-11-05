# Archivo: create_gif_from_folder.py

from PIL import Image
import os

def create_gif_from_folder(folder_path, output_path, duration=500, loop=0):
    """
    Crea un GIF animado a partir de todas las imágenes en una carpeta, ordenadas alfabéticamente.

    :param folder_path: Ruta de la carpeta que contiene las imágenes.
    :param output_path: Ruta donde se guardará el GIF generado.
    :param duration: Duración entre cuadros en milisegundos (por defecto: 500ms).
    :param loop: Número de veces que el GIF debe repetirse (0 para bucle infinito).
    """
    try:
        # Listar imágenes de la carpeta y ordenar alfabéticamente
        image_files = sorted(
            [f for f in os.listdir(folder_path) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif'))]
        )
        
        if not image_files:
            print("No se encontraron imágenes en la carpeta especificada.")
            return
        
        # Rutas completas de las imágenes
        image_paths = [os.path.join(folder_path, img) for img in image_files]
        
        # Cargar imágenes
        images = [Image.open(img_path) for img_path in image_paths]
        
        # Crear el GIF
        images[0].save(
            output_path,
            save_all=True,
            append_images=images[1:],
            duration=duration,
            loop=loop,
            format='GIF'
        )
        print(f"GIF creado exitosamente en: {output_path}")
    except Exception as e:
        print(f"Error al crear el GIF: {e}")

# Flujo principal
if __name__ == "__main__":
    # Ruta de la carpeta que contiene las imágenes
    folder_path = "D:/Documentos/Facultad/Inteligencia Artificial/TP Final/Imagenes/Generadas/v5"  # Cambia esto por la ruta a tu carpeta de imágenes
    
    # Ruta del GIF de salida
    output_gif_path = "D:/Documentos/Facultad/Inteligencia Artificial/TP Final/Imagenes/gifs/timelapse_v5.gif"

    # Configuración del GIF
    frame_duration = 500  # Duración entre cuadros en ms
    gif_loop = 0          # 0 para bucle infinito

    # Crear el GIF
    create_gif_from_folder(folder_path, output_gif_path, duration=frame_duration, loop=gif_loop)
