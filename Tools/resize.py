from PIL import Image
import os

def make_images_square_with_numbering(input_folder, output_folder, size=(64, 64), color=(255, 255, 255)):
    """
    Convierte imágenes en cuadrados rellenando con color blanco, y las numera dentro de cada subcarpeta.
    
    Parameters:
    - input_folder: Carpeta raíz de entrada con imágenes organizadas en subcarpetas.
    - output_folder: Carpeta raíz donde se guardarán las imágenes procesadas.
    - size: Tamaño de salida (ancho, alto) en píxeles.
    - color: Color de relleno, por defecto blanco (RGB: (255, 255, 255)).
    """
    for root, dirs, files in os.walk(input_folder):  # Recorrer carpetas y subcarpetas
        relative_path = os.path.relpath(root, input_folder)  # Ruta relativa desde la carpeta raíz
        output_dir = os.path.join(output_folder, relative_path)  # Carpeta de salida correspondiente
        os.makedirs(output_dir, exist_ok=True)

        # Enumerar imágenes en esta carpeta
        for index, file in enumerate(sorted(files)):  # Ordena los archivos y numera
            input_path = os.path.join(root, file)
            if os.path.isfile(input_path):  # Verificar que sea un archivo válido
                try:
                    # Procesar la imagen
                    img = Image.open(input_path)
                    img.thumbnail(size, Image.Resampling.LANCZOS)
                    square_img = Image.new("RGB", size, color)
                    left = (size[0] - img.width) // 2
                    top = (size[1] - img.height) // 2
                    square_img.paste(img, (left, top))
                    
                    # Guardar con el nombre numerado
                    output_path = os.path.join(output_dir, f"{index}.jpg")
                    square_img.save(output_path)
                    print(f"Procesada: {input_path} -> {output_path}")
                except Exception as e:
                    print(f"Error procesando {input_path}: {e}")

# Parámetros del programa
input_folder = "D:\Documentos\Facultad\Inteligencia Artificial\TP Final\Datasets\dataset_v3"  # Carpeta raíz de entrada
output_folder = "D:\Documentos\Facultad\Inteligencia Artificial\TP Final\Datasets\dataset_v3_resized_64x64"  # Carpeta raíz de salida
size = (64, 64)  # Tamaño deseado
color = (255, 255, 255)  # Relleno blanco

# Ejecutar el programa
make_images_square_with_numbering(input_folder, output_folder, size=size, color=color)
