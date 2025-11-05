# mosaico.py
import os
from PIL import Image

def crear_mosaico(directorio_imagenes: str, filas: int, columnas: int, salida: str):
    """
    Crea un mosaico a partir de imágenes de 64x64.
    
    Args:
        directorio_imagenes (str): Ruta al directorio donde están las imágenes de 64x64.
        filas (int): Número de filas en el mosaico.
        columnas (int): Número de columnas en el mosaico.
        salida (str): Nombre del archivo de salida del mosaico.
    """
    # Dimensiones de cada imagen pequeña
    tam_imagen = 800
    
    # Crear un lienzo en blanco para el mosaico
    ancho_mosaico = columnas * tam_imagen
    alto_mosaico = filas * tam_imagen
    mosaico = Image.new('RGB', (ancho_mosaico, alto_mosaico))
    
    # Listar imágenes en el directorio
    imagenes = [os.path.join(directorio_imagenes, archivo) for archivo in os.listdir(directorio_imagenes) if archivo.endswith(('png', 'jpg', 'jpeg'))]
    
    if not imagenes:
        print("No se encontraron imágenes en el directorio especificado.")
        return
    
    # Limitar imágenes al número necesario para el mosaico
    total_imagenes = filas * columnas
    imagenes = imagenes[:total_imagenes]
    
    # Colocar imágenes en el mosaico
    for idx, ruta_imagen in enumerate(imagenes):
        try:
            # Abrir la imagen
            img = Image.open(ruta_imagen).resize((tam_imagen, tam_imagen))
            
            # Calcular posición en el mosaico
            x = (idx % columnas) * tam_imagen
            y = (idx // columnas) * tam_imagen
            
            # Pegar la imagen en el mosaico
            mosaico.paste(img, (x, y))
        except Exception as e:
            print(f"Error al procesar la imagen {ruta_imagen}: {e}")
    
    # Guardar el mosaico final
    mosaico.save(salida)
    print(f"Mosaico guardado en {salida}")

# Ejecución de ejemplo
if __name__ == "__main__":
    directorio = "D:/gloria/imagenes"  # Carpeta con imágenes 64x64
    filas = 6  # Número de filas en el mosaico
    columnas = 2  # Número de columnas en el mosaico
    salida = "D:/gloria/imagenes"
    
    crear_mosaico(directorio, filas, columnas, salida)
