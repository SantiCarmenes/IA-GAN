import os
import tensorflow as tf
from tensorflow.keras.preprocessing.image import load_img, img_to_array, save_img
from tqdm import tqdm  # Para mostrar progreso

# Directorios
INPUT_DIR = "D:\Documentos\Facultad\Inteligencia Artificial\TP Final\Datasets\dataset_v3_resized_64x64"  # Carpeta base del dataset original
OUTPUT_DIR = "D:\Documentos\Facultad\Inteligencia Artificial\TP Final\Datasets\dataset_v3_augmented_64x64"  # Carpeta base para guardar el dataset aumentado
TARGET_IMAGES = 15  # Número objetivo de imágenes por clase

# Crear la carpeta de salida
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Función para aplicar Data Augmentation
def augment_image(image, num_augmentations):
    augmented_images = []
    for _ in range(num_augmentations):
        augmented = tf.image.random_flip_left_right(image)  # Espejado horizontal
        augmented = tf.image.random_brightness(augmented, max_delta=0.1)  # Brillo
        augmented = tf.image.random_contrast(augmented, lower=0.8, upper=1.2)  # Contraste
        augmented = tf.image.random_saturation(augmented, lower=0.8, upper=1.2)  # Saturación
        augmented = tf.image.rot90(augmented, k=tf.random.uniform([], 0, 4, dtype=tf.int32))  # Rotación aleatoria
        augmented_images.append(augmented)
    return augmented_images

# Iterar sobre cada clase (carpeta de Pokémon)
for pokemon_name in tqdm(os.listdir(INPUT_DIR)):
    input_pokemon_dir = os.path.join(INPUT_DIR, pokemon_name)
    output_pokemon_dir = os.path.join(OUTPUT_DIR, pokemon_name)

    if not os.path.isdir(input_pokemon_dir):
        continue  # Saltar si no es un directorio

    # Crear carpeta de salida si no existe
    os.makedirs(output_pokemon_dir, exist_ok=True)

    # Leer las imágenes existentes
    images = [f for f in os.listdir(input_pokemon_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
    num_existing = len(images)

    # Copiar imágenes originales a la carpeta de salida
    for img_name in images:
        src_path = os.path.join(input_pokemon_dir, img_name)
        dst_path = os.path.join(output_pokemon_dir, img_name)
        if not os.path.exists(dst_path):  # Evitar duplicados
            tf.io.gfile.copy(src_path, dst_path)

    # Calcular cuántas imágenes faltan para llegar al objetivo
    num_to_generate = TARGET_IMAGES - num_existing
    if num_to_generate <= 0:
        continue  # Ya tiene suficientes imágenes, pasar a la siguiente carpeta

    print(f"Generando {num_to_generate} imágenes adicionales para {pokemon_name}")

    # Cargar las imágenes originales como base
    original_images = []
    for img_name in images:
        img_path = os.path.join(input_pokemon_dir, img_name)
        img = load_img(img_path, target_size=(64, 64))  # Redimensionar a 64x64
        img_array = img_to_array(img) / 255.0  # Normalizar entre 0 y 1
        original_images.append(tf.convert_to_tensor(img_array, dtype=tf.float32))

    # Generar nuevas imágenes
    augmented_images = []
    while len(augmented_images) < num_to_generate:
        for image in original_images:
            if len(augmented_images) >= num_to_generate:
                break
            augmented_images += augment_image(image, 1)  # Generar 1 por iteración

    # Guardar las imágenes generadas en la carpeta de salida
    for i, augmented_img in enumerate(augmented_images):
        save_path = os.path.join(output_pokemon_dir, f"{num_existing + i}.png")
        augmented_img = tf.image.convert_image_dtype(augmented_img, dtype=tf.uint8)  # Convertir a uint8
        save_img(save_path, augmented_img.numpy())
