# Archivo: generate_images_interactive.py

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image
from sentence_transformers import SentenceTransformer
import matplotlib.pyplot as plt

# Configuraciones
LATENT_DIM = 128
TEXT_EMBEDDING_DIM = 768
TRANSFORMED_EMBEDDING_DIM = 128
DRIVE_MODEL_PATH = 'D:/Documentos/Facultad/Inteligencia Artificial/TP Final/Modelos/v5/generatorv5_epoch240.h5'
SAVE_IMAGES_PATH = 'D:/Documentos/Facultad/Inteligencia Artificial/TP Final/Imagenes/Generadas/v5/save'

# Crear carpeta para guardar las imágenes si no existe
os.makedirs(SAVE_IMAGES_PATH, exist_ok=True)

# Cargar modelo preentrenado del generador
def load_generator(model_path):
    print("Cargando el modelo del generador...")
    return load_model(model_path, compile=False)

# Generar embeddings de texto desde una descripción
def generate_text_embeddings(description, text_embedding_model_name='all-mpnet-base-v2'):
    print("Generando embeddings de texto...")
    model = SentenceTransformer(text_embedding_model_name)
    text_embeddings = model.encode([description])
    return text_embeddings

# Transformar embeddings (adaptador preentrenado)
def load_embedding_transformer():
    print("Cargando modelo transformador de embeddings...")
    model = tf.keras.Sequential([
        tf.keras.layers.Dense(256, activation="relu", input_dim=TEXT_EMBEDDING_DIM),
        tf.keras.layers.Dense(TRANSFORMED_EMBEDDING_DIM, activation="relu"),
    ])
    return model

# Generar imágenes con el generador
def generate_images(generator, transformed_embedding, num_images=1):
    print("Generando imágenes...")
    noise = np.random.normal(0, 1, (num_images, LATENT_DIM))
    
    # Asegurarse de que transformed_embedding tiene el tamaño correcto
    if transformed_embedding.shape[0] == 1:
        transformed_embedding = np.tile(transformed_embedding, (num_images, 1))
    
    combined_input = np.concatenate([noise, transformed_embedding], axis=1)
    generated_images = generator.predict(combined_input)
    # Normalizar imágenes
    generated_images = (generated_images + 1) / 2.0
    return generated_images

# Guardar y mostrar imágenes generadas
def save_and_display_images(images, description, save_path):
    for i, image in enumerate(images):
        img = Image.fromarray((image * 255).astype(np.uint8))
        file_name = f"generated_{description.replace(' ', '_')}_{i + 1}.png"
        image_path = os.path.join(save_path, file_name)
        img.save(image_path)
        print(f"Imagen guardada en: {image_path}")
        plt.imshow(image)
        plt.axis('off')
        plt.show()

# Flujo principal
if __name__ == "__main__":
    # Cargar generador y transformador de embeddings
    generator = load_generator(DRIVE_MODEL_PATH)
    embedding_transformer = load_embedding_transformer()

    while True:
        # Solicitar descripción al usuario
        description = input("Ingresa una descripción (o escribe 'salir' para terminar): ").strip()
        if description.lower() == 'salir':
            print("Programa terminado.")
            break

        # Generar embeddings de texto y transformarlos
        text_embeddings = generate_text_embeddings(description)
        transformed_embeddings = embedding_transformer.predict(text_embeddings)

        # Generar imágenes
        generated_images = generate_images(generator, transformed_embeddings, num_images=1)

        # Guardar y mostrar imágenes
        save_and_display_images(generated_images, description, SAVE_IMAGES_PATH)
