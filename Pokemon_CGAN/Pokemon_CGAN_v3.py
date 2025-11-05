# 64x64
# Importaciones necesarias
import tensorflow as tf
from tensorflow.keras import layers
import numpy as np
import os
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import load_model
from PIL import Image
from sentence_transformers import SentenceTransformer
import matplotlib.pyplot as plt

# Configuraciones generales
IMG_SIZE = 64  # Resolución de las imágenes
LATENT_DIM = 75
TEXT_EMBEDDING_DIM = 768
EPOCHS = 300
BATCH_SIZE = 32
DATASET_FOLDER = "D:\Documentos\Facultad\Inteligencia Artificial\TP Final\Datasets\dataset_v3_augmented_64x64"
DESCRIPTION_FILE = "D:\Documentos\Facultad\Inteligencia Artificial\TP Final\descriptions.txt"

# Cargar descripciones desde un archivo
def load_descriptions(description_file):
    descriptions = {}
    with open(description_file, "r", encoding="utf-8") as file:
        for line in file:
            parts = line.strip().split(": ", 1)
            if len(parts) == 2:
                name, description = parts
                descriptions[name] = description
            else:
                print(f"Warning: Skipping line '{line.strip()}' due to incorrect format.")
    return descriptions

# Cargar imágenes y asociarlas con las descripciones
def load_images_with_descriptions(image_folder, description_file):
    descriptions = load_descriptions(description_file)
    images = []
    labels = []
    for class_name in os.listdir(image_folder):
        class_folder = os.path.join(image_folder, class_name)
        if class_name not in descriptions:
            continue
        for img_name in os.listdir(class_folder):
            img_path = os.path.join(class_folder, img_name)
            try:
                img = tf.keras.preprocessing.image.load_img(img_path)
                img_array = tf.keras.preprocessing.image.img_to_array(img)
                images.append(img_array)
                labels.append(descriptions[class_name])
            except Exception as e:
                print(f"Error al cargar imagen: {img_path}, {e}")
    return np.array(images), labels

images, labels = load_images_with_descriptions(DATASET_FOLDER, DESCRIPTION_FILE)

# Convertir descripciones a embeddings
model = SentenceTransformer('all-mpnet-base-v2')
text_embeddings = model.encode(labels)

# Crear el generador
def build_generator():
    model = tf.keras.Sequential()
    model.add(layers.Dense(128 * 8 * 8, activation="relu", input_dim=LATENT_DIM + TEXT_EMBEDDING_DIM))
    model.add(layers.Reshape((8, 8, 128)))
    model.add(layers.UpSampling2D())  # 8x8 -> 16x16
    model.add(layers.Conv2D(128, kernel_size=3, padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.UpSampling2D())  # 16x16 -> 32x32
    model.add(layers.Conv2D(64, kernel_size=3, padding="same"))
    model.add(layers.BatchNormalization())
    model.add(layers.Activation("relu"))
    model.add(layers.UpSampling2D())  # 32x32 -> 64x64
    model.add(layers.Conv2D(3, kernel_size=3, padding="same"))
    model.add(layers.Activation("tanh"))  # Salida final (64, 64, 3)
    return model

generator = build_generator()

# Crear el discriminador
def build_discriminator():
    model = tf.keras.Sequential()
    model.add(layers.Conv2D(64, kernel_size=3, strides=2, input_shape=(IMG_SIZE, IMG_SIZE, 3), padding="same"))
    model.add(layers.LeakyReLU(alpha=0.2))
    model.add(layers.Dropout(0.25))
    model.add(layers.Conv2D(128, kernel_size=3, strides=2, padding="same"))
    model.add(layers.LeakyReLU(alpha=0.2))
    model.add(layers.Dropout(0.25))
    model.add(layers.Flatten())
    model.add(layers.Dense(1, activation='sigmoid'))  # Más simple para enfocarse en generalidades
    return model

discriminator = build_discriminator()
discriminator.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])

# Construir la GAN
z = layers.Input(shape=(LATENT_DIM,))
text_input = layers.Input(shape=(TEXT_EMBEDDING_DIM,))
combined_input = layers.Concatenate()([z, text_input])
generated_image = generator(combined_input)

discriminator.trainable = False
validity = discriminator(generated_image)

gan = tf.keras.Model([z, text_input], validity)
gan.compile(loss="binary_crossentropy", optimizer="adam")

# Entrenar la GAN
def train_step(generator, discriminator, gan, images, text_embeddings, batch_size):
    idx = tf.random.uniform([batch_size], minval=0, maxval=tf.shape(images)[0], dtype=tf.int32)
    real_imgs = tf.gather(images, idx)
    real_texts = tf.gather(text_embeddings, idx)

    # Generar ruido para el generador
    fake_z = tf.random.normal((batch_size, LATENT_DIM))
    combined_input = tf.concat([fake_z, real_texts], axis=1)
    fake_imgs = generator(combined_input, training=True)

    # Etiquetas reales y falsas
    real_labels = tf.ones((batch_size, 1))
    fake_labels = tf.zeros((batch_size, 1))

    # Entrenar discriminador
    d_loss_real = discriminator.train_on_batch(real_imgs, real_labels)
    d_loss_fake = discriminator.train_on_batch(fake_imgs, fake_labels)
    d_loss = 0.5 * np.add(d_loss_real, d_loss_fake)

    # Entrenar generador
    valid_labels = tf.ones((batch_size, 1))
    g_loss = gan.train_on_batch([fake_z, real_texts], valid_labels)

    return d_loss, g_loss

def save_and_display_images(generator, text_embeddings, epoch, num_images=5):
    """
    Genera imágenes a partir del generador y las muestra/guarda.

    Args:
        generator: El modelo generador.
        text_embeddings: Los embeddings de texto asociados.
        epoch: El número de época actual.
        num_images: Número de imágenes a generar y visualizar.
    """
    noise = np.random.normal(0, 1, (num_images, LATENT_DIM))
    idx = np.random.randint(0, text_embeddings.shape[0], num_images)
    selected_text_embeddings = text_embeddings[idx]
    combined_input = np.concatenate([noise, selected_text_embeddings], axis=1)
    generated_images = generator.predict(combined_input)
    generated_images = (generated_images + 1) / 2.0  # Escalar a [0, 1]

    plt.figure(figsize=(15, 3))
    for i in range(num_images):
        plt.subplot(1, num_images, i + 1)
        plt.imshow(generated_images[i])
        plt.axis('off')
    plt.tight_layout()
    plt.savefig(f"generator2_{epoch}.png")
    plt.show()

# Entrenamiento de la GAN
def train_gan(generator, discriminator, gan, epochs, batch_size, images, text_embeddings):
    for epoch in range(epochs):
        d_loss, g_loss = train_step(generator, discriminator, gan, images, text_embeddings, batch_size)

        # Extraer pérdidas y calcular valores escalares
        d_loss_value = np.mean(d_loss) if isinstance(d_loss, (list, tuple, np.ndarray)) else d_loss
        g_loss_value = np.mean(g_loss) if isinstance(g_loss, (list, tuple, np.ndarray)) else g_loss

        # Imprimir pérdidas cada 10 épocas
        if epoch % 10 == 0:
            print(f"{epoch}/{epochs} [D loss: {d_loss_value:.4f}] [G loss: {g_loss_value:.4f}]")

        # Guardar y mostrar imágenes cada 5 épocas
        if epoch % 10 == 0:
            save_and_display_images(generator, text_embeddings, epoch, num_images=5)

train_gan(generator, discriminator, gan, EPOCHS, BATCH_SIZE, images, text_embeddings)

generator.save('generator_model2.h5')
