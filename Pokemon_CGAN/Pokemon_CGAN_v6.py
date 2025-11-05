#v5.2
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

# Limitar hilos para reducir carga en la CPU
os.environ["OMP_NUM_THREADS"] = "6"  # Usar 4 hilos en lugar de 12
os.environ["TF_NUM_INTRAOP_THREADS"] = "6"
os.environ["TF_NUM_INTEROP_THREADS"] = "6"

# Configuraciones generales
IMG_SIZE = 64
LATENT_DIM = 128
TEXT_EMBEDDING_DIM = 768
TRANSFORMED_EMBEDDING_DIM = 128
EPOCHS = 1000
BATCH_SIZE = 64
DATASET_FOLDER = 'D:/Documentos/Facultad/Inteligencia Artificial/TP Final/Datasets/dataset_v3_augmented_64x64'
DESCRIPTION_FILE = 'D:/Documentos/Facultad/Inteligencia Artificial/TP Final/Archivos/descriptions.txt'
EMBEDDINGS_FILE = 'D:/Documentos/Facultad/Inteligencia Artificial/TP Final/Archivos/text_embeddings.npy'
DRIVE_MODELS_SAVE_PATH = 'D:/Documentos/Facultad/Inteligencia Artificial/TP Final\Modelos/v6'
DRIVE_IMAGES_SAVE_PATH = 'D:/Documentos/Facultad/Inteligencia Artificial/TP Final/Imagenes/Generadas/v6'
PROGRESS_FILE = os.path.join(DRIVE_MODELS_SAVE_PATH, "training_progress.txt")
GRADIENT_PENALTY_WEIGHT = 10.0  # Peso de la penalización del gradiente

# Normalizar imágenes
def normalize_images(images):
    return (images / 127.5) - 1.0

# Cargar descripciones desde archivo
def load_descriptions(description_file):
    descriptions = {}
    with open(description_file, "r", encoding='utf-8') as file:
        for line in file:
            parts = line.strip().split(": ", 1)
            if len(parts) == 2:
                name, description = parts
                descriptions[name] = description
            else:
                print(f"Warning: Skipping line '{line.strip()}' due to incorrect format.")
    return descriptions

# Cargar imágenes y descripciones
def load_images_with_descriptions(image_folder, description_file):
    descriptions = load_descriptions(description_file)
    images, labels = [], []
    for class_name in os.listdir(image_folder):
        class_folder = os.path.join(image_folder, class_name)
        if class_name not in descriptions:
            continue
        for img_name in os.listdir(class_folder):
            img_path = os.path.join(class_folder, img_name)
            try:
                img = tf.keras.preprocessing.image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
                img_array = tf.keras.preprocessing.image.img_to_array(img)
                images.append(img_array)
                labels.append(descriptions[class_name])
            except Exception as e:
                print(f"Error al cargar imagen: {img_path}, {e}")
    return normalize_images(np.array(images)), labels

# Obtener embeddings de texto
def get_text_embeddings(labels):
    if os.path.exists(EMBEDDINGS_FILE):
        print("Cargando embeddings desde archivo...")
        return np.load(EMBEDDINGS_FILE)
    print("Generando embeddings desde cero...")
    model = SentenceTransformer('all-mpnet-base-v2')
    text_embeddings = model.encode(labels)
    np.save(EMBEDDINGS_FILE, text_embeddings)
    return text_embeddings

# Transformar embeddings
def embedding_transformer():
    model = tf.keras.Sequential([
        layers.Dense(256, activation="relu", input_dim=TEXT_EMBEDDING_DIM),
        layers.Dense(TRANSFORMED_EMBEDDING_DIM, activation="relu"),
    ])
    return model

# Generador con mejoras
def build_generator():
    model = tf.keras.Sequential()

    # Capa inicial: expansión del vector latente combinado
    model.add(layers.Dense(256 * 8 * 8, activation="relu", input_dim=LATENT_DIM + TRANSFORMED_EMBEDDING_DIM))
    model.add(layers.Reshape((8, 8, 256)))

    # Bloques de convoluciones traspuestas para aumentar la resolución
    filters = 256
    for _ in range(3):  # Tres etapas para llegar a 64x64
        model.add(layers.Conv2DTranspose(filters, kernel_size=4, strides=2, padding="same"))
        model.add(layers.BatchNormalization())
        model.add(layers.LeakyReLU(alpha=0.2))
        filters //= 2  # Reducir la cantidad de filtros en cada etapa

    # Última capa: generar una imagen de 64x64x3
    model.add(layers.Conv2D(3, kernel_size=3, padding="same"))
    model.add(layers.Activation("tanh"))

    return model
# Discriminador mejorado con penalización del gradiente
def build_discriminator():
    model = tf.keras.Sequential()
    model.add(layers.Conv2D(64, kernel_size=4, strides=2, padding="same", input_shape=(IMG_SIZE, IMG_SIZE, 3)))
    model.add(layers.LeakyReLU(alpha=0.2))
    for filters in [128, 256, 512]:
        model.add(layers.Conv2D(filters, kernel_size=4, strides=2, padding="same"))
        model.add(layers.Dropout(0.3))  # Después de las capas Conv2D
        model.add(layers.BatchNormalization())
        model.add(layers.LeakyReLU(alpha=0.2))
    model.add(layers.Flatten())
    model.add(layers.Dense(1))
    return model

# Guardar la última época entrenada
def save_training_progress(epoch):
    with open(PROGRESS_FILE, "w") as f:
        f.write(str(epoch))

# Cargar la última época entrenada
def load_training_progress():
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, "r") as f:
            return int(f.read().strip())
    return 0  # Si no existe, empieza desde la época 0

# Cargar modelos entrenados o inicializar nuevos
def load_or_initialize_models():
    start_epoch = load_training_progress()
    generator_path = os.path.join(DRIVE_MODELS_SAVE_PATH, f'generatorv6_epoch{start_epoch}.h5')
    discriminator_path = os.path.join(DRIVE_MODELS_SAVE_PATH, f'discriminatorv6_epoch{start_epoch}.h5')

    if os.path.exists(generator_path) and os.path.exists(discriminator_path):
        print(f"Cargando modelos desde la época {start_epoch}...")
        generator = load_model(generator_path, compile=False)
        discriminator = load_model(discriminator_path, compile=False)
    else:
        print("No se encontraron modelos guardados. Iniciando entrenamiento desde cero...")
        generator = build_generator()
        discriminator = build_discriminator()
        start_epoch = 0
    return generator, discriminator, start_epoch


# Función de pérdida de Wasserstein con penalización del gradiente
def wasserstein_loss(y_true, y_pred):
    return tf.reduce_mean(y_true * y_pred)

def gradient_penalty(discriminator, real_images, fake_images):
    batch_size = tf.shape(real_images)[0]
    epsilon = tf.random.uniform([batch_size, 1, 1, 1], 0.0, 1.0)
    interpolated_images = epsilon * real_images + (1 - epsilon) * fake_images
    with tf.GradientTape() as tape:
        tape.watch(interpolated_images)
        predictions = discriminator(interpolated_images)
    gradients = tape.gradient(predictions, [interpolated_images])[0]
    gradients_sqr = tf.square(gradients)
    gradients_sqr_sum = tf.reduce_sum(gradients_sqr, axis=[1, 2, 3])
    gradient_l2_norm = tf.sqrt(gradients_sqr_sum)
    gradient_penalty = tf.reduce_mean((gradient_l2_norm - 1.0) ** 2)
    return gradient_penalty

# Entrenar paso a paso
@tf.function
def train_step(generator, discriminator, images, transformed_embeddings, batch_size):
    real_labels = -tf.ones((batch_size, 1)) * 0.9
    fake_labels = tf.ones((batch_size, 1))

    dataset_size = tf.shape(images)[0]
    effective_batch_size = tf.minimum(batch_size, dataset_size)

    idx = tf.random.uniform([effective_batch_size], minval=0, maxval=dataset_size, dtype=tf.int32)
    real_imgs = tf.gather(images, idx)
    real_texts = tf.gather(transformed_embeddings, idx)

    fake_z = tf.random.normal((effective_batch_size, LATENT_DIM))
    fake_inputs = tf.concat([fake_z, real_texts], axis=1)

    with tf.GradientTape() as tape:
        fake_imgs = generator(fake_inputs, training=True)
        d_loss_real = wasserstein_loss(real_labels[:effective_batch_size], discriminator(real_imgs, training=True))
        d_loss_fake = wasserstein_loss(fake_labels[:effective_batch_size], discriminator(fake_imgs, training=True))
        gp = gradient_penalty(discriminator, real_imgs, fake_imgs)
        d_loss = d_loss_real + d_loss_fake + GRADIENT_PENALTY_WEIGHT * gp

    grads = tape.gradient(d_loss, discriminator.trainable_weights)
    discriminator_optimizer.apply_gradients(zip(grads, discriminator.trainable_weights))

    with tf.GradientTape() as tape:
        fake_imgs = generator(fake_inputs, training=True)
        g_loss = -tf.reduce_mean(discriminator(fake_imgs, training=True))

    grads = tape.gradient(g_loss, generator.trainable_weights)
    generator_optimizer.apply_gradients(zip(grads, generator.trainable_weights))

    return d_loss, g_loss

def save_and_display_images(generator, transformed_embeddings, epoch, num_images=5):
    noise = np.random.normal(0, 1, (num_images, LATENT_DIM))
    idx = np.random.randint(0, transformed_embeddings.shape[0], num_images)
    selected_transformed_embeddings = transformed_embeddings[idx]
    combined_input = np.concatenate([noise, selected_transformed_embeddings], axis=1)
    generated_images = generator.predict(combined_input)
    generated_images = (generated_images + 1) / 2.0

    plt.figure(figsize=(15, 3))
    for i in range(num_images):
        plt.subplot(1, num_images, i + 1)
        plt.imshow(generated_images[i])
        plt.axis('off')
    plt.tight_layout()
    file_path = os.path.join(DRIVE_IMAGES_SAVE_PATH, f"generatorv6_{epoch}.png")
    plt.savefig(file_path)
    print(f"Imagen guardada en: {file_path}")
    #plt.show()

def train_gan(generator, discriminator, images, transformed_embeddings, epochs, batch_size, start_epoch, critic_iterations=10):
    for epoch in range(start_epoch, epochs):
        for _ in range(critic_iterations):
            d_loss, g_loss = train_step(generator, discriminator, images, transformed_embeddings, batch_size)
        print(f"{epoch}/{epochs} [D loss: {d_loss:.4f}] [G loss: {g_loss:.4f}]")

        # Guardar imágenes generadas cada 10 épocas
        if (epoch + 1) % 20 == 0:
            save_and_display_images(generator, transformed_embeddings, epoch + 1)

        # Guardar modelo cada 50 épocas
        if (epoch + 1) % 50 == 0:
            generator_save_path = os.path.join(DRIVE_MODELS_SAVE_PATH, f'generatorv6_epoch{epoch + 1}.h5')
            discriminator_save_path = os.path.join(DRIVE_MODELS_SAVE_PATH, f'discriminatorv6_epoch{epoch + 1}.h5')
    
            # Guardar los modelos
            generator.save(generator_save_path)
            discriminator.save(discriminator_save_path)
            
            # Crear el archivo de progreso si no existe y guardar la época actual
            os.makedirs(DRIVE_MODELS_SAVE_PATH, exist_ok=True)  # Crear la carpeta si no existe
            with open(PROGRESS_FILE, "w") as f:
                f.write(str(epoch + 1))
        
            print(f"Modelos y progreso guardados en {DRIVE_MODELS_SAVE_PATH}: Epoch {epoch + 1}")


#---------------------------------------------------------------------------------------------------------------------------------------------
images, labels = load_images_with_descriptions(DATASET_FOLDER, DESCRIPTION_FILE)
text_embeddings = get_text_embeddings(labels)
embedding_transformer_model = embedding_transformer()
transformed_embeddings = embedding_transformer_model.predict(text_embeddings)

print(f"Número de imágenes: {len(images)}")
print(f"Número de descripciones: {len(labels)}")
print(f"Tamaño de los embeddings: {text_embeddings.shape}")
print(f"Tamaño de los embeddings transformados: {transformed_embeddings.shape}")

# Cargar o inicializar los modelos
generator, discriminator, start_epoch = load_or_initialize_models()

# Compilación de los modelos con RMSprop
generator_optimizer = tf.keras.optimizers.RMSprop(learning_rate=6e-5)
discriminator_optimizer = tf.keras.optimizers.RMSprop(learning_rate=5e-6)

train_gan(generator, discriminator, images, transformed_embeddings, EPOCHS, BATCH_SIZE, start_epoch)

generator.save(os.path.join(DRIVE_MODELS_SAVE_PATH, 'final_generatorv6_model.h5'))
discriminator.save(os.path.join(DRIVE_MODELS_SAVE_PATH, 'final_discriminatorv6_model.h5'))
print("Modelos finales guardados.")