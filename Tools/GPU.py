import tensorflow as tf

print("GPUs detectadas:", tf.config.list_physical_devices('GPU'))
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)  # Evita usar toda la memoria de la GPU
        print("GPU configurada correctamente.")
    except RuntimeError as e:
        print("Error al configurar la GPU:", e)


if tf.config.list_physical_devices('GPU'):
    print("TensorFlow está usando la GPU")
else:
    print("TensorFlow no está usando la GPU")