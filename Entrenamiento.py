import sqlite3
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import SGD
import pickle
from pathlib import Path
import random
import os
from server.config import Config  #  CONFIGURACIÓN CENTRALIZADA

# Semillas (opcional)
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

BASE_DIR = Path(__file__).resolve().parent

#  USAR CONFIGURACIÓN CENTRALIZADA
DATABASE_PATH = BASE_DIR / Config.DATABASE_PATH
MODEL_PATH = BASE_DIR / Config.MODEL_PATH
TRAINING_DATA_PATH = BASE_DIR / Config.TRAINING_DATA_PATH

def load_data_from_db():
    """Cargar datos desde SQLite en lugar de JSON"""
    print(" Cargando datos desde la base de datos...")
    
    #  VERIFICAR QUE EXISTE LA BASE DE DATOS
    if not DATABASE_PATH.exists():
        raise FileNotFoundError(f"No encontré la base de datos en {DATABASE_PATH}")
    
    conn = sqlite3.connect(DATABASE_PATH)
    cursor = conn.cursor()
    
    # Obtener todos los FAQs
    cursor.execute('SELECT tag, patterns, responses FROM faqs')
    rows = cursor.fetchall()
    conn.close()
    
    words = []
    classes = []
    documents = []
    ignore_words = ["?", "!", ".", ","]
    
    # Procesar datos desde la base de datos
    for row in rows:
        tag = row[0]
        patterns = json.loads(row[1])  # Convertir de JSON string a lista
        responses = json.loads(row[2]) # Convertir de JSON string a lista
        
        for pattern in patterns:
            w = pattern.lower().split()  # Tokenización simple
            words.extend(w)
            documents.append((w, tag))
            if tag not in classes:
                classes.append(tag)
    
    print(f" Datos cargados: {len(documents)} patrones, {len(classes)} clases")
    return words, classes, documents, ignore_words

def main():
    """Función principal del entrenamiento"""
    try:
        #  VERIFICAR CONFIGURACIÓN AL INICIAR
        Config.validate()
        
        # Cargar los datos desde la base de datos
        words, classes, documents, ignore_words = load_data_from_db()

        # Verificar que hay datos
        if len(documents) == 0:
            raise ValueError("No se encontraron datos en la base de datos. Ejecuta primero database/database.py")

        # Limpiar palabras y ordenar
        words = sorted(list(set([w for w in words if w not in ignore_words])))
        classes = sorted(list(set(classes)))

        print(f" Vocabulario: {len(words)} palabras únicas")
        print(f" Clases: {classes}")

        # Crear datos de entrenamiento (BoW + one-hot)
        training = []
        output_empty = [0] * len(classes)

        for pattern_words, tag in documents:
            bag = [1 if w in pattern_words else 0 for w in words]
            output_row = list(output_empty)
            output_row[classes.index(tag)] = 1
            training.append([bag, output_row])

        random.shuffle(training)
        training = np.array(training, dtype=object)

        train_x = np.array(list(training[:, 0]), dtype=np.float32)
        train_y = np.array(list(training[:, 1]), dtype=np.float32)

        print(f" Datos de entrenamiento preparados: {len(train_x)} ejemplos")

        # Asegurar que existen los directorios
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        os.makedirs(os.path.dirname(TRAINING_DATA_PATH), exist_ok=True)

        # Construir el modelo
        model = Sequential([
            Dense(128, input_shape=(train_x.shape[1],), activation="relu"),
            Dropout(0.5),
            Dense(64, activation="relu"),
            Dropout(0.5),
            Dense(train_y.shape[1], activation="softmax")
        ])

        # Compilar y entrenar
        sgd = SGD(learning_rate=0.01, momentum=0.9, nesterov=True)
        model.compile(loss="categorical_crossentropy", optimizer=sgd, metrics=["accuracy"])

        print(" Iniciando entrenamiento del modelo...")
        hist = model.fit(train_x, train_y, epochs=200, batch_size=5, verbose=1)

        # Guardar el modelo y los archivos de datos
        model.save(MODEL_PATH)

        # Guardar solo lo necesario para la inferencia (no los datos de entrenamiento completos)
        with open(TRAINING_DATA_PATH, "wb") as f:
            pickle.dump({
                "words": words, 
                "classes": classes, 
                "ignore_words": ignore_words
            }, f)

        print(f" Modelo entrenado y guardado en: {MODEL_PATH}")
        print(f" Datos de entrenamiento guardados en: {TRAINING_DATA_PATH}")
        print(f" Precisión final: {hist.history['accuracy'][-1]:.4f}")

        # Mostrar estadísticas finales
        print(f"\n RESUMEN DEL ENTRENAMIENTO:")
        print(f"   • Patrones de entrenamiento: {len(documents)}")
        print(f"   • Palabras en vocabulario: {len(words)}")
        print(f"   • Clases (intents): {len(classes)}")
        print(f"   • Épocas de entrenamiento: {len(hist.history['accuracy'])}")
        
        return True
        
    except Exception as e:
        print(f" Error durante el entrenamiento: {e}")
        return False

if __name__ == "__main__":
    main()