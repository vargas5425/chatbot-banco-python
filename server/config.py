# config.py
from dotenv import load_dotenv
import os
from pathlib import Path

load_dotenv()

class Config:
    #  GROQ
    GROQ_API_KEY = os.getenv('GROQ_API_KEY')
    
    #  BASE DE DATOS
    DATABASE_PATH = "data/bank_chatbot.db"
    
    #  MODELOS
    MODEL_PATH = "model/chatbot_model.h5"
    TRAINING_DATA_PATH = "training_data/training_data.pkl"
    
    #  VERIFICAR CLAVES CRÍTICAS (VERSIÓN MEJORADA)
    @classmethod
    def validate(cls, check_database=False):
        """Validar configuración de forma flexible"""
        
        # 1. Verificar API Key (siempre necesario)
        if not cls.GROQ_API_KEY:
            print("  GROQ_API_KEY no encontrada en .env")
            print(" Algunas funciones de IA podrían no estar disponibles")
        else:
            print(" GROQ_API_KEY configurada")

        # 2. Verificar BD solo si se solicita explícitamente
        if check_database:
            db_path = Path(__file__).resolve().parent.parent / cls.DATABASE_PATH
            if not db_path.exists():
                raise FileNotFoundError(f" Base de datos no encontrada en {db_path}")
            print(" Base de datos encontrada")
        
        # 3. Crear carpetas necesarias
        folders = ["data", "model", "training_data", "dataset"]
        for folder in folders:
            folder_path = Path(folder)
            folder_path.mkdir(exist_ok=True)
            print(f" Carpeta '{folder}' verificada")
        
        print(" Configuración validada correctamente")