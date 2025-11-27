import subprocess
import time
import sys
from pathlib import Path
from server.config import Config  #  IMPORTAR CONFIGURACIÓN CENTRALIZADA

ROOT = Path(__file__).resolve().parent

def check_api_key():
    """Verificar que la API key de OpenAI está disponible"""
    if not Config.OPENAI_API_KEY:
        print(" OPENAI_API_KEY no encontrada en configuración")
        print(" Asegúrate de tener un archivo .env con tu clave OpenAI")
        return False
    else:
        print(" OpenAI API Key configurada correctamente")
        return True

def run_training():
    """Ejecuta el script de entrenamiento del modelo."""
    print("Iniciando el entrenamiento del modelo...")
    
    #  VERIFICAR CONFIGURACIÓN
    try:
        Config.validate()
    except ValueError as e:
        print(f" Error de configuración: {e}")
        return False
        
    try:
        subprocess.run([sys.executable, str(ROOT / "Entrenamiento.py")], check=True)
        print(" Entrenamiento completado y modelo guardado.")
        return True
    except subprocess.CalledProcessError as e:
        print(f" Error durante el entrenamiento: {e}")
        return False
    except FileNotFoundError:
        print(f" No se encontró Entrenamiento.py en la raíz del proyecto")
        return False

def start_server():
    """Inicia el servidor web Flask."""
    print("Iniciando el servidor web...")
    
    #  VERIFICAR CONFIGURACIÓN
    try:
        Config.validate()
    except ValueError as e:
        print(f" Error de configuración: {e}")
        return False
        
    try:
        training_data_path = ROOT / Config.TRAINING_DATA_PATH  #  USAR CONFIG
        model_path = ROOT / Config.MODEL_PATH  #  USAR CONFIG
        
        if not training_data_path.exists() or training_data_path.stat().st_size == 0:
            print(" training_data.pkl no existe o está vacío. Ejecuta el entrenamiento primero.")
            return False
        
        if not model_path.exists():
            print(" chatbot_model.h5 no existe. Ejecuta el entrenamiento primero.")
            return False
            
        print(" Archivos de modelo encontrados. Iniciando servidor...")
        subprocess.run([sys.executable, str(ROOT / "server" / "Interfaz.py")], check=True)
        return True
        
    except subprocess.CalledProcessError as e:
        print(f" El servidor terminó con error: {e}")
        return False
    except KeyboardInterrupt:
        print(" Servidor web detenido.")
        return True

def check_dependencies():
    """Verificar que la base de datos tiene datos antes de entrenar"""
    print(" Verificando dependencias...")
    
    #  VERIFICAR CONFIGURACIÓN
    try:
        Config.validate()
    except ValueError as e:
        print(f" Error de configuración: {e}")
        return False
    
    # Verificar base de datos
    db_path = ROOT / Config.DATABASE_PATH  #  USAR CONFIG
    if not db_path.exists():
        print(" No se encontró la base de datos. Ejecuta primero:")
        print("   python database/database.py")
        return False
    
    # Verificar que la BD tiene datos
    try:
        import sqlite3
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute('SELECT COUNT(*) FROM faqs')
        count = cursor.fetchone()[0]
        conn.close()
        
        if count == 0:
            print(" La base de datos está vacía. Ejecuta primero:")
            print("   python database/database.py")
            return False
            
        print(f" Base de datos OK: {count} FAQs encontradas")
        return True
        
    except Exception as e:
        print(f" Error verificando base de datos: {e}")
        return False

if __name__ == "__main__":
    print(" INICIANDO SISTEMA CHATBOT BANCARIO")
    print("=" * 50)
    
    # Verificar argumentos de línea de comandos
    if len(sys.argv) > 1:
        if sys.argv[1] == "train":
            if check_dependencies():
                run_training()
            sys.exit(0)
        elif sys.argv[1] == "server":
            start_server()  #  SOLO INICIAR SERVIDOR, SIN ENTRENAR
            sys.exit(0)
        elif sys.argv[1] == "setup":
            print(" Ejecutando configuración inicial...")
            subprocess.run([sys.executable, str(ROOT / "database" / "database.py")], check=True)
            sys.exit(0)
    
    #  CAMBIA ESTO: Solo iniciar servidor, NO entrenar
    if check_dependencies():
        start_server()  # ← QUITA run_training() de aquí
    else:
        print("\n SOLUCIÓN:")
        print("1. Ejecuta: python database/database.py")
        print("2. Luego: python Main.py")
        print("O usa: python Main.py setup")