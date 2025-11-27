import sqlite3
import json
import os
from pathlib import Path
import sys  #  AGREGAR ESTA LÍNEA

#  AGREGAR ESTO AL PRINCIPIO - ANTES de cualquier import
BASE_DIR = Path(__file__).resolve().parent.parent  # Sube un nivel más
sys.path.insert(0, str(BASE_DIR))  # Agrega el directorio raíz al path

from server.config import Config  #  AHORA SÍ FUNCIONARÁ

def create_database():
    """Crear la base de datos y tabla para las FAQs"""
    
    #  USAR CONFIGURACIÓN CENTRALIZADA
    db_path = BASE_DIR / Config.DATABASE_PATH  # Usar BASE_DIR ya definido
    
    # Asegurarnos que la carpeta data existe
    data_dir = os.path.dirname(db_path)
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        print(f" Carpeta '{data_dir}' creada")
    
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Crear tabla de FAQs
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS faqs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            tag TEXT NOT NULL,
            patterns TEXT NOT NULL,
            responses TEXT NOT NULL,
            context TEXT DEFAULT ''
        )
    ''')
    
    # Crear tabla para logs de conversaciones (opcional)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS chat_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_message TEXT NOT NULL,
            bot_response TEXT NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')

     #  NUEVA: Crear tabla de usuarios (AGREGAR ESTO)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS usuarios (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            nombre TEXT NOT NULL,
            telefono TEXT,
            fecha_registro DATETIME DEFAULT CURRENT_TIMESTAMP,
            ultimo_login DATETIME,
            activo BOOLEAN DEFAULT 1
        )
    ''')
    
    conn.commit()
    conn.close()
    print(f" Base de datos creada exitosamente en: {db_path}")
    return db_path

def migrate_from_json(json_file_path='dataset/bank_faq.json'):
    """Migrar datos desde JSON a SQLite"""
    try:
        #  USAR BASE_DIR para rutas absolutas
        json_path = BASE_DIR / json_file_path
        
        # Verificar si el archivo JSON existe
        if not json_path.exists():
            print(f"  Archivo {json_path} no encontrado")
            print(" Buscando en otras ubicaciones...")
            
            # Buscar en otras posibles ubicaciones
            posibles_rutas = [
                'dataset/bank_faq.json',
                'bank_faq.json',
                'data/bank_faq.json'
            ]
            
            for ruta in posibles_rutas:
                full_path = BASE_DIR / ruta
                if full_path.exists():
                    json_path = full_path
                    print(f" Archivo encontrado en: {ruta}")
                    break
            else:
                print(" No se encontró el archivo JSON en ninguna ubicación")
                return False
        
        print(f" Leyendo archivo: {json_path}")
        
        # Leer el JSON original
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        #  USAR CONFIGURACIÓN CENTRALIZADA PARA LA RUTA DE LA BD
        db_path = BASE_DIR / Config.DATABASE_PATH
        
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Contador para estadísticas
        inserted_count = 0
        
        # Verificar la estructura del JSON
        if 'intents' not in data:
            print(" El archivo JSON no tiene la clave 'intents'")
            print(f" Claves encontradas: {list(data.keys())}")
            conn.close()
            return False
        
        print(f" Encontrados {len(data['intents'])} intents en el JSON")
        
        # Insertar datos en la base de datos
        for item in data.get('intents', []):
            # Verificar que el item tenga la estructura esperada
            if 'tag' not in item:
                print(f"  Item sin tag: {item}")
                continue
                
            if 'patterns' not in item:
                print(f"  Item {item['tag']} sin patterns")
                continue
                
            if 'responses' not in item:
                print(f"  Item {item['tag']} sin responses")
                continue
            
            # Convertir listas a strings JSON
            patterns_str = json.dumps(item['patterns'], ensure_ascii=False)
            responses_str = json.dumps(item['responses'], ensure_ascii=False)
            context = item.get('context', '')
            
            # Insertar en la base de datos
            cursor.execute('''
                INSERT INTO faqs (tag, patterns, responses, context)
                VALUES (?, ?, ?, ?)
            ''', (item['tag'], patterns_str, responses_str, context))
            
            inserted_count += 1
            print(f"   Insertado: '{item['tag']}' - {len(item['patterns'])} patrones, {len(item['responses'])} respuestas")
        
        conn.commit()
        conn.close()
        print(f" Migración completada: {inserted_count} intents insertados en la base de datos")
        return True
        
    except Exception as e:
        print(f" Error en la migración: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_database():
    """Probar que la base de datos funciona correctamente"""
    try:
        #  USAR CONFIGURACIÓN CENTRALIZADA
        db_path = BASE_DIR / Config.DATABASE_PATH
        
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Contar registros
        cursor.execute('SELECT COUNT(*) FROM faqs')
        count = cursor.fetchone()[0]
        
        # Obtener algunos tags con estadísticas
        cursor.execute('''
            SELECT tag, 
                   COUNT(*) as count_patterns,
                   (SELECT COUNT(*) FROM faqs) as total_intents
            FROM faqs 
            GROUP BY tag 
            LIMIT 10
        ''')
        
        results = cursor.fetchall()
        
        conn.close()
        
        print(f"\n ESTADÍSTICAS DE LA BASE DE DATOS:")
        print(f"   Total de intents: {count}")
        print(f"\n  Primeros 10 tags:")
        for tag, count_pat, total in results:
            print(f"   • {tag}")
        
        return True
        
    except Exception as e:
        print(f" Error probando la base de datos: {e}")
        return False

def verificar_estructura_json():
    """Verificar la estructura del archivo JSON"""
    json_path = BASE_DIR / 'dataset/bank_faq.json'
    
    if not json_path.exists():
        print(f" No se encuentra el archivo: {json_path}")
        return False
    
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        print(f" ESTRUCTURA DEL ARCHIVO JSON:")
        print(f"   Ubicación: {json_path}")
        print(f"   Claves principales: {list(data.keys())}")
        
        if 'intents' in data:
            print(f"   Número de intents: {len(data['intents'])}")
            
            # Mostrar primer intent como ejemplo
            if data['intents']:
                first_intent = data['intents'][0]
                print(f"\n    Ejemplo del primer intent:")
                print(f"      Tag: {first_intent.get('tag', 'N/A')}")
                print(f"      Patrones: {len(first_intent.get('patterns', []))}")
                print(f"      Respuestas: {len(first_intent.get('responses', []))}")
                print(f"      Contexto: {first_intent.get('context', 'N/A')}")
        
        return True
        
    except Exception as e:
        print(f" Error leyendo el JSON: {e}")
        return False

if __name__ == "__main__":
    print(" INICIANDO CONFIGURACIÓN DE BASE DE DATOS...")
    print("=" * 50)
    
    #  VALIDACIÓN FLEXIBLE (sin verificar BD)
    try:
        Config.validate(check_database=False)  # ← NO verificar BD
        print(" Configuración validada correctamente")
    except Exception as e:
        print(f"  Advertencia: {e}")
    
    # 0. Primero verificar la estructura del JSON
    print("\n1.  VERIFICANDO ARCHIVO JSON...")
    verificar_estructura_json()
    
    print("\n2.  CREANDO BASE DE DATOS...")
    # 1. Crear base de datos
    db_path = create_database()  # ← AHORA SÍ PUEDE CREAR LA BD
    
    print("\n3.  MIGRANDO DATOS DESDE JSON...")
    # 2. Migrar datos desde JSON
    migrate_from_json('dataset/bank_faq.json')
    
    print("\n4.  VERIFICANDO BASE DE DATOS...")
    # 3. Probar la base de datos
    test_database()
    
    #  AHORA SÍ validar que la BD existe
    try:
        Config.validate(check_database=True)
        print(" Base de datos verificada exitosamente")
    except Exception as e:
        print(f"  Error final: {e}")
    
    print("\n" + "=" * 50)
    print(" CONFIGURACIÓN COMPLETADA!")
    print("\n Estructura creada:")
    print(f"   • {Config.DATABASE_PATH}")
    print("   • dataset/bank_faq.json (original)")