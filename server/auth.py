# auth.py
import sqlite3
import hashlib
import secrets
from pathlib import Path
from config import Config

class AuthManager:
    def __init__(self):
        self.db_path = Path(__file__).resolve().parent.parent / Config.DATABASE_PATH
    
    def _hash_password(self, password):
        """Hashear contraseña con salt"""
        salt = secrets.token_hex(16)
        return hashlib.pbkdf2_hmac('sha256', password.encode('utf-8'), salt.encode('utf-8'), 100000).hex()
    
    def _verify_password(self, password, hashed):
        """Verificar contraseña (implementación básica para demo)"""
        # En una app real, usarías bcrypt o similar
        # Para esta demo, usamos MD5 (NO usar en producción)
        test_hash = hashlib.md5(password.encode()).hexdigest()
        return test_hash == hashed
    
    def registrar_usuario(self, email, password, nombre, telefono=None):
        """Registrar nuevo usuario"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            # Verificar si el usuario ya existe
            cursor.execute('SELECT id FROM usuarios WHERE email = ?', (email,))
            if cursor.fetchone():
                return False, "El usuario ya existe"
            
            # Hash de la contraseña (MD5 para demo - NO usar en producción)
            password_hash = hashlib.md5(password.encode()).hexdigest()
            
            # Insertar nuevo usuario
            cursor.execute('''
                INSERT INTO usuarios (email, password, nombre, telefono) 
                VALUES (?, ?, ?, ?)
            ''', (email, password_hash, nombre, telefono))
            
            conn.commit()
            conn.close()
            return True, "Usuario registrado exitosamente"
            
        except Exception as e:
            return False, f"Error al registrar usuario: {str(e)}"
    
    def iniciar_sesion(self, email, password):
        """Iniciar sesión de usuario"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT id, email, password, nombre, telefono 
                FROM usuarios WHERE email = ? AND activo = 1
            ''', (email,))
            
            usuario = cursor.fetchone()
            
            if not usuario:
                return False, "Usuario no encontrado o inactivo"
            
            # Verificar contraseña
            user_id, user_email, stored_hash, nombre, telefono = usuario
            password_hash = hashlib.md5(password.encode()).hexdigest()
            
            if password_hash != stored_hash:
                return False, "Contraseña incorrecta"
            
            # Actualizar último login
            cursor.execute('UPDATE usuarios SET ultimo_login = CURRENT_TIMESTAMP WHERE id = ?', (user_id,))
            conn.commit()
            conn.close()
            
            user_data = {
                'id': user_id,
                'email': user_email,
                'nombre': nombre,
                'telefono': telefono
            }
            
            return True, user_data
            
        except Exception as e:
            return False, f"Error al iniciar sesión: {str(e)}"
    
    def obtener_usuario(self, user_id):
        """Obtener información del usuario por ID"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('''
                SELECT id, email, nombre, telefono, fecha_registro, ultimo_login 
                FROM usuarios WHERE id = ?
            ''', (user_id,))
            
            usuario = cursor.fetchone()
            conn.close()
            
            if usuario:
                return {
                    'id': usuario[0],
                    'email': usuario[1],
                    'nombre': usuario[2],
                    'telefono': usuario[3],
                    'fecha_registro': usuario[4],
                    'ultimo_login': usuario[5]
                }
            return None
            
        except Exception as e:
            print(f"Error obteniendo usuario: {e}")
            return None

    def verificar_usuario_existe(self, email):
        """Verificar si un usuario existe"""
        try:
            conn = sqlite3.connect(self.db_path)
            cursor = conn.cursor()
            
            cursor.execute('SELECT id FROM usuarios WHERE email = ?', (email,))
            existe = cursor.fetchone() is not None
            
            conn.close()
            return existe
            
        except Exception as e:
            print(f"Error verificando usuario: {e}")
            return False

# Instancia global para fácil acceso
auth_manager = AuthManager()