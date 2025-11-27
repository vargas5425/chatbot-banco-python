from flask import Flask, render_template, request, jsonify, session, redirect, url_for
import json
import numpy as np
import tensorflow as tf
import random
import pickle
import requests
from pathlib import Path
import os
import re
import sqlite3
import time
from config import Config  #  SIMPLE Y DIRECTO #  IMPORTAR CONFIGURACIÓN CENTRALIZADA
from auth import AuthManager

# ==========================
# CONFIG
# ==========================
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"  # Desactivar logs de TensorFlow
app = Flask(__name__)

app.secret_key = 'tu_clave_secreta_muy_segura_aqui_2025' 

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR.parent / "model"
DATA_DIR = BASE_DIR.parent / "data"

#  USAR CONFIGURACIÓN CENTRALIZADA
model_path = MODEL_DIR / "chatbot_model.h5"
training_data_path = BASE_DIR.parent / Config.TRAINING_DATA_PATH
database_path = BASE_DIR.parent / Config.DATABASE_PATH

CONFIDENCE_THRESHOLD = 0.60
SIMILARITY_THRESHOLD = 0.35
DEBUG = True

# ==========================
#  INICIALIZAR AUTH MANAGER
# ==========================
auth_manager = AuthManager()

# ==========================
#  SISTEMA DE CACHE DE CONVERSACIÓN MEJORADO
# ==========================
class ConversationManager:
    def __init__(self):
        self.conversation_cache = {}  # Cache por session_id
        self.db_path = Path(__file__).resolve().parent.parent / Config.DATABASE_PATH
        
    def get_user_cache(self, user_id):
        """Obtener o crear cache para un usuario"""
        if user_id not in self.conversation_cache:
            self.conversation_cache[user_id] = {
                'last_intent': None,
                'last_question': None,
                'conversation_count': 0,
                'last_response': None,
                'conversation_history': []
            }
        return self.conversation_cache[user_id]
    
    def is_negative_response(self, user_input):
        """Detectar si es una respuesta NEGATIVA - MÁS COMPLETO"""
        user_input_lower = user_input.lower().strip()
        
        # Palabras y frases negativas
        negative_words = [
            'no quiero', 'no deseo', 'no necesito', 'no me interesa', 'no gracias',
            'no por ahora', 'para nada', 'nunca', 'jamás', 'ni hablar', 'olvídalo',
            'no', 'nah', 'para nada', 'ni lo sueñes', 'de ninguna manera'
        ]
        
        # Frases que indican rechazo específico
        rejection_phrases = [
            'no quiero abrir', 'no deseo solicitar', 'no necesito un', 'no me interesa el',
            'no quiero obtener', 'no quiero una', 'no quiero un', 'no deseo tener'
        ]
        
        # Verificar palabras negativas simples (solo en respuestas cortas)
        if len(user_input_lower.split()) <= 4:
            if any(word in user_input_lower for word in ['no', 'nah', 'nop', 'nope']):
                return True
        
        # Verificar frases negativas completas
        if any(phrase in user_input_lower for phrase in negative_words):
            return True
            
        # Verificar frases de rechazo específico
        if any(phrase in user_input_lower for phrase in rejection_phrases):
            return True
            
        return False
    
    def handle_negative_response(self, user_input, user_id):
        """Manejar respuestas negativas de forma apropiada"""
        user_input_lower = user_input.lower().strip()
        
        # Detectar a qué se está negando el usuario
        negative_responses = {
            'cuenta': "Entiendo, no hay problema. Abrir una cuenta no es obligatorio. ¿Hay algo más en lo que pueda ayudarte?",
            'tarjeta': "Comprendo, no todos necesitan una tarjeta. ¿Te interesa conocer otros servicios como cuentas de ahorro o inversiones?",
            'préstamo': "Entiendo, solicitar un préstamo es una decisión importante. ¿Quizás te interese información sobre cuentas de ahorro o inversiones?",
            'prestamo': "Entiendo, solicitar un préstamo es una decisión importante. ¿Quizás te interese información sobre cuentas de ahorro o inversiones?",
            'crédito': "Comprendo, el crédito no es para todos. ¿Hay otros servicios bancarios que te interesen?",
            'credito': "Comprendo, el crédito no es para todos. ¿Hay otros servicios bancarios que te interesen?",
            'inversión': "Entiendo, invertir requiere planeación. ¿Tal vez te interese información sobre cuentas de ahorro?",
            'inversion': "Entiendo, invertir requiere planeación. ¿Tal vez te interese información sobre cuentas de ahorro?",
            'seguro': "Comprendo, los seguros son opcionales. ¿En qué otro aspecto puedo ayudarte?"
        }
        
        # Buscar qué producto está rechazando
        for product, response in negative_responses.items():
            if product in user_input_lower:
                return response
        
        # Respuesta genérica para negaciones no específicas
        generic_negative_responses = [
            "Entiendo, no hay problema. ¿Hay algo más en lo que pueda asistirte?",
            "Comprendo. ¿Te interesa conocer sobre otros servicios bancarios?",
            "De acuerdo. Estoy aquí para ayudarte cuando lo necesites.",
            "Entendido. ¿En qué otro aspecto puedo orientarte?"
        ]
        
        return random.choice(generic_negative_responses)
    
    def is_affirmative_response(self, user_input):
        """Detectar si es respuesta afirmativa - MÁS PRECISO"""
        user_input_lower = user_input.lower().strip()

        # ✅ PRIMERO verificar que NO sea negación
        if self.is_negative_response(user_input):
            return False
        
        affirmative_words = ['sí', 'si', 'sip', 'claro', 'por supuesto', 'ok', 'vale', 
                            'adelante', 'guíame', 'guiame', 'sígueme', 'sigame', 'continua',
                            'exacto', 'correcto', 'afirmativo', 'por favor', 'dime', 'cuéntame',
                            'informame', 'quiero saber', 'me interesa', 'me gustaría']
        
        affirmative_phrases = [
            'si me gustaría', 'si quiero', 'si dime', 'si cuéntame', 
            'si informame', 'si me interesa', 'claro que sí', 'por supuesto que sí',
            'me gustaría saber', 'quiero conocer', 'dime más'
        ]
        
        # ✅ EXCLUIR frases que son NUEVAS preguntas (no respuestas afirmativas)
        new_question_indicators = [
            'tarjeta', 'cuenta', 'préstamo', 'prestamo', 'crédito', 'credito',
            'inversión', 'inversion', 'seguro', 'transferencia', 'app', 'bloquear',
            'qué', 'cómo', 'cuándo', 'dónde', 'por qué', 'para qué', 'cuál'
        ]
        
        # Si contiene indicadores de NUEVA pregunta, NO es respuesta afirmativa
        if any(indicator in user_input_lower for indicator in new_question_indicators):
            print(" Detectada NUEVA pregunta, no respuesta afirmativa")
            return False
        
        # Verificar palabras individuales (solo si son respuestas cortas)
        if len(user_input_lower.split()) <= 3:  # Solo para respuestas cortas
            if any(word in user_input_lower for word in affirmative_words):
                return True
        
        # Verificar frases completas
        if any(phrase in user_input_lower for phrase in affirmative_phrases):
            return True
            
        return False
    
    def is_follow_up_question(self, user_input, user_id):
        """Detectar si es una pregunta de seguimiento (MÁS ESTRICTA)"""
        user_input_lower = user_input.lower().strip()
        user_cache = self.get_user_cache(user_id)
        last_intent = user_cache.get('last_intent')
        
        # Si no hay contexto previo, no es seguimiento
        if not last_intent:
            return False
        
        #  NUEVO: Si la pregunta es MUY LARGA, no es seguimiento
        palabras = len(user_input.split())
        if palabras > 15:
            print(f" Pregunta muy larga ({palabras} palabras), no es seguimiento")
            return False
        
        #  NUEVO: Si la pregunta cambia completamente de tema, no es seguimiento
        current_intent = self.detect_intent_from_text(user_input)
        if current_intent and current_intent != last_intent:
            print(f" Cambio de tema detectado: {last_intent} -> {current_intent}, no es seguimiento")
            return False

        #  PALABRAS DE SEGUIMIENTO EXPLÍCITAS (SOLO las que indican CONTINUACIÓN)
        follow_up_keywords = [
            'y qué', 'y luego', 'después', 'siguiente', 'paso', 'qué más',
            'y entonces', 'continúa', 'sigue', 'luego qué', 'después de eso',
            'qué sigue', 'y después', 'y luego qué'
        ]
        
        #  PALABRAS QUE INDICAN NUEVA CONSULTA (NO seguimiento)
        new_query_indicators = [
            'informacion sobre', 'información sobre', 'quiero saber sobre', 
            'necesito informacion', 'dime sobre', 'cuéntame sobre',
            'qué es', 'que es', 'cómo funciona', 'como funciona',
            'requisitos para', 'documentos para', 'proceso para',
            'cómo solicito', 'cómo aplico', 'condiciones de',
            'beneficios de', 'características de', 'ventajas de'
        ]
        
        # Si contiene indicadores de NUEVA consulta, NO es seguimiento
        if any(indicator in user_input_lower for indicator in new_query_indicators):
            print(f" Detectada NUEVA consulta específica, no seguimiento")
            return False
        
        # Verificar si la pregunta contiene palabras de seguimiento EXPLÍCITAS
        tiene_seguimiento_explicito = any(keyword in user_input_lower for keyword in follow_up_keywords)
        
        if tiene_seguimiento_explicito:
            print(f" Seguimiento EXPLÍCITO detectado para intent: {last_intent}")
            return True
        
        return False
    
    def handle_follow_up(self, user_input, user_id):
        """Manejar respuestas de seguimiento (GENÉRICO para cualquier intent)"""
        user_cache = self.get_user_cache(user_id)
        last_intent = user_cache.get('last_intent')
        
        print(f" DEBUG FOLLOW-UP: last_intent = {last_intent}, user_input = {user_input}")
        
        if last_intent:
            try:
                #  CONECTAR DIRECTAMENTE A LA BD PARA OBTENER RESPUESTAS
                conn = sqlite3.connect(self.db_path)
                cursor = conn.cursor()
                
                cursor.execute('SELECT responses FROM faqs WHERE tag = ?', (last_intent,))
                result = cursor.fetchone()
                conn.close()
                
                if result:
                    responses = json.loads(result[0])
                    if responses:
                        # Elegir una respuesta aleatoria DIFERENTE a la última
                        available_responses = responses.copy()
                        
                        # Si hay una última respuesta, intentar no repetirla
                        last_response = user_cache.get('last_response')
                        if last_response in available_responses and len(available_responses) > 1:
                            available_responses.remove(last_response)
                        
                        response = random.choice(available_responses)
                        
                        # Guardar esta respuesta como la última
                        user_cache['last_response'] = response
                        
                        print(f" Usando respuesta de BD para {last_intent}")
                        return response
                        
            except Exception as e:
                print(f" Error en follow-up BD: {e}")
        
        return None
    
    def detect_intent_from_text(self, user_text):
        """Detectar automáticamente la intención del texto (GENÉRICO)"""
        user_text_lower = user_text.lower()
        
        # Mapeo de palabras clave a intents (automático)
        intent_keywords = {
            'cuentas': ['cuenta', 'cuentas', 'ahorro', 'cheques', 'abrir cuenta', 'nómina'],
            'prestamos': ['préstamo', 'prestamo', 'credito', 'crédito', 'financiamiento', 'hipoteca'],
            'tarjetas': ['tarjeta', 'visa', 'mastercard', 'débito', 'credito', 'crédito', 'plastic'],
            'inversiones': ['inversión', 'inversion', 'invertir', 'bolsa', 'cetes', 'fondos', 'acciones'],
            'seguros': ['seguro', 'seguros', 'aseguradora', 'póliza', 'poliza'],
            'transferencias': ['transferencia', 'transferir', 'envío', 'envio', 'remesa'],
            'bloqueo': ['bloquear', 'bloqueo', 'perdí', 'perdi', 'robo', 'extravío'],
            'app': ['app', 'aplicación', 'aplicacion', 'móvil', 'movil', 'digital', 'online']
        }
        
        # Buscar la intención con más coincidencias
        best_intent = None
        max_matches = 0
        
        for intent, keywords in intent_keywords.items():
            matches = sum(1 for keyword in keywords if keyword in user_text_lower)
            if matches > max_matches:
                max_matches = matches
                best_intent = intent
        
        return best_intent
    
    def update_conversation_context(self, user_id, intent, question=None):
        """Actualizar el contexto de la conversación"""
        user_cache = self.get_user_cache(user_id)
        user_cache['last_intent'] = intent
        user_cache['last_question'] = question
        user_cache['conversation_count'] += 1
        
        # Guardar en el historial
        user_cache['conversation_history'].append({
            'intent': intent,
            'question': question,
            'timestamp': time.time()
        })
        
        # Mantener solo los últimos 10 mensajes del historial
        if len(user_cache['conversation_history']) > 10:
            user_cache['conversation_history'] = user_cache['conversation_history'][-10:]
            
        print(f" Cache actualizado: {intent} para usuario {user_id}")

# Instancia global del gestor de conversación
conv_manager = ConversationManager()

# ==========================
# CARGA MODELO Y DATOS
# ==========================
if not model_path.exists():
    raise FileNotFoundError(f"No encontré el modelo en {model_path}")

model = tf.keras.models.load_model(model_path)

with open(training_data_path, "rb") as f:
    data = pickle.load(f)
words = data["words"]
classes = data["classes"]

# ==========================
#  VALIDAR CONFIGURACIÓN AL INICIAR
# ==========================
def validate_configuration():
    """Validar que toda la configuración necesaria esté disponible"""
    if not database_path.exists():
        print(f"  Advertencia: Base de datos no encontrada en {database_path}")
    print(" Configuración del servidor validada correctamente")

# Validar al inicio
validate_configuration()

# ==========================
# FILTRO DE CONTEXTO BANCARIO
# ==========================
def es_pregunta_bancaria(mensaje: str) -> bool:
    # Determinar si la pregunta está relacionada con bancos/finanzas
    mensaje_lower = mensaje.lower()
    
    #  PALABRAS CLAVE BANCARIAS
    palabras_bancarias = {
        # Productos bancarios
        'cuenta', 'cuentas', 'ahorro', 'ahorros', 'cheque', 'cheques', 'depósito', 'depósitos',
        'tarjeta', 'tarjetas', 'crédito', 'débito', 'visa', 'mastercard', 
        'préstamo', 'préstamos', 'hipoteca', 'hipotecas', 'financiamiento', 'crédito',
        'inversión', 'inversiones', 'bolsa', 'cetes', 'fondos', 'acciones', 'divisas',
        'seguro', 'seguros', 'fondo', 'pensión', 'retiro',
        
        # Servicios bancarios
        'banco', 'bancario', 'bancaria', 'bancos', 'financiero', 'financiera',
        'transferencia', 'transferencias', 'pago', 'pagos', 'nomina', 'nómina',
        'sucursal', 'cajero', 'atm', 'app', 'digital', 'banca',
        
        # Términos financieros
        'tasa', 'interés', 'intereses', 'comisión', 'comisiones', 'saldo', 'balance',
        'estado de cuenta', 'extracto', 'factura', 'recibo', 'póliza',
        'plazo', 'corto plazo', 'largo plazo', 'rentabilidad', 'liquidez',
        
        # Monedas y montos
        'peso', 'pesos', 'dólar', 'dólares', 'euro', 'euros', 'moneda', 'divisa',
        'monto', 'cantidad', 'dinero', 'efectivo', 'capital'
    }
    
    #  EXPRESIONES BANCARIAS COMUNES
    expresiones_bancarias = [
        'abrir cuenta', 'bloquear tarjeta', 'solicitar préstamo', 'pagar tarjeta',
        'transferir dinero', 'estado de cuenta', 'tarjeta de crédito', 'tarjeta de débito',
        'cuenta de ahorro', 'cuenta corriente', 'invertir en', 'tasa de interés',
        'seguro de vida', 'fondo de inversión', 'retiro voluntario', 'pago de nómina',
        'cajero automático', 'banca en línea', 'app bancaria', 'contraseña olvidada'
    ]
    
    # Verificar palabras clave
    for palabra in palabras_bancarias:
        if palabra in mensaje_lower:
            return True
    
    # Verificar expresiones completas
    for expresion in expresiones_bancarias:
        if expresion in mensaje_lower:
            return True
    
    # Análisis más avanzado - verificar contexto financiero
    palabras_mensaje = set(mensaje_lower.split())
    coincidencias = palabras_mensaje.intersection(palabras_bancarias)
    
    # Si hay al menos 2 palabras bancarias, es probable que sea pregunta bancaria
    if len(coincidencias) >= 2:
        return True
    
    return False

def get_respuesta_no_bancaria(mensaje: str) -> str:
    #Respuesta elegante para preguntas no bancarias
    respuestas = [
        "Soy un asistente especializado en servicios bancarios y financieros. "
        "Puedo ayudarte con consultas sobre cuentas, tarjetas, préstamos, inversiones "
        "y otros servicios del banco. ¿En qué aspecto financiero necesitas ayuda?",
        
        "Mi experiencia está en el área bancaria y financiera. Si tienes preguntas sobre "
        "tarjetas de crédito, cuentas de ahorro, préstamos o inversiones, con gusto te ayudo. "
        "¿Hay algo específico del banco en lo que pueda asistirte?",
        
        "Como asistente bancario, me especializo en temas financieros. Puedo orientarte sobre "
        "nuestros productos como cuentas, tarjetas, seguros o planes de inversión. "
        "¿Qué servicio bancario te interesa conocer?",
        
        "Me dedico exclusivamente a asesorar sobre servicios bancarios. Si necesitas información "
        "sobre cómo abrir una cuenta, solicitar un préstamo, invertir tus ahorros o cualquier "
        "otro tema financiero, estoy aquí para ayudarte."
    ]
    
    return random.choice(respuestas)

# ==========================
# FUNCIONES PARA FAQs INDIVIDUALES
# ==========================
def generar_tag_desde_pregunta(pregunta: str) -> str:
    """Generar un tag único y legible desde la pregunta"""
    try:
        # Limpiar y tomar palabras clave
        palabras = re.findall(r'\w+', pregunta.lower())
        
        # Filtrar palabras comunes
        palabras_comunes = {
            'que', 'como', 'cuando', 'donde', 'por', 'para', 'y', 'o', 'de', 'la', 
            'el', 'los', 'las', 'un', 'una', 'unos', 'unas', 'es', 'son', 'con', 
            'sin', 'al', 'del', 'se', 'su', 'sus', 'mi', 'tu', 'me', 'te', 'le', 
            'lo', 'nos', 'os', 'les', 'qué', 'cómo', 'cuándo', 'dónde', 'más', 'menos',
            'sobre', 'entre', 'hacia', 'desde', 'esta', 'este', 'esto', 'estas', 'estos'
        }
        
        palabras_clave = [p for p in palabras if p not in palabras_comunes and len(p) > 2]
        
        if palabras_clave:
            # Usar hasta 3 palabras clave para el tag
            tag = "_".join(palabras_clave[:6])
        else:
            # Fallback: usar primeras palabras
            palabras_validas = [p for p in palabras if len(p) > 2]
            tag = "_".join(palabras_validas[:6]) if palabras_validas else "nueva_pregunta"
        
        # Limitar longitud y asegurar que sea válido
        tag = tag[:30].rstrip('_')
        
        # Si el tag está vacío, usar timestamp
        if not tag:
            tag = f"pregunta_{int(time.time())}"
        
        return tag
        
    except Exception as e:
        print(f" Error generando tag: {e}")
        return f"pregunta_{int(time.time())}"

def save_new_question_to_db(pregunta: str, respuesta: str):
    """Guardar nuevas preguntas como FAQs individuales con tags únicos"""
    try:
        conn = sqlite3.connect(database_path)
        cursor = conn.cursor()
        
        # 1. Generar un tag único basado en la pregunta
        tag = generar_tag_desde_pregunta(pregunta)
        
        print(f"  Generando tag: '{tag}' para pregunta: '{pregunta[:50]}...'")
        
        # 2. Verificar si el tag ya existe
        cursor.execute('SELECT id, patterns FROM faqs WHERE tag = ?', (tag,))
        existing = cursor.fetchone()
        
        if existing:
            # Si existe, agregar el patrón a la FAQ existente
            faq_id, patterns_json = existing
            patterns = json.loads(patterns_json)
            
            # Verificar si la pregunta ya existe en los patrones
            if pregunta not in patterns:
                patterns.append(pregunta)
                cursor.execute('UPDATE faqs SET patterns = ? WHERE id = ?', 
                             (json.dumps(patterns, ensure_ascii=False), faq_id))
                print(f" Patrón agregado a FAQ existente: {tag}")
            else:
                print(f"  La pregunta ya existe en la FAQ: {tag}")
        else:
            # 3. Crear NUEVA FAQ individual
            patterns = [pregunta]
            responses = [respuesta]
            
            cursor.execute('''
                INSERT INTO faqs (tag, patterns, responses, context) 
                VALUES (?, ?, ?, ?)
            ''', (tag, json.dumps(patterns, ensure_ascii=False), 
                  json.dumps(responses, ensure_ascii=False), "generado_auto"))
            
            print(f" NUEVA FAQ CREADA: '{tag}'")
            print(f"    Patrones: 1")
            print(f"    Respuestas: 1")
        
        conn.commit()
        conn.close()
        return True
        
    except Exception as e:
        print(f"[ERROR] No se pudo guardar la nueva FAQ: {e}")
        return False
    
def mejorar_seleccion_tag(user_text: str, matches: list) -> list:
    """Mejorar la selección del tag con lógica de desempate MEJORADA"""
    
    user_text_lower = user_text.lower()
    
    print(f" ANÁLISIS DE INTENCIÓN MEJORADO para: '{user_text}'")
    
    # Palabras que indican ESPECIFICIDAD del tipo de préstamo
    specific_loan_words = {
        'hipotecario', 'hipoteca', 'vivienda', 'casa', 'propiedad', 'escritura',
        'automotriz', 'auto', 'vehículo', 'carro', 'coche', 
        'personal', 'personales'
    }
    
    # Palabras que indican GENERALIDAD
    general_loan_words = {
        'prestamo', 'préstamo', 'credito', 'crédito', 'financiamiento',
        'solicitar', 'obtener', 'conseguir', 'quiero', 'necesito'
    }
    
    user_has_specific_intent = any(word in user_text_lower for word in specific_loan_words)
    user_has_general_intent = any(word in user_text_lower for word in general_loan_words)
    
    print(f"   Intención detectada: específica={user_has_specific_intent}, general={user_has_general_intent}")
    
    for match in matches:
        tag = match['tag']
        pattern = match['pattern'].lower()
        
        #  BONUS POR ESPECIFICIDAD
        if user_has_specific_intent:
            if any(word in tag for word in ['otros', 'hipotecario', 'automotriz', 'personal']):
                match['score'] += 0.5
                print(f"    Bonus por tag ESPECÍFICO '{tag}': +0.5")
            elif any(word in tag for word in ['todo', 'general']):
                match['score'] -= 0.3
                print(f"    Penalización por tag GENERAL '{tag}': -0.3")
        
        #  BONUS POR COINCIDENCIA EXACTA DE PALABRAS CLAVE
        user_words = set(user_text_lower.split())
        pattern_words = set(pattern.split())
        
        specific_matches = user_words.intersection(specific_loan_words)
        if specific_matches:
            match['score'] += len(specific_matches) * 0.4
            print(f"    Bonus por palabras específicas {specific_matches}: +{len(specific_matches)*0.4}")
        
        #  BONUS POR PATRÓN MÁS ESPECÍFICO
        pattern_specificity = len([w for w in pattern_words if w in specific_loan_words])
        match['score'] += pattern_specificity * 0.3
        if pattern_specificity > 0:
            print(f"    Bonus por patrón específico ({pattern_specificity} palabras): +{pattern_specificity*0.3}")
    
    #  ORDENAR Y MOSTRAR RESULTADOS MEJORADOS
    matches.sort(key=lambda x: x['score'], reverse=True)
    
    print(f" RANKING FINAL MEJORADO:")
    for i, match in enumerate(matches[:5]):
        print(f"   {i+1}. '{match['tag']}' - score: {match['score']:.2f} - patrón: '{match['pattern']}'")
    
    return matches

def get_response_from_all_faqs(user_text: str) -> str:
    """Buscar respuesta en TODAS las FAQs (VERSIÓN CORREGIDA)"""
    try:
        conn = sqlite3.connect(database_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT tag, patterns, responses FROM faqs')
        all_faqs = cursor.fetchall()
        conn.close()
        
        user_text_lower = user_text.lower().strip()
        user_words = set(user_text_lower.split())
        
        #  FILTRAR PALABRAS MUY COMUNES que causan falsas coincidencias
        common_words_filter = {'que', 'qué', 'como', 'cómo', 'donde', 'dónde', 'cuando', 'cuándo', 
                              'por', 'para', 'y', 'o', 'de', 'la', 'el', 'los', 'las', 'un', 'una'}
        user_words_filtered = user_words - common_words_filter
        
        if not user_words_filtered:
            print(" Pregunta con solo palabras comunes, saltando FAQs")
            return None
        
        best_tag = None
        best_pattern = None
        best_score = 0
        best_responses = None
        
        for tag, patterns_json, responses_json in all_faqs:
            try:
                patterns = json.loads(patterns_json)
                responses = json.loads(responses_json)
                
                # 1. PRIMERO: Buscar coincidencia exacta
                if user_text in patterns:
                    print(f" COINCIDENCIA EXACTA en FAQ: '{tag}'")
                    pattern_index = patterns.index(user_text)
                    return responses[pattern_index] if pattern_index < len(responses) else responses[0]
                
                # 2. SEGUNDO: Buscar coincidencia exacta en minúsculas
                matching_patterns = [p for p in patterns if user_text_lower == p.lower()]
                if matching_patterns:
                    print(f" COINCIDENCIA EXACTA (case-insensitive) en FAQ: '{tag}'")
                    pattern_index = patterns.index(matching_patterns[0])
                    return responses[pattern_index] if pattern_index < len(responses) else responses[0]
                
                # 3. TERCERO: Buscar por palabras clave en patrones
                for pattern in patterns:
                    pattern_lower = pattern.lower()
                    pattern_words = set(pattern_lower.split())
                    pattern_words_filtered = pattern_words - common_words_filter
                    
                    common_words = user_words_filtered.intersection(pattern_words_filtered)
                    
                    if common_words:
                        score = len(common_words) / min(len(user_words_filtered), len(pattern_words_filtered))
                        
                        print(f" Coincidencia: '{tag}' - patrón: '{pattern}' - score: {score:.2f} - palabras: {common_words}")
                        
                        if score > best_score:
                            best_score = score
                            best_tag = tag
                            best_pattern = pattern
                            best_responses = responses
                            
            except (json.JSONDecodeError, TypeError) as e:
                print(f"  Error decodificando FAQ {tag}: {e}")
                continue
        
        # Si encontramos una buena coincidencia
        if best_tag and best_score > 0.6 and best_responses:
            print(f" MEJOR COINCIDENCIA en FAQ: '{best_tag}' - patrón: '{best_pattern}' - score: {best_score:.2f}")
            
            #  CORRECCIÓN: Usar best_responses en lugar de best_match['responses']
            return get_most_relevant_response(user_text_lower, best_responses)
        
        return None
        
    except Exception as e:
        print(f"[ERROR] Buscando en FAQs: {e}")
        return None

def get_most_relevant_response(user_text: str, responses: list) -> str:
    """Elegir la respuesta más relevante - VERSIÓN MEJORADA CON MÁS PALABRAS CLAVE"""
    user_text_lower = user_text.lower()
    user_words = set(user_text_lower.split())
    
    best_response = None
    best_match_count = 0

    #  PALABRAS CLAVE EXPANDIDAS - MÁS ESPECÍFICAS
    keyword_priority = {
        # Préstamos hipotecarios
        'hipotecario': 20, 'hipoteca': 20, 'vivienda': 15, 'casa': 15, 'propiedad': 15, 'escritura': 20,
        
        # Préstamos automotrices
        'automotriz': 20, 'auto': 15, 'vehículo': 15, 'carro': 15, 'coche': 15,
        
        # Préstamos personales
        'personal': 15, 'personales': 15,
        
        # Términos generales de préstamos
        'préstamo': 10, 'prestamo': 10, 'crédito': 8, 'credito': 8, 'financiamiento': 8,
        
        # Acciones y requisitos
        'solicitar': 8, 'obtener': 8, 'conseguir': 8, 'requisitos': 12, 'documentos': 10,
        'necesito': 6, 'quiero': 6, 'deseo': 6,
        
        # Términos de tarjetas
        'débito': 10, 'debito': 10, 'visa': 5, 'mastercard': 5,
        'costo': 6, 'activar': 8, 'bloquear': 8
    }
    
    print(f" BUSCANDO RESPUESTA MÁS RELEVANTE entre {len(responses)} opciones")
    print(f"   Pregunta: '{user_text}'")
    
    for i, response in enumerate(responses):
        response_lower = response.lower()
        response_words = set(response_lower.split())
        
        # Contar palabras en común entre la pregunta y la respuesta
        common_words = user_words.intersection(response_words)
        match_count = len(common_words)
        
        #  BONUS por palabras clave prioritarias
        bonus_score = 0
        matched_keywords = []
        
        for keyword, bonus in keyword_priority.items():
            if keyword in user_text_lower and keyword in response_lower:
                bonus_score += bonus
                matched_keywords.append(keyword)
        
        total_score = match_count + bonus_score
        
        print(f"    Respuesta {i}: '{response[:60]}...'")
        print(f"      Palabras comunes: {common_words}")
        print(f"      Keywords: {matched_keywords} → bonus: {bonus_score}")
        print(f"      SCORE TOTAL: {total_score} (base: {match_count} + bonus: {bonus_score})")
        
        if total_score > best_match_count:
            best_match_count = total_score
            best_response = response
            print(f"       NUEVA MEJOR RESPUESTA!")
    
    if best_response and best_match_count > 0:
        print(f" RESPUESTA FINAL SELECCIONADA (score: {best_match_count}):")
        print(f"   '{best_response}'")
        return best_response
    
    # Si no hay coincidencias, usar la primera respuesta
    if responses:
        print(" Usando primera respuesta disponible (fallback)")
        return responses[0]
    
    return "No tengo una respuesta específica para esa consulta."

def verificar_crecimiento_faqs():
    """Ver cuántas FAQs nuevas se han generado"""
    try:
        conn = sqlite3.connect(database_path)
        cursor = conn.cursor()
        
        # Contar FAQs totales y FAQs generadas automáticamente
        cursor.execute('SELECT COUNT(*) FROM faqs')
        total_faqs = cursor.fetchone()[0]
        
        cursor.execute('SELECT COUNT(*) FROM faqs WHERE context = "generado_auto"')
        faqs_generadas = cursor.fetchone()[0]
        
        cursor.execute('SELECT COUNT(*) FROM faqs WHERE context != "generado_auto"')
        faqs_originales = cursor.fetchone()[0]
        
        conn.close()
        
        print(f"\n ESTADÍSTICAS DE FAQs:")
        print(f"    Total FAQs: {total_faqs}")
        print(f"    FAQs originales: {faqs_originales}")
        print(f"    FAQs generadas: {faqs_generadas}")
        print(f"    Crecimiento: {faqs_generadas} nuevas FAQs aprendidas")
        
        return total_faqs, faqs_generadas
        
    except Exception as e:
        print(f" Error en estadísticas: {e}")
        return 0, 0

# ==========================
# ✅ RESTANTE DEL CÓDIGO IGUAL (las funciones se mantienen igual)
# ==========================
def get_response_from_db(tag: str):
    """Obtener respuesta desde la base de datos SQLite"""
    try:
        conn = sqlite3.connect(database_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT responses FROM faqs WHERE tag = ?', (tag,))
        result = cursor.fetchone()
        conn.close()
        
        if result:
            responses = json.loads(result[0])
            return random.choice(responses)
        else:
            return None
    except Exception as e:
        print(f"[ERROR] Error accediendo a la base de datos: {e}")
        return None

def get_intent_patterns_from_db(tag: str):
    """Obtener patrones desde la base de datos"""
    try:
        conn = sqlite3.connect(database_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT patterns FROM faqs WHERE tag = ?', (tag,))
        result = cursor.fetchone()
        conn.close()
        
        if result:
            patterns = json.loads(result[0])
            return patterns
        else:
            return []
    except Exception as e:
        print(f"[ERROR] Error obteniendo patrones: {e}")
        return []

# ==========================
# UTILIDADES (MANTENIDAS)
# ==========================
def clean_up_sentence(sentence: str):
    return [word.lower() for word in re.findall(r"\w+", sentence)]

def bag_of_words(sentence: str):
    sentence_words = clean_up_sentence(sentence)
    bag = [0] * len(words)
    for s in sentence_words:
        for i, w in enumerate(words):
            if w == s:
                bag[i] = 1
    return np.array(bag, dtype=np.float32)

def predict_class(sentence: str, threshold: float = 0.25):
    p = bag_of_words(sentence)
    res = model.predict(np.array([p]), verbose=0)[0]
    results = [[i, r] for i, r in enumerate(res) if r > threshold]
    results.sort(key=lambda x: x[1], reverse=True)
    return [{"intent": classes[i], "probability": float(prob)} for i, prob in results]

def get_response(predictions):
    if not predictions:
        return None
    tag = predictions[0]["intent"]
    return get_response_from_db(tag)

def get_intent_patterns(tag: str):
    return get_intent_patterns_from_db(tag)

def similitud_basica(frase: str, patrones: list):
    frase_palabras = set(clean_up_sentence(frase))
    if not frase_palabras:
        return 0.0
    patrones_palabras = set()
    for p in patrones:
        patrones_palabras.update(clean_up_sentence(p))
    coincidencias = frase_palabras.intersection(patrones_palabras)
    return len(coincidencias) / max(len(frase_palabras), 1)

# ==========================
# DETECCIÓN DE VAGUEDAD Y RESPUESTAS GENÉRICAS (MANTENIDAS)
# ==========================
VAGUE_TRIGGERS = [
    "duda", "dudas", "tengo dudas", "tengo una duda", "no se", "no sé",
    "ayuda", "ayúdame", "no entiendo", "problema", "tengo un problema"
]
GENERIC_RESPONSE_TRIGGERS = [
    "lo siento", "contact", "llama", "centro de atención", "chat en vivo",
    "contáctanos", "para poder ayudarte", "contacta a nuestro", "llame"
]

def is_vague_input(text: str) -> bool:
    t = text.lower().strip()
    if len(t) <= 2:
        return True
    for v in VAGUE_TRIGGERS:
        if v in t:
            return True
    return False

def is_generic_response(resp: str) -> bool:
    if not resp:
        return True
    r = resp.lower()
    for g in GENERIC_RESPONSE_TRIGGERS:
        if g in r:
            return True
    return False

def guardar_pregunta_nueva(pregunta: str, respuesta: str):
    """Guarda preguntas no reconocidas con su respuesta para entrenamiento futuro."""
    print(f" Intentando guardar pregunta: '{pregunta}'")
    print(f" Respuesta a guardar: '{respuesta[:100]}...'")
    
    success = save_new_question_to_db(pregunta, respuesta)  #  GUARDAR EL RESULTADO
    
    if success:
        print(" Pregunta guardada exitosamente en FAQs")
    else:
        print(" Error guardando pregunta en FAQs")
    
    return success  #  RETORNAR EL RESULTADO

# ==========================
# RAZONAMIENTO (Groq + fallback) - CON FILTRO BANCARIO
# ==========================
def razonamiento_simple(mensaje: str) -> str:
    m = mensaje.lower()
    if "bloquead" in m and "tarjeta" in m:
        return "Si tu tarjeta está bloqueada, puedes desbloquearla desde la app del banco o contactando a soporte. ¿Quieres que te guíe paso a paso?"
    if "préstamo" in m or "prestamo" in m:
        return "¿Sobre qué tipo de préstamo deseas información: personal, hipotecario o automotriz?"
    if "tarjeta" in m:
        return "¿Te refieres a tarjeta de crédito o débito?"
    if "abrir" in m and "cuenta" in m:
        return "Puedes abrir una cuenta presentando tu identificación y comprobante de domicilio."
    if "duda" in m or "no se" in m or "no sé" in m:
        return "¿Sobre qué tienes dudas? (cuentas, préstamos, tarjetas, seguridad, etc.)"
    return f"No tengo una respuesta exacta para '{mensaje}', pero he registrado tu consulta para mejorar mi conocimiento."

def razonamiento_mejorado(mensaje: str) -> str:
    """Respuestas simuladas de IA solo para temas bancarios"""
    
    #  Filtrar preguntas no bancarias
    if not es_pregunta_bancaria(mensaje):
        return get_respuesta_no_bancaria(mensaje)
    
    m = mensaje.lower()
    
    # Respuestas específicas para preguntas bancarias comunes
    respuestas_simuladas = {
        "invertir": "Para invertir en la bolsa: 1) Abre cuenta en broker autorizado 2) Comienza con fondos indexados 3) Diversifica 4) Consulta asesor. ¿Te interesa algún broker específico?",
        "bolsa": "La inversión en bolsa implica comprar acciones de empresas. Recomiendo empezar con ETFs o fondos indexados para menor riesgo. ¿Tienes experiencia previa?",
        "préstamo": "Ofrecemos: Préstamo personal (hasta $50,000, 12-36 meses), Hipotecario (desde $500,000, 10-20 años), Automotriz (hasta $300,000, 1-5 años). ¿Cuál te interesa?",
        "tarjeta crédito": "Tarjetas de crédito: Clásica (límite $15,000), Oro ($50,000), Platino ($100,000). Todas con seguros y beneficios. ¿Qué uso le darías?",
        "cuenta": "Para abrir cuenta necesitas: INE, comprobante domicilio, RFC. Puede ser en línea o sucursal. ¿Quieres el enlace para apertura digital?",
        "ahorro": "Opciones de ahorro: Cuenta básica (1% anual), CETES (hasta 11%), Fondos de inversión (3-8%). ¿Buscas corto o largo plazo?",
        "bloquear": "Para bloquear tarjeta: App móvil → Seguridad → Bloquear temporalmente, o llama al 55-1234-5678 las 24/7.",
        "seguro": "Tenemos seguros para: Auto, Hogar, Vida, Gastos médicos. ¿Para qué necesitas cobertura?"
    }
    
    # Buscar coincidencias en el mensaje
    for clave, respuesta in respuestas_simuladas.items():
        if clave in m:
            return respuesta
    
    # Si no encuentra coincidencia específica pero es pregunta bancaria
    categorias = ["inversiones", "préstamos", "tarjetas", "cuentas", "seguros", "ahorro"]
    for categoria in categorias:
        if categoria in m:
            return f"Puedo ayudarte con {categoria}. ¿Tienes alguna pregunta específica sobre tasas, requisitos o beneficios?"
    
    # Respuesta genérica para preguntas bancarias no específicas
    return "Entiendo tu consulta bancaria. Para darte la información más precisa, ¿podrías especificar si es sobre cuentas, tarjetas, préstamos o inversiones?"

def razonamiento_groq(mensaje: str) -> str:
    """Usar Groq API - DEJA QUE GROQ DECIDA si es bancario o no"""
    try:
        GROQ_API_KEY = os.getenv('GROQ_API_KEY')
        if not GROQ_API_KEY:
            print(" No hay clave Groq")
            return None
            
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json"
        }
        
        modelos = [
            "llama-3.1-8b-instant",
            "llama-3.1-70b-versatile", 
            "mixtral-8x7b-32768",
            "gemma2-9b-it"
        ]
        
        #  PROMPT MEJORADO - Groq decide si puede responder
        system_prompt = """Eres un asistente virtual especializado en servicios bancarios y financieros.

INSTRUCCIONES IMPORTANTES:
1. Da respuestas BREVES y CONCISAS
2. NO uses asteriscos (*) ni markdown
3. Evita explicaciones largas o detalles innecesarios
4. Usa listas simples con números o guiones
5. Máximo 3-4 líneas por respuesta
6. Si haces una lista, que sea corta (máximo 4-5 elementos)

EJEMPLO DE RESPUESTA IDEAL:
Para "¿Qué tipos de préstamos hay?":
Los préstamos son formas de financiamiento para distintas necesidades. Tipos principales:
1. Préstamos personales: para gastos generales
2. Préstamos hipotecarios: para comprar casa
3. Préstamos automotrices: para comprar vehículos
4. Préstamos educativos: para estudios

ÁREAS PERMITIDAS:
- Cuentas bancarias
- Tarjetas
- Préstamos
- Inversiones
- Seguros
- Banca digital
- Tasas y comisiones

Si la pregunta NO es bancaria o financiera, responde:
"Soy un asistente bancario. ¿En qué servicio financiero puedo ayudarte?"

Recuerda: SÉ BREVE Y DIRECTO."""

        for modelo in modelos:
            print(f" Probando modelo: {modelo}")
            
            payload = {
                "messages": [
                    {
                        "role": "system", 
                        "content": system_prompt
                    },
                    {
                        "role": "user", 
                        "content": mensaje
                    }
                ],
                "model": modelo,
                "temperature": 0.3,
                "max_tokens": 200,  # Limitado para respuestas más cortas
                "top_p": 0.8,
                "frequency_penalty": 0.5,  # Evita repeticiones
                "presence_penalty": 0.5  # Favorece respuestas concisas
            }
            
            try:
                response = requests.post(url, headers=headers, json=payload, timeout=20)
                print(f" Status Groq ({modelo}): {response.status_code}")
                
                if response.status_code == 200:
                    data = response.json()
                    respuesta = data['choices'][0]['message']['content'].strip()
                    if respuesta and len(respuesta) > 10:  # Reducido el mínimo
                        print(f" {modelo} respondió!")
                        return respuesta
                elif response.status_code == 400:
                    continue
                else:
                    print(f" Error con {modelo}: {response.status_code}")
                    continue
                    
            except Exception as e:
                print(f" Excepción con {modelo}: {e}")
                continue
        
        return None
            
    except Exception as e:
        print(f" Excepción general Groq: {e}")
        return None


def razonamiento_por_api(mensaje: str) -> str:
    """Sistema que funciona con Groq - Sin guardado directo"""
    print(f"🔍 Buscando respuesta inteligente para: '{mensaje}'")
    
    # 1. PRIMERO Groq (CONFIABLE Y GRATIS)
    respuesta_groq = razonamiento_groq(mensaje)
    if respuesta_groq and len(respuesta_groq) > 30:
        print(" Usando Groq - Respuesta inteligente")
        return respuesta_groq
    
    # 2. SOLO si Groq falla, usar razonamiento mejorado
    print(" Groq no disponible, usando razonamiento local")
    respuesta_local = razonamiento_mejorado(mensaje)
    
    return respuesta_local

# ==========================
# RUTAS
# ==========================
@app.route("/")
def home():
    """Página principal - PÚBLICA"""
    # Si ya está logueado, mostrar nombre, sino mostrar botones de login
    user_nombre = session.get('user_nombre') if session.get('logged_in') else None
    return render_template("index.html", user_nombre=user_nombre)

# ==========================
# RUTA CHATBOT ACTUALIZADA
# ==========================
@app.route("/get")
def get_bot_response():
    """Endpoint del chatbot - REQUIERE LOGIN"""
    if not session.get('logged_in'):
        return jsonify({
            "response": " Por favor, inicia sesión para usar el chatbot.",
            "login_required": True
        })
    
    user_text = (request.args.get("msg") or "").strip()
    user_id = session.get('user_id', 'default_user')
    
    if not user_text:
        return jsonify({"response": "Por favor, escribe tu consulta."})

    print(f" Mensaje recibido: '{user_text}' de usuario: {user_id}")

    # ✅ PRIMERO: Verificar si es una NEGACIÓN
    if conv_manager.is_negative_response(user_text):
        print(" Detectada respuesta NEGATIVA...")
        negative_response = conv_manager.handle_negative_response(user_text, user_id)
        return jsonify({
            "response": negative_response,
            "confidence": 1.0,
            "source": "negative_response",
            "user_nombre": session.get('user_nombre'),
            "debug": {
                "negative_detected": True,
                "intent": "rejection"
            } if DEBUG else None
        })

    # ✅ SEGUNDO: Verificar si es respuesta afirmativa O pregunta de seguimiento
    if conv_manager.is_affirmative_response(user_text) or conv_manager.is_follow_up_question(user_text, user_id):
        print(" Detectada respuesta afirmativa o pregunta de seguimiento...")
        follow_up_response = conv_manager.handle_follow_up(user_text, user_id)
        if follow_up_response:
            print(" Usando respuesta de seguimiento con cache")
            return jsonify({
                "response": follow_up_response,
                "confidence": 1.0,
                "source": "conversation_cache",
                "user_nombre": session.get('user_nombre'),
                "debug": {
                    "cache_hit": True,
                    "intent": "follow_up"
                } if DEBUG else None
            })
        
        #  NUEVO: Si la pregunta es LARGA/COMPLEJA, IR DIRECTAMENTE A GROQ
    palabras = len(user_text.split())
    print(f" DEBUG LONGITUD: '{user_text[:50]}...' - {palabras} palabras")
    if palabras > 10:  # Más de 10 palabras
        print(f" Pregunta compleja ({palabras} palabras), usando Groq directamente...")
        respuesta_groq = razonamiento_por_api(user_text)
   
        if respuesta_groq:
            #  GUARDAR COMO NUEVA FAQ INDIVIDUAL (usando la misma lógica de validación)
            negative_phrases = ['no tengo', 'no puedo', 'no sé', 'no se', 'lo siento']
            if (len(respuesta_groq) > 30 and 
                not any(phrase in respuesta_groq.lower() for phrase in negative_phrases)):
                print(" Guardando respuesta de pregunta compleja en FAQs...")
                if guardar_pregunta_nueva(user_text, respuesta_groq):
                    print(" Nueva FAQ guardada exitosamente")
                    #  Actualizar contexto solo si se guardó exitosamente
                    detected_intent = conv_manager.detect_intent_from_text(user_text)
                    if detected_intent:
                        print(f" Guardando contexto: {detected_intent}")
                        conv_manager.update_conversation_context(user_id, detected_intent, user_text)
            
            return jsonify({
                "response": respuesta_groq,
                "confidence": 1.0,
                "source": "groq_directo",
                "user_nombre": session.get('user_nombre'),
                "debug": {
                    "palabras": palabras,
                    "complejidad": "alta",
                    "cache_hit": False
                } if DEBUG else None
            })

    #  PRIMERO: Buscar en la base de datos de FAQs
    respuesta_cache = get_response_from_all_faqs(user_text)
    if respuesta_cache:
        print(" Usando respuesta de FAQs existentes")
        
        #  DETECTAR INTENCIÓN AUTOMÁTICAMENTE
        detected_intent = conv_manager.detect_intent_from_text(user_text)
        if detected_intent:
            print(f" Guardando contexto automático: {detected_intent}")
            conv_manager.update_conversation_context(user_id, detected_intent, user_text)
        
        return jsonify({
            "response": respuesta_cache,
            "confidence": 1.0,
            "source": "faqs_bd",
            "user_nombre": session.get('user_nombre'),
            "debug": {
                "cache_hit": True,
                "intent": detected_intent
            } if DEBUG else None
        })

    #  SEGUNDO: Si no hay respuesta en BD, usar Groq
    print(" No se encontró respuesta en FAQs, consultando a Groq...")
    respuesta_groq = razonamiento_por_api(user_text)  # Ya no necesita el parámetro guardar_en_bd
    
    #  ÚNICO PUNTO DE GUARDADO: Si Groq da una respuesta válida y útil, guardarla en BD
    negative_phrases = ['no tengo', 'no puedo', 'no sé', 'no se', 'lo siento']
    if (respuesta_groq and 
        len(respuesta_groq) > 30 and 
        not any(phrase in respuesta_groq.lower() for phrase in negative_phrases)):
        
        print(" Guardando respuesta válida en FAQs...")
        if guardar_pregunta_nueva(user_text, respuesta_groq):
            print(" Nueva FAQ guardada exitosamente")
            #  Detectar y guardar intención solo si se guardó la FAQ
            detected_intent = conv_manager.detect_intent_from_text(user_text)
            if detected_intent:
                print(f" Guardando contexto: {detected_intent}")
                conv_manager.update_conversation_context(user_id, detected_intent, user_text)
        else:
            print(" Error guardando nueva FAQ")

    return jsonify({
        "response": respuesta_groq if respuesta_groq else "Lo siento, no pude encontrar una respuesta para tu pregunta.",
        "confidence": 1.0 if respuesta_groq else 0.0,
        "source": "groq_api",
        "user_nombre": session.get('user_nombre'),
        "debug": {
            "intent": detected_intent,
            "cache_hit": False,
            "source": "groq_api",
            "user_id": user_id
        } if DEBUG else None
    })

# ==========================
# RUTAS DE AUTENTICACIÓN (NUEVAS)
# ==========================
@app.route("/login", methods=["GET", "POST"])
def login():
    """Página de inicio de sesión"""
    # Si ya está logueado, redirigir al home
    if session.get('logged_in'):
        return redirect(url_for('home'))
    
    if request.method == "POST":
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "").strip()
        
        success, result = auth_manager.iniciar_sesion(email, password)
        
        if success:
            session['user_id'] = result['id']
            session['user_email'] = result['email']
            session['user_nombre'] = result['nombre']
            session['logged_in'] = True
            
            return jsonify({
                "success": True,
                "message": f"Bienvenido/a {result['nombre']}",
                "redirect": url_for('home')
            })
        else:
            return jsonify({
                "success": False,
                "message": result
            })
    
    return render_template("login.html")

@app.route("/registro", methods=["GET", "POST"])
def registro():
    """Página de registro"""
    # Si ya está logueado, redirigir al home
    if session.get('logged_in'):
        return redirect(url_for('home'))
    
    if request.method == "POST":
        email = request.form.get("email", "").strip()
        password = request.form.get("password", "").strip()
        nombre = request.form.get("nombre", "").strip()
        telefono = request.form.get("telefono", "").strip()
        
        # Validaciones básicas
        if not email or not password or not nombre:
            return jsonify({
                "success": False,
                "message": "Email, contraseña y nombre son obligatorios"
            })
        
        success, result = auth_manager.registrar_usuario(email, password, nombre, telefono)
        
        if success:
            return jsonify({
                "success": True,
                "message": result,
                "redirect": url_for('login')
            })
        else:
            return jsonify({
                "success": False,
                "message": result
            })
    
    return render_template("registro.html")

@app.route("/logout")
def logout():
    """Cerrar sesión"""
    session.clear()
    return redirect(url_for('home'))

@app.route("/perfil")
def perfil():
    """Página de perfil del usuario"""
    if not session.get('logged_in'):
        return redirect(url_for('login'))
    
    user_data = auth_manager.obtener_usuario(session['user_id'])
    return render_template("perfil.html", user=user_data)

# ==========================
# RUN
# ==========================
if __name__ == "__main__":
    # Verificar que la base de datos existe
    if not database_path.exists():
        print(f"[ADVERTENCIA] Base de datos no encontrada en {database_path}")
        print("Ejecuta primero: python database/database.py")
    
    # Mostrar estadísticas al iniciar
    verificar_crecimiento_faqs()
    app.run(debug=True)