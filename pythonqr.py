import cv2
import numpy as np
import time
from datetime import datetime

class HighQualityQRScanner:
    def __init__(self):
        self.detected_qrs = []
        self.last_detection_time = 0
        self.cooldown = 1.5
        
    def start_scanning(self):
        # Inicializar cámara con máxima calidad
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)  # CAP_DSHOW para mejor rendimiento en Windows
        
        # CONFIGURACIÓN AVANZADA PARA MÁXIMA NITIDEZ
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)   # Resolución Full HD
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        cap.set(cv2.CAP_PROP_FPS, 30)             # FPS altos
        cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)        # Autofoco ACTIVADO
        cap.set(cv2.CAP_PROP_FOCUS, 0)           # Foco automático
        cap.set(cv2.CAP_PROP_BRIGHTNESS, 0.55)   # Brillo optimizado
        cap.set(cv2.CAP_PROP_CONTRAST, 0.5)      # Contraste
        cap.set(cv2.CAP_PROP_SATURATION, 0.6)    # Saturación
        cap.set(cv2.CAP_PROP_SHARPNESS, 0.7)     # Nitidez MAXIMA
        cap.set(cv2.CAP_PROP_GAIN, 0.5)          # Ganancia
        cap.set(cv2.CAP_PROP_EXPOSURE, -5)       # Exposición (ajustar según necesidad)
        
        # Verificar configuración aplicada
        actual_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        actual_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        
        print(f"🔧 Configuración de cámara:")
        print(f"   Resolución: {actual_width}x{actual_height}")
        print(f"   FPS: {actual_fps}")
        print(f"   Autofoco: {cap.get(cv2.CAP_PROP_AUTOFOCUS)}")
        
        if not cap.isOpened():
            print("❌ Error: No se puede acceder a la cámara")
            return False
        
        print("🚀 LECTOR DE QR DE ALTA CALIDAD INICIADO")
        print("📋 Controles: Q=Salir, C=Limpiar, S=Guardar, +/-=Ajustar exposición")
        
        qr_detector = cv2.QRCodeDetector()
        exposure = -5
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("❌ Error leyendo frame de la cámara")
                    break
                
                # MEJORAR NITIDEZ DE LA IMAGEN
                enhanced_frame = self.enhance_image_quality(frame)
                
                # DETECCIÓN DE QR
                data, bbox, _ = qr_detector.detectAndDecode(enhanced_frame)
                
                qr_detected = False
                if data and len(data) > 0 and bbox is not None:
                    qr_detected = True
                    self.process_detected_qr(data, bbox, enhanced_frame)
                
                # DIBUJAR INTERFAZ
                display_frame = self.draw_high_quality_interface(enhanced_frame, data, bbox, qr_detected, exposure)
                
                cv2.imshow('🔍 Lector QR - Alta Nitidez - Q para Salir', display_frame)
                
                # CONTROLES
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('c'):
                    self.detected_qrs.clear()
                    print("🗑️ Historial limpiado")
                elif key == ord('s'):
                    self.save_detected_qrs()
                elif key == ord('+'):
                    exposure = min(0, exposure + 1)
                    cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
                    print(f"📸 Exposición aumentada: {exposure}")
                elif key == ord('-'):
                    exposure = max(-10, exposure - 1)
                    cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
                    print(f"📸 Exposición disminuida: {exposure}")
                
        except Exception as e:
            print(f"❌ Error: {e}")
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("👋 Scanner cerrado")
        
        return True
    
    def enhance_image_quality(self, frame):
        """Mejora la calidad de la imagen para máxima nitidez"""
        # 1. Mejorar contraste usando CLAHE en el canal L de LAB
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        l_enhanced = clahe.apply(l)
        lab_enhanced = cv2.merge([l_enhanced, a, b])
        frame_enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
        
        # 2. Reducción de ruido preservando bordes
        frame_enhanced = cv2.bilateralFilter(frame_enhanced, 9, 75, 75)
        
        # 3. Enfoque de imagen (sharpening)
        kernel = np.array([[-1,-1,-1], 
                          [-1, 9,-1],
                          [-1,-1,-1]])
        frame_enhanced = cv2.filter2D(frame_enhanced, -1, kernel)
        
        # 4. Ajuste de gamma para mejor contraste
        frame_enhanced = self.adjust_gamma(frame_enhanced, gamma=1.1)
        
        return frame_enhanced
    
    def adjust_gamma(self, image, gamma=1.0):
        """Ajusta gamma para mejorar contraste"""
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype("uint8")
        return cv2.LUT(image, table)
    
    def process_detected_qr(self, data, bbox, frame):
        """Procesa un QR detectado"""
        current_time = time.time()
        
        # Evitar duplicados recientes
        is_duplicate = any(
            qr['data'] == data and 
            (current_time - qr['time']) < self.cooldown 
            for qr in self.detected_qrs
        )
        
        if not is_duplicate:
            qr_info = {
                'data': data,
                'time': current_time,
                'timestamp': datetime.now().strftime("%H:%M:%S")
            }
            self.detected_qrs.append(qr_info)
            print(f"✅ [{qr_info['timestamp']}] QR detectado: {data}")
    
    def draw_high_quality_interface(self, frame, qr_data, bbox, qr_detected, exposure):
        """Dibuja una interfaz de alta calidad con el QR encerrado en verde"""
        height, width = frame.shape[:2]
        display_frame = frame.copy()
        
        # DIBUJAR CONTORNO VERDE DEL QR (PRECISO Y NÍTIDO)
        if qr_detected and bbox is not None:
            bbox = bbox.astype(int)
            n = len(bbox)
            
            # Contorno exterior grueso VERDE
            for i in range(n):
                cv2.line(display_frame, 
                        tuple(bbox[i][0]), 
                        tuple(bbox[(i+1) % n][0]), 
                        (0, 255, 0), 4)  # Línea más gruesa
            
            # Contorno interior fino para precisión
            for i in range(n):
                cv2.line(display_frame, 
                        tuple(bbox[i][0]), 
                        tuple(bbox[(i+1) % n][0]), 
                        (0, 200, 0), 1)
            
            # Esquinas resaltadas
            for point in bbox:
                cv2.circle(display_frame, tuple(point[0]), 6, (0, 255, 255), -1)
                cv2.circle(display_frame, tuple(point[0]), 3, (0, 150, 0), -1)
            
            # Texto del QR
            display_text = qr_data if len(qr_data) < 25 else qr_data[:22] + "..."
            text_size = cv2.getTextSize(display_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            text_x = bbox[0][0][0]
            text_y = bbox[0][0][1] - 10
            
            # Fondo para texto
            cv2.rectangle(display_frame, 
                         (text_x, text_y - text_size[1] - 5),
                         (text_x + text_size[0] + 10, text_y + 5),
                         (0, 0, 0), -1)
            
            cv2.putText(display_frame, display_text, 
                       (text_x + 5, text_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        # PANEL DE INFORMACIÓN SEMI-TRANSPARENTE
        overlay = display_frame.copy()
        cv2.rectangle(overlay, (0, 0), (width, 90), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7, display_frame, 0.3, 0, display_frame)
        
        # INFORMACIÓN DE ESTADO
        current_time = datetime.now().strftime("%H:%M:%S")
        cv2.putText(display_frame, f"LECTOR QR HD - {current_time}", 
                   (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        status_color = (0, 255, 0) if qr_detected else (0, 255, 255)
        status_text = "QR DETECTADO" if qr_detected else "ESCANEANDO..."
        cv2.putText(display_frame, f"Estado: {status_text}", 
                   (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
        
        cv2.putText(display_frame, f"QRs: {len(self.detected_qrs)} | Expo: {exposure}", 
                   (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # CONTROLES
        cv2.putText(display_frame, "Q:Salir  C:Limpiar  S:Guardar  +/-:Exposicion", 
                   (width - 400, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
        
        # CONSEJOS PARA MEJOR DETECCIÓN
        if not qr_detected:
            tips = [
                "CONSEJOS:",
                "• Acerca el QR lentamente",
                "• Buena iluminacion natural", 
                "• Enfoca a 15-25 cm de distancia",
                "• Evita sombras y reflejos"
            ]
            
            y_pos = height - 100
            for tip in tips:
                cv2.putText(display_frame, tip, (width - 280, y_pos), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1)
                y_pos += 18
        
        # ÚLTIMOS QR DETECTADOS
        y_pos = 100
        for i, qr in enumerate(self.detected_qrs[-4:]):
            text = f"{i+1}. {qr['data']}" if len(qr['data']) < 20 else f"{i+1}. {qr['data'][:17]}..."
            cv2.putText(display_frame, text, (10, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            y_pos += 20
        
        return display_frame
    
    def save_detected_qrs(self):
        """Guarda los QR detectados"""
        if not self.detected_qrs:
            print("❌ No hay QR detectados para guardar")
            return
        
        filename = f"qr_detectados_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                f.write("QR DETECTADOS - LECTOR HD\n")
                f.write("=" * 50 + "\n")
                f.write(f"Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"Total detectados: {len(self.detected_qrs)}\n\n")
                
                for i, qr in enumerate(self.detected_qrs, 1):
                    f.write(f"{i}. [{qr['timestamp']}] {qr['data']}\n")
            
            print(f"💾 QR guardados en: {filename}")
            print(f"📊 Total: {len(self.detected_qrs)} QR")
            
        except Exception as e:
            print(f"❌ Error guardando: {e}")

def main():
    print("=" * 60)
    print("           LECTOR DE QR CON CÁMARA HD")
    print("=" * 60)
    
    scanner = HighQualityQRScanner()
    success = scanner.start_scanning()
    
    if not success:
        print("❌ No se pudo iniciar el scanner. Verifica tu cámara.")

if __name__ == "__main__":
    main()