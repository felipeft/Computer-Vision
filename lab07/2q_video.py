import sys
import time
import cv2
import numpy as np
import os

# Carrega os modelos HaarCascade
path_modelos = "./models/"
modelo_rosto = os.path.join(path_modelos, "haarcascade_frontalface_default.xml")
modelo_olhos = os.path.join(path_modelos, "haarcascade_eye.xml")
modelo_boca = os.path.join(path_modelos, "haarcascade_mcs_mouth.xml")

detector_rosto = cv2.CascadeClassifier(modelo_rosto)
detector_olhos = cv2.CascadeClassifier(modelo_olhos)
detector_boca = cv2.CascadeClassifier(modelo_boca)

# Resoluções para testar
resolucoes = [
    (640, 480),
    (320, 240),
    (160, 120),
    (1280, 720)
]

# Captura de vídeo
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("Erro ao abrir a câmera")
    sys.exit(1)

print("\nPressione 'q' para ir para a próxima resolução.\n")

tempos_execucao = []

for (w, h) in resolucoes:
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    print(f"Resolução: {w}x{h}")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Erro ao capturar o frame.")
            break

        img_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Cronometrar tudo
        inicio = time.time()
        rostos = detector_rosto.detectMultiScale(img_gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        
        for (x, y, rw, rh) in rostos:
            # desenha o rosto
            cv2.rectangle(frame, (x, y), (x + rw, y + rh), (0, 0, 255), 2)

            roi_gray = img_gray[y:y+rh, x:x+rw]
            roi_color = frame[y:y+rh, x:x+rw]

            # Detecta olhos dentro da região do rosto
            olhos = detector_olhos.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=8)
            for idx, (ex, ey, ew, eh) in enumerate(olhos):
                cor = (255, 0, 0) if idx == 0 else (0, 255, 0)  # Azul: olho esquerdo, Verde: olho direito
                cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), cor, 2)

            # Detecta boca (normalmente abaixo da metade inferior do rosto)
            boca_regiao = roi_gray[int(rh/2):, :]
            bocas = detector_boca.detectMultiScale(boca_regiao, scaleFactor=1.1, minNeighbors=20)
            for (mx, my, mw, mh) in bocas:
                my_adjusted = my + int(rh/2)  # ajustar y para coordenada do rosto
                cv2.rectangle(roi_color, (mx, my_adjusted), (mx+mw, my_adjusted+mh), (0, 255, 255), 2)
                break  # só desenha uma boca

        tempo = (time.time() - inicio) * 1000  # em ms

        texto = f"Tempo: {tempo:.2f} ms"
        cv2.putText(frame, texto, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

        cv2.imshow("detector_completo", frame)

        key = cv2.waitKey(1)
        if key == ord('q'):
            tempos_execucao.append((w, h, tempo))
            cv2.destroyAllWindows()
            break

cap.release()
cv2.destroyAllWindows()

# Imprime resultados
print("\nResultados:")
print(f"{'Resolução':<15} {'Tempo (ms)':<10}")
for w, h, t in tempos_execucao:
    print(f"{w}x{h:<7} {t:.2f}")

# Exporta como CSV
with open("2q - video -tempos_completo.", "w") as f:
    f.write("Resolução,Tempo (ms)\n")
    for w, h, t in tempos_execucao:
        f.write(f"{w}x{h},{t:.2f}\n")

print("Tabela salva em '2q - video -tempos_completo.csv'")
