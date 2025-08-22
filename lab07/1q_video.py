import sys
import time
import cv2
import numpy as np

#outros modelos em:
# https://github.com/opencv/opencv/tree/master/data/haarcascades

## Carrega o modelo HaarCascade
model_path = "./models/haarcascade_frontalface_default.xml"
detector = cv2.CascadeClassifier(model_path)

## Lista de resoluções para teste
resolucoes = [
    (640, 480),
    (320, 240),
    (160, 120),
    (1280, 720)
]

## Abre a câmera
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

        # Cronometragem
        inicio = time.time()
        results = detector.detectMultiScale(img_gray, scaleFactor=1.15, minNeighbors=5, minSize=(50, 50))
        tempo = (time.time() - inicio) * 1000  # em ms

        for (x, y, w_, h_) in results:
            cv2.rectangle(frame, (x, y), (x + w_, y + h_), (0, 0, 255), 2)

        texto = f"Tempo: {tempo:.2f} ms"
        cv2.putText(frame, texto, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

        cv2.imshow("result", frame)

        key = cv2.waitKey(1)
        if key == ord('q'):
            tempos_execucao.append((w, h, tempo))
            cv2.destroyAllWindows()
            break

cap.release()
cv2.destroyAllWindows()

## Mostra resultados ao final
print("\nResultados:")
print(f"{'Resolução':<15} {'Tempo (ms)':<10}")
for w, h, t in tempos_execucao:
    print(f"{w}x{h:<7} {t:.2f}")

with open("tempos.csv", "w") as f:
    f.write("Resolução,Tempo (ms)\n")
    for w, h, t in tempos_execucao:
        f.write(f"{w}x{h},{t:.2f}\n")

print("Tabela salva como '1q - video -tempos.csv'")
