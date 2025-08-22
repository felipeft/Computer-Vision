import sys
import time
import cv2
import numpy as np
import os

# Verifica se a imagem foi passada como argumento
if len(sys.argv) < 2:
    print("Uso: python 1q_imagem.py caminho/para/imagem.jpg")
    sys.exit(1)

# Caminho da imagem e nome base
imagem_path = sys.argv[1]
imagem_original = cv2.imread(imagem_path)

if imagem_original is None:
    print("Erro ao carregar a imagem:", imagem_path)
    sys.exit(1)

# Converte para cinza uma vez (será redimensionada depois)
imagem_original_gray = cv2.cvtColor(imagem_original, cv2.COLOR_BGR2GRAY)

# Carrega o modelo HaarCascade
model_path = "./models/haarcascade_frontalface_default.xml"
detector = cv2.CascadeClassifier(model_path)

if detector.empty():
    print("Erro ao carregar o classificador HaarCascade.")
    sys.exit(1)

# Lista de resoluções para teste
resolucoes = [
    (640, 480),
    (320, 240),
    (160, 120),
    (1280, 720)
]

tempos_execucao = []

# Cria pasta de saída
output_dir = "saidas"
os.makedirs(output_dir, exist_ok=True)

# Loop por resolução
for (w, h) in resolucoes:
    # Redimensiona imagem original
    img_resized = cv2.resize(imagem_original, (w, h))
    img_gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)

    # Cronometrar
    inicio = time.time()
    rostos = detector.detectMultiScale(img_gray, scaleFactor=1.15, minNeighbors=5, minSize=(50, 50))
    tempo = (time.time() - inicio) * 1000  # ms

    # Desenhar retângulos
    for (x, y, rw, rh) in rostos:
        cv2.rectangle(img_resized, (x, y), (x + rw, y + rh), (0, 0, 255), 2)

    # Salvar imagem de saída com rostos detectados
    nome_base = os.path.splitext(os.path.basename(imagem_path))[0]
    saida_path = os.path.join(output_dir, f"{nome_base}_{w}x{h}.jpg")
    cv2.imwrite(saida_path, img_resized)

    # Armazena tempo
    tempos_execucao.append((w, h, tempo))
    print(f"Resolução: {w}x{h} | Rostos detectados: {len(rostos)} | Tempo: {tempo:.2f} ms")

# Salvar CSV
csv_path = os.path.join(output_dir, "1q_imagem_tempos.csv")
with open(csv_path, "w") as f:
    f.write("Resolução,Tempo (ms)\n")
    for w, h, t in tempos_execucao:
        f.write(f"{w}x{h},{t:.2f}\n")

print(f"\nTabela salva como '{csv_path}'")
