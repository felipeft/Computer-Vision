import sys
import time
import cv2
import numpy as np
import os

# Verifica argumento da imagem
if len(sys.argv) < 2:
    print("Uso: python 2q_imagem.py caminho/para/imagem.jpg")
    sys.exit(1)

imagem_path = sys.argv[1]
imagem_original = cv2.imread(imagem_path)

if imagem_original is None:
    print("Erro ao carregar a imagem:", imagem_path)
    sys.exit(1)

# Carrega os modelos HaarCascade
path_modelos = "./models/"
modelo_rosto = os.path.join(path_modelos, "haarcascade_frontalface_default.xml")
modelo_olhos = os.path.join(path_modelos, "haarcascade_eye.xml")
modelo_boca = os.path.join(path_modelos, "haarcascade_mcs_mouth.xml")

detector_rosto = cv2.CascadeClassifier(modelo_rosto)
detector_olhos = cv2.CascadeClassifier(modelo_olhos)
detector_boca = cv2.CascadeClassifier(modelo_boca)

# Verifica carregamento dos modelos
if detector_rosto.empty() or detector_olhos.empty() or detector_boca.empty():
    print("Erro: algum dos classificadores não foi carregado corretamente.")
    sys.exit(1)

# Resoluções para testar
resolucoes = [
    (640, 480),
    (320, 240),
    (160, 120),
    (1280, 720)
]

# Pasta de saída
output_dir = "saidas"
os.makedirs(output_dir, exist_ok=True)

# Base do nome do arquivo
nome_base = os.path.splitext(os.path.basename(imagem_path))[0]

tempos_execucao = []

# Loop de resoluções
for (w, h) in resolucoes:
    img_resized = cv2.resize(imagem_original, (w, h))
    img_gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)

    inicio = time.time()
    rostos = detector_rosto.detectMultiScale(img_gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))

    for (x, y, rw, rh) in rostos:
        cv2.rectangle(img_resized, (x, y), (x + rw, y + rh), (0, 0, 255), 2)  # Rosto vermelho

        roi_gray = img_gray[y:y+rh, x:x+rw]
        roi_color = img_resized[y:y+rh, x:x+rw]

        # Olhos
        olhos = detector_olhos.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=8)
        for idx, (ex, ey, ew, eh) in enumerate(olhos):
            cor = (255, 0, 0) if idx == 0 else (0, 255, 0)  # Azul: olho esquerdo, Verde: olho direito
            cv2.rectangle(roi_color, (ex, ey), (ex+ew, ey+eh), cor, 2)

        # Boca
        boca_regiao = roi_gray[int(rh/2):, :]
        bocas = detector_boca.detectMultiScale(boca_regiao, scaleFactor=1.1, minNeighbors=20)
        for (mx, my, mw, mh) in bocas:
            my_adjusted = my + int(rh/2)
            cv2.rectangle(roi_color, (mx, my_adjusted), (mx+mw, my_adjusted+mh), (0, 255, 255), 2)
            break  # só uma boca

    tempo = (time.time() - inicio) * 1000  # em ms
    tempos_execucao.append((w, h, tempo))

    saida_path = os.path.join(output_dir, f"{nome_base}_{w}x{h}_completo.jpg")
    cv2.imwrite(saida_path, img_resized)
    print(f"Resolução: {w}x{h} | Tempo: {tempo:.2f} ms | Salvo: {saida_path}")

# Salvar CSV com resultados
csv_path = os.path.join(output_dir, "2q_imagem_tempos.csv")
with open(csv_path, "w") as f:
    f.write("Resolução,Tempo (ms)\n")
    for w, h, t in tempos_execucao:
        f.write(f"{w}x{h},{t:.2f}\n")

print(f"\nTabela salva como '{csv_path}'")
