import sys
import cv2
import numpy as np
from matplotlib import pyplot as plt

if len(sys.argv) < 2:
    print("Uso: python detecta_placas.py placas-transito.jpg")
    sys.exit(1)

# 1) Carrega imagem e pré-processa
filename = sys.argv[1]
img = cv2.imread(filename)
if img is None:
    print("Não conseguiu carregar:", filename)
    sys.exit(1)

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (5,5), 0)
edges = cv2.Canny(blur, 100, 200)

# 2) Detecta círculos
circles = cv2.HoughCircles(blur, cv2.HOUGH_GRADIENT,
                           dp=1.2, minDist=60,
                           param1=100, param2=55,
                           minRadius=30, maxRadius=90)
   
# prepara as três imagens de saída (fundo preto)
h, w = img.shape[:2]
out_circ = np.zeros_like(img)
out_quad = np.zeros_like(img)
out_oct  = np.zeros_like(img)

# 3) Desenha círculos em out_circ
if circles is not None:
    circles = np.uint16(np.around(circles))
    for (x, y, r) in circles[0]:
        cv2.circle(out_circ, (x,y), r, (0,255,0), 2)
        cv2.circle(out_circ, (x,y), 2, (255,0,0), 3)

# 4) Detecta polígonos para quad/oct
cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
for cnt in cnts:
    peri = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
    if cv2.contourArea(cnt) < 1000:
        continue  # ignora contornos muito pequenos
    if len(approx) == 4:
        # quadrilátero (inclui losango)
        cv2.drawContours(out_quad, [approx], -1, (0,255,255), 3)
    elif len(approx) == 8:
        # octógono ("PARE")
        cv2.drawContours(out_oct, [approx], -1, (0,128,255), 3)

# 5) Salva os três resultados
cv2.imwrite("placas_circulares.png",   out_circ)
cv2.imwrite("placas_quadrangulares.png", out_quad)
cv2.imwrite("placas_octogonais.png",   out_oct)
print("Salvo: placas_circulares.png, placas_quadrangulares.png, placas_octogonais.png")

# 6) Exibe cada um
for title, im in [
    ("Circulares",   out_circ),
    ("Quadrangulares", out_quad),
    ("Octogonais",   out_oct)
]:
    im_rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(6,4))
    plt.imshow(im_rgb)
    plt.title(f"Placas {title}")
    plt.axis('off')
plt.show()
