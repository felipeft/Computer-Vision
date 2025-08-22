import sys
import cv2
import numpy as np
from matplotlib import pyplot as plt

if len(sys.argv) < 2:
    print("Uso: python 2 - barcode.py barcode-code-128.png")
    sys.exit(1)

filename = sys.argv[1]
img = cv2.imread(filename)
if img is None:
    print("Erro ao carregar a imagem:", filename)
    sys.exit(1)

# Pré-processamento
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blur = cv2.GaussianBlur(gray, (3,3), 0)
edges = cv2.Canny(blur, 50, 150, apertureSize=3)

# Detecta linhas com Hough
lines = cv2.HoughLines(edges, 1, np.pi/180, 150)
output_img = img.copy()

if lines is not None:
    for r_theta in lines:
        rho, theta = r_theta[0]
        # Filtro para linhas verticais ou quase verticais
        if abs(np.rad2deg(theta) - 90) < 10:
            a = np.cos(theta)
            b = np.sin(theta)
            x0 = a * rho
            y0 = b * rho
            x1 = int(x0 + 1000 * (-b))
            y1 = int(y0 + 1000 * (a))
            x2 = int(x0 - 1000 * (-b))
            y2 = int(y0 - 1000 * (a))
            cv2.line(output_img, (x1, y1), (x2, y2), (0, 0, 255), 1)

# Mostra resultado
output_rgb = cv2.cvtColor(output_img, cv2.COLOR_BGR2RGB)
plt.figure(figsize=(8,4))
plt.imshow(output_rgb)
plt.title("Linhas verticais detectadas (CODE-128)")
plt.axis('off')
plt.show()

# Salvar imagem
cv2.imwrite("barcode_result.png", output_img)
print("Resultado salvo como 'barcode_result.png'")
