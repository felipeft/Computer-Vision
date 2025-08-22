import sys
import cv2
import numpy as np

filename = sys.argv[1]
img = cv2.imread(filename)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

#Máscara para Gamora (verde)
lower_green = np.array([40, 50, 50])
upper_green = np.array([80, 255, 255])
mask_gamora = cv2.inRange(hsv, lower_green, upper_green)

#Máscara para Nebula (azul claro)
lower_blue = np.array([100, 70, 70])
upper_blue = np.array([120, 255, 255])
mask_nebula = cv2.inRange(hsv, lower_blue, upper_blue)

#Copia da imagem para alterar
result = img.copy()

#Nova cor Gamora
new_color_gamora = np.array([200, 160, 255])  
result[mask_gamora > 0] = new_color_gamora

# Nova cor Nebula
new_color_nebula = np.array([255, 220, 180])  
result[mask_nebula > 0] = new_color_nebula

#Redimensionando
height, width = img.shape[:2]
new_width = int(width * 0.5)
new_height = int(height * 0.5)
dim = (new_width, new_height)

img_resized = cv2.resize(img, dim, interpolation=cv2.INTER_AREA)
result_resized = cv2.resize(result, dim, interpolation=cv2.INTER_AREA)

#Show images
cv2.imshow('Original', img_resized)
cv2.imshow('Alterado', result_resized)

# Espera a tecla e fecha janelas
cv2.waitKey(0)
cv2.destroyAllWindows()
