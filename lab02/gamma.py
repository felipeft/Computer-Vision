import sys
import cv2
import numpy as np

from cv_utils import waitKey

def gamma_correction_channel(channel, gamma, c=1.0):
    return np.clip(255 * (c * (channel / 255.0) ** (1.0 / gamma)), 0, 255).astype('uint8')

#Carrega a imagem
filename = sys.argv[1]
im = cv2.imread(filename)

#Separa canais BGR
b, g, r = cv2.split(im)

#Aplica gamma diferente em cada canal
#Para puxar amarelo: aumenta vermelho e verde, reduz azul
r_gamma = gamma_correction_channel(r, gamma=0.6)  # mais forte no vermelho
g_gamma = gamma_correction_channel(g, gamma=0.7)  # mais forte no verde
b_gamma = gamma_correction_channel(b, gamma=1.8)  # reduz azul

# Une os canais alterados
im_gamma = cv2.merge([b_gamma, g_gamma, r_gamma])


cv2.namedWindow('Original', cv2.WINDOW_NORMAL)
cv2.namedWindow('Amarelada', cv2.WINDOW_NORMAL)

cv2.imshow('Original', im)
cv2.imshow('Amarelada', im_gamma)

waitKey('Amarelada', 27)  # 27 = ESC para fechar
