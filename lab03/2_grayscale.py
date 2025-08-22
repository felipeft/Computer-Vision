import cv2
import numpy as np
import matplotlib.pyplot as plt
import sys

def converter_para_cinza_custom(img_color):
    B, G, R = cv2.split(img_color)
    Y = 0.3 * R + 0.59 * G + 0.11 * B
    return np.uint8(Y)

def aplicar_laplaciano(imagem_cinza):
    kernel = np.array([[0, -1, 0],
                       [-1, 4, -1],
                       [0, -1, 0]])
    return cv2.filter2D(imagem_cinza, -1, kernel)

def mostrar_imagens(orig, cinza, filtrada):
    plt.figure(figsize=(15, 5))
    imagens = [cv2.cvtColor(orig, cv2.COLOR_BGR2RGB), cinza, filtrada]
    titulos = ['Original', 'Cinza (Fórmula)', 'Filtrada (Laplaciano)']
    
    for i in range(3):
        plt.subplot(1, 3, i+1)
        plt.imshow(imagens[i], cmap='gray' if i > 0 else None)
        plt.title(titulos[i])
        plt.axis('off')
    plt.tight_layout()
    plt.show()

def main():
    if len(sys.argv) < 2:
        print("Uso: python script.py caminho/para/imagem.jpg")
        sys.exit(1)

    caminho_imagem = sys.argv[1]
    imagem_colorida = cv2.imread(caminho_imagem)

    if imagem_colorida is None:
        print(f"Erro ao carregar a imagem: {caminho_imagem}")
        sys.exit(1)

    imagem_cinza = converter_para_cinza_custom(imagem_colorida)
    imagem_filtrada = aplicar_laplaciano(imagem_cinza)

    # Salva o resultado
    cv2.imwrite("picapau_result.jpg", imagem_filtrada)

    # Exibe as imagens
    mostrar_imagens(imagem_colorida, imagem_cinza, imagem_filtrada)

if __name__ == "__main__":
    main()
