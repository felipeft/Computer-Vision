import cv2
import numpy as np
import sys
import matplotlib.pyplot as plt

def aplicar_sepia(imagem_bgr):
    # Matriz de transformação para efeito sépia
    matriz = np.array([[0.272, 0.534, 0.131],
                       [0.349, 0.686, 0.168],
                       [0.393, 0.769, 0.189]])
    # Aplica a transformação e normaliza os valores
    imagem_sepia = cv2.transform(imagem_bgr, matriz)
    imagem_sepia = np.clip(imagem_sepia, 0, 255)
    return np.uint8(imagem_sepia)

def exibir_imagens(original, modificada, titulo_modificada="Imagem Sépia"):
    # Converte de BGR para RGB para exibição correta no matplotlib
    original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
    modificada_rgb = cv2.cvtColor(modificada, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.imshow(original_rgb)
    plt.title("Imagem Original")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.imshow(modificada_rgb)
    plt.title(titulo_modificada)
    plt.axis("off")

    plt.tight_layout()
    plt.show()

def main():
    if len(sys.argv) < 2:
        print("Uso: python sepia_filter.py caminho/para/imagem.jpg")
        sys.exit(1)

    caminho_imagem = sys.argv[1]
    imagem = cv2.imread(caminho_imagem)

    if imagem is None:
        print(f"Erro ao carregar a imagem: {caminho_imagem}")
        sys.exit(1)

    imagem_sepia = aplicar_sepia(imagem)
    cv2.imwrite("picapau_sepia.jpg", imagem_sepia)
    print("Imagem sépia salva como 'picapau_sepia.jpg'.")

    exibir_imagens(imagem, imagem_sepia)

if __name__ == "__main__":
    main()
