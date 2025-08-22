"""
Este script aplica filtros em três imagens distintas, com o objetivo de reduzir ruídos e realçar informações 
relevantes, conforme solicitado na atividade.

1. Halftone (imagem1):
   - Filtro aplicado: Desfoque Gaussiano (domínio do espaço)
   - Justificativa: A imagem "halftone" apresenta um ruído visual semelhante a padrões repetitivos de pontos 
   (dithering). O filtro Gaussiano suaviza essas variações locais, reduzindo a granulação. Isso é 
   feito diretamente no domínio do espaço, pois estamos operando pixel a pixel com uma máscara suavizadora.

2. Pieces (imagem2):
   - Filtros aplicados: Filtro de Sobel + realce por ponderação (domínio do espaço)
   - Justificativa: A imagem "pieces" não tem ruído evidente, mas beneficia-se do realce de bordas 
   para destacar os contornos das peças. O filtro de Sobel calcula os gradientes em X e Y, o 
   que permite detectar bordas com precisão. A imagem é então combinada com o resultado das bordas 
   para obter realce. Todo o processamento é feito no domínio espacial.

3. Salt and Pepper (imagem3):
   - Filtro aplicado: Mediana (domínio do espaço)
   - Justificativa: Este tipo de ruído — caracterizado por pixels brancos e pretos isolados — é eficazmente 
   removido com o filtro de mediana. Esse filtro substitui cada pixel pela mediana de seus vizinhos, o que 
   elimina os valores extremos sem borrar as bordas da imagem. Também é um filtro espacial.

Observação: Nenhum filtro no domínio da frequência foi aplicado explicitamente neste código. No entanto, 
todos os filtros espaciais utilizados têm equivalentes ou efeitos análogos no domínio da frequência (por 
exemplo, o filtro Gaussiano atua como um passa-baixas).

Comparação geral:
- O filtro Gaussiano é ideal para ruídos leves e distribuições suaves.
- O filtro de mediana é eficaz contra ruído impulsivo (como sal e pimenta).
- O filtro de Sobel, embora não remova ruído, é excelente para realçar bordas e estruturas, agregando valor
à análise visual.

Essas escolhas foram feitas com base nas características de cada tipo de ruído ou objetivo visual da imagem.
"""



import cv2
import numpy as np
import matplotlib.pyplot as plt
import sys

def ler_imagem(caminho):
    # Abre a imagem em tons de cinza. Se falhar, interrompe o programa com erro.
    img = cv2.imread(caminho, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Não foi possível abrir a imagem: {caminho}")
    return img

def sobel_bordas(imagem, tamanho_kernel=7):
    # Detecta bordas com o filtro Sobel nas direções horizontal e vertical
    grad_x = cv2.Sobel(imagem, cv2.CV_64F, 1, 0, ksize=tamanho_kernel)
    grad_y = cv2.Sobel(imagem, cv2.CV_64F, 0, 1, ksize=tamanho_kernel)
    magnitude = cv2.magnitude(grad_x, grad_y)
    return cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)

def desfoque_gaussiano(imagem, tamanho=(13, 13)):
    # Aplica um desfoque Gaussiano para suavização
    return cv2.GaussianBlur(imagem, tamanho, 0)

def desfoque_mediana(imagem, tamanho=5):
    # Usa filtro de mediana para remover ruído do tipo sal e pimenta
    return cv2.medianBlur(imagem, tamanho)

def realce_com_borda(imagem_base, bordas, peso=0.15):
    # Realça os contornos detectados sobre a imagem original
    bordas_uint8 = np.uint8(bordas)
    return cv2.addWeighted(imagem_base, 1.0, bordas_uint8, peso, 0)

def salvar(imagem, nome_arquivo):
    # Salva a imagem no arquivo especificado
    cv2.imwrite(nome_arquivo, imagem)

def mostrar(imagens, titulos):
    # Exibe as imagens lado a lado com títulos
    plt.figure(figsize=(18, 6))
    for idx, (img, titulo) in enumerate(zip(imagens, titulos), 1):
        plt.subplot(1, len(imagens), idx)
        plt.imshow(img, cmap='gray')
        plt.title(titulo)
        plt.axis('off')
    plt.tight_layout()
    plt.show()

def executar_pipeline(caminho1, caminho2, caminho3):
    # Executa o fluxo de processamento com os caminhos fornecidos
    imagem1 = ler_imagem(caminho1)
    imagem2 = ler_imagem(caminho2)
    imagem3 = ler_imagem(caminho3)

    imagem1_suave = desfoque_gaussiano(imagem1)
    imagem2_borda = sobel_bordas(imagem2)
    imagem2_realcada = realce_com_borda(imagem2, imagem2_borda)
    imagem3_filtrada = desfoque_mediana(imagem3)

    salvar(imagem1_suave, 'halftone_result.png')
    salvar(imagem2_realcada, 'pieces_result.png')
    salvar(imagem3_filtrada, 'salt_noise_result.png')

    mostrar(
        [imagem1_suave, imagem3_filtrada, imagem2_realcada],
        ["Halftone com Gaussiano", "Ruído Removido", "Peças com Bordas"]
    )

if __name__ == "__main__":
    if len(sys.argv) != 4:
        print("Uso: python 1_filters.py <halftone.png> <pieces.png> <salt_noise.png>")
        sys.exit(1)

    caminho1, caminho2, caminho3 = sys.argv[1], sys.argv[2], sys.argv[3]
    executar_pipeline(caminho1, caminho2, caminho3)
