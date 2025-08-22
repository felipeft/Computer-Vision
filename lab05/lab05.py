import cv2
import numpy as np
import sys
import matplotlib.pyplot as plt

# Função utilitária para esperar por uma tecla (do cv_utils.py)
def waitKey(window_name, key):
    while cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) >= 1:
        keyCode = cv2.waitKey(1000) & 0xFF
        if (keyCode == key):
            cv2.destroyAllWindows()
            break

# Função para realizar o stitching (costura) de imagens
def stitch_images(img1, img2, descriptor_type="sift"):
    # Converter imagens para escala de cinza
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    detector = None
    bf = None
    good_matches = []

    if descriptor_type == "sift":
        # Iniciar detector SIFT
        detector = cv2.xfeatures2d.SIFT_create()
        # BFMatcher com parâmetros padrão
        bf = cv2.BFMatcher()

    elif descriptor_type == "orb":
        # Iniciar detector ORB
        detector = cv2.ORB_create(nfeatures=5000) # Ajuste aqui, por exemplo, 5000 features
        # BFMatcher com NORM_HAMMING para ORB (pois é um descritor binário)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING)

    elif descriptor_type == "surf":
        # Iniciar detector SURF (requer opencv-contrib-python)
        detector = cv2.xfeatures2d.SURF_create()
        # BFMatcher com parâmetros padrão
        bf = cv2.BFMatcher()

    elif descriptor_type == "kaze":
        # Iniciar detector KAZE
        detector = cv2.KAZE_create()
        # BFMatcher com parâmetros padrão
        bf = cv2.BFMatcher()

    elif descriptor_type == "akaze":
        # Iniciar detector AKAZE
        detector = cv2.AKAZE_create()
        # BFMatcher com parâmetros padrão
        bf = cv2.BFMatcher()

    elif descriptor_type == "brisk":
        # Iniciar detector BRISK
        detector = cv2.BRISK_create()
        # BFMatcher com NORM_HAMMING para BRISK (pois é um descritor binário)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING)

    else:
        print(f"Descritor {descriptor_type} não suportado para stitching neste exemplo.")
        return None

    # Encontrar keypoints e descritores
    kp1, des1 = detector.detectAndCompute(gray1, None)
    kp2, des2 = detector.detectAndCompute(gray2, None)

    # Verificar se os descritores são válidos antes de tentar fazer a correspondência
    if des1 is None or des2 is None or len(kp1) < 2 or len(kp2) < 2: # Min 2 keypoints for KNN match
        print(f"Não foram encontrados descritores suficientes com {descriptor_type.upper()}.")
        return None

    # Fazer a correspondência dos descritores e aplicar teste de razão
    try:
        matches = bf.knnMatch(des1, des2, k=2)
        for m, n in matches:
            if m.distance < 0.75 * n.distance: # Tente ajustar este valor (e.g., 0.7 para ORB/BRISK se ainda tiver problemas)
                good_matches.append(m)
    except Exception as e:
        print(f"Erro ao fazer correspondência com {descriptor_type.upper()}: {e}")
        return None

    # Opcional: imprimir o número de matches bons para depuração
    print(f"{descriptor_type.upper()}: {len(good_matches)} matches bons encontrados.")

    # Desenhar os matches (opcional, para visualização)
    if len(good_matches) > 0: # Desenhar matches apenas se houver algum
        img_matches = cv2.drawMatches(img1, kp1, img2, kp2, good_matches, None, flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        plt.figure(figsize=(15, 7))
        plt.imshow(cv2.cvtColor(img_matches, cv2.COLOR_BGR2RGB))
        plt.title(f"Matches com {descriptor_type.upper()}")
        plt.show()


    # É necessário um mínimo de 4 correspondências para estimar a homografia
    if len(good_matches) > 4:
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        # Encontrar a matriz de homografia
        M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0) # Ajuste o limiar do RANSAC se necessário (e.g., 10.0)

        # Se a homografia não puder ser calculada
        if M is None:
            print(f"Não foi possível estimar a homografia com {descriptor_type.upper()}.")
            return None

        # Aplicar a homografia para transformar a primeira imagem
        # O tamanho do panorama deve ser grande o suficiente para conter ambas as imagens
        # Calcula as dimensões da imagem de saída
        h1, w1, _ = img1.shape
        h2, w2, _ = img2.shape

        # Transforma os cantos da imagem 1 para o sistema de coordenadas da imagem 2
        corners = np.float32([[0, 0], [0, h1 - 1], [w1 - 1, h1 - 1], [w1 - 1, 0]]).reshape(-1, 1, 2)
        transformed_corners = cv2.perspectiveTransform(corners, M)

        # Encontra as coordenadas mínimas e máximas para a nova imagem
        min_x = int(min(transformed_corners[:, 0, 0].min(), 0))
        max_x = int(max(transformed_corners[:, 0, 0].max(), w2))
        min_y = int(min(transformed_corners[:, 0, 1].min(), 0))
        max_y = int(max(transformed_corners[:, 0, 1].max(), h2))

        # Calcula o deslocamento para garantir que todas as imagens fiquem no quadrante positivo
        translation_x = -min_x
        translation_y = -min_y

        # Cria a matriz de transformação para incluir o deslocamento
        H_translation = np.array([[1, 0, translation_x],
                                  [0, 1, translation_y],
                                  [0, 0, 1]])

        # Concatena a homografia com a translação
        H_combined = H_translation @ M

        # Cria uma imagem de saída com as novas dimensões
        output_width = max_x - min_x
        output_height = max_y - min_y
        result = np.zeros((output_height, output_width, 3), dtype=np.uint8)

        # Cola a segunda imagem na imagem de saída
        result[translation_y : translation_y + h2, translation_x : translation_x + w2] = img2

        # Warp perspective da primeira imagem para a imagem de saída
        warped_img1 = cv2.warpPerspective(img1, H_combined, (output_width, output_height))

        # Combina as duas imagens (onde a imagem transformada não é preta, ela é sobreposta)
        # Criar uma máscara para a parte transformada da imagem 1
        mask_warped = warped_img1.sum(axis=2) > 0

        # Combinar as imagens, onde a imagem original (img2) é prioritária e a imagem 1 preenche os buracos
        result[mask_warped] = warped_img1[mask_warped]


        return result

    else:
        print(f"Não há correspondências suficientes para criar o panorama com {descriptor_type.upper()}.")
        return None

# --- Main part of the script ---
if __name__ == "__main__":
    # Carregar as duas imagens fornecidas
    try:
        # Caminho para as imagens foi ajustado para 'imagens/machu_picchu1.jpg' e 'imagens/machu_picchu2.jpg'
        # Certifique-se de que as imagens estão neste diretório ou ajuste o caminho
        img1 = cv2.imread('imagens/1.png')
        img2 = cv2.imread('imagens/2.png')

        if img1 is None:
            raise FileNotFoundError("Não foi possível carregar machu_picchu1.jpg. Verifique o caminho do arquivo.")
        if img2 is None:
            raise FileNotFoundError("Não foi possível carregar machu_picchu2.jpg. Verifique o caminho do arquivo.")

    except FileNotFoundError as e:
        print(e)
        sys.exit(1)

    descriptors_to_test = ["sift", "orb", "surf", "kaze", "akaze", "brisk"]

    for desc_type in descriptors_to_test:
        print(f"\nIniciando stitching com {desc_type.upper()}...")
        panorama = stitch_images(img1, img2, descriptor_type=desc_type)
        if panorama is not None:
            cv2.imshow(f"Panorama {desc_type.upper()}", panorama)
            waitKey(f"Panorama {desc_type.upper()}", 27) # Espera pela tecla ESC
            output_filename = f"panorama_{desc_type}.jpg"
            cv2.imwrite(output_filename, panorama)
            print(f"Panorama {desc_type.upper()} salvo como {output_filename}")
        else:
            print(f"Não foi possível gerar panorama com {desc_type.upper()}.")

    cv2.destroyAllWindows()
    print("\nProcesso concluído.")