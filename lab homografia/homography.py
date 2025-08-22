import cv2
import numpy as np

def process_image(path, scale=0.05):
    img = cv2.imread(path)
    h, w = img.shape[:2]
    img = cv2.resize(img, (int(w * scale), int(h * scale)))
    return img

def get_homography(img1, img2):
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)
    
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    bf = cv2.BFMatcher()
    matches = bf.knnMatch(des1, des2, k=2)

    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:
            good.append([m])

    if len(good) < 4:
        raise ValueError("Poucos pontos correspondentes.")

    pts1 = np.float32([kp1[m[0].queryIdx].pt for m in good]).reshape(-1, 1, 2)
    pts2 = np.float32([kp2[m[0].trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H, _ = cv2.findHomography(pts1, pts2, cv2.RANSAC)
    return H

def stitch_images(img1, img2, H):
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    corners_img1 = np.float32([[0,0], [0,h1], [w1,h1], [w1,0]]).reshape(-1,1,2)
    transformed_corners = cv2.perspectiveTransform(corners_img1, H)
    
    all_corners = np.concatenate((transformed_corners, np.float32([[0,0], [0,h2], [w2,h2], [w2,0]]).reshape(-1,1,2)))
    [xmin, ymin] = np.int32(all_corners.min(axis=0).ravel() - 0.5)
    [xmax, ymax] = np.int32(all_corners.max(axis=0).ravel() + 0.5)

    translation = [-xmin, -ymin]
    trans_mat = np.array([[1, 0, translation[0]], [0, 1, translation[1]], [0, 0, 1]], dtype=np.float32)
    
    output_size = (xmax - xmin, ymax - ymin)
    img1_warped = cv2.warpPerspective(img1, trans_mat @ H, output_size)
    
    output_image = img1_warped.copy()
    output_image[translation[1]:h2+translation[1], translation[0]:w2+translation[0]] = img2

    # Fusão simples
    mask = (img1_warped > 0).astype(np.uint8)
    output_image = np.where(mask, img1_warped, output_image)

    return output_image

# Carrega as imagens com escala reduzida para visualização melhor
img1 = process_image("images/1.png", scale=0.3)
img2 = process_image("images/2.png", scale=0.3)
img3 = process_image("images/3.png", scale=0.3)

# Monta panorama img1 + img2
H1 = get_homography(img1, img2)
panorama_1_2 = stitch_images(img1, img2, H1)

# Monta panorama com img3
H2 = get_homography(img3, panorama_1_2)
final_panorama = stitch_images(img3, panorama_1_2, H2)

# Mostra imagem final
cv2.imshow("Panorama Final", final_panorama)
cv2.waitKey(0)
cv2.destroyAllWindows()
