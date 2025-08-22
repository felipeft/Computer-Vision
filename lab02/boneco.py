import cv2
import numpy as np

def crop_black_object(img):
    mask = img < 255
    coords = np.argwhere(mask)
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    cropped = img[y0:y1, x0:x1]
    return cropped

def rotate_image_keep_size(img, angle):
    h, w = img.shape
    center = (w // 2, h // 2)
    rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(img, rot_mat, (w, h), borderValue=255)
    return rotated

# Lê as imagens
circle = cv2.imread('imagens/circle.jpg', cv2.IMREAD_GRAYSCALE)
line = cv2.imread('imagens/line.jpg', cv2.IMREAD_GRAYSCALE)

if circle is None or line is None:
    print("Erro ao carregar as imagens.")
    exit()

# Recorta
circle_cropped = crop_black_object(circle)
line_cropped = crop_black_object(line)

# Canvas branco 300x300
canvas = np.ones((300, 300), dtype='uint8') * 255
canvas_center = (canvas.shape[1] // 2, canvas.shape[0] // 2)

# === Cabeça ===
h_circle, w_circle = circle_cropped.shape

# === Corpo ===
line_rotated = cv2.rotate(line_cropped, cv2.ROTATE_90_CLOCKWISE)
h_line_rot, w_line_rot = line_rotated.shape

# === Braços ===
arm_length = int(h_line_rot * 0.85)
line_arm = crop_black_object(line_cropped)
h_line_arm, w_line_arm = line_arm.shape
arm_resized = cv2.resize(line_arm, (arm_length, h_line_arm), interpolation=cv2.INTER_AREA)

arm_left = rotate_image_keep_size(arm_resized, 40)
arm_right = rotate_image_keep_size(arm_resized, -40)

arm_left = crop_black_object(arm_left)
arm_right = crop_black_object(arm_right)

h_arm_left, w_arm_left = arm_left.shape
h_arm_right, w_arm_right = arm_right.shape

# === Pernas ===
leg_length = arm_length * 2
leg_resized = cv2.resize(line_arm, (leg_length, h_line_arm), interpolation=cv2.INTER_AREA)

leg_left = rotate_image_keep_size(leg_resized, 45)
leg_right = rotate_image_keep_size(leg_resized, -45)

leg_left = crop_black_object(leg_left)
leg_right = crop_black_object(leg_right)

h_leg_left, w_leg_left = leg_left.shape
h_leg_right, w_leg_right = leg_right.shape

# === Calcular altura total do boneco ===
boneco_height = h_circle + h_line_rot + max(h_leg_left, h_leg_right)

# === Centraliza verticalmente ===
y_top = canvas.shape[0] // 2 - boneco_height // 2  # topo da cabeça

# === Posiciona cabeça ===
x_head = canvas_center[0] - w_circle // 2
y_head = y_top
canvas[y_head:y_head + h_circle, x_head:x_head + w_circle] = circle_cropped

# === Corpo ===
x_body = canvas_center[0] - w_line_rot // 2
y_body = y_head + h_circle
canvas[y_body:y_body + h_line_rot, x_body:x_body + w_line_rot] = line_rotated

# === Braços ===
y_arm = y_body + int(h_line_rot * 0.25)
x_arm_left = x_body - w_arm_left + 2
x_arm_right = x_body + w_line_rot - 2
canvas[y_arm:y_arm + h_arm_left, x_arm_left:x_arm_left + w_arm_left] = arm_left
canvas[y_arm:y_arm + h_arm_right, x_arm_right:x_arm_right + w_arm_right] = arm_right

# === Pernas ===
y_leg = y_body + h_line_rot
x_leg_left = canvas_center[0] - w_leg_left // 2 - 10
x_leg_right = canvas_center[0] - w_leg_right // 2 + 10
canvas[y_leg:y_leg + h_leg_left, x_leg_left:x_leg_left + w_leg_left] = leg_left
canvas[y_leg:y_leg + h_leg_right, x_leg_right:x_leg_right + w_leg_right] = leg_right

# Mostrar
cv2.imshow('Boneco Palito Centralizado', canvas)
cv2.waitKey(0)
cv2.destroyAllWindows()
