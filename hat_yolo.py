import cv2
import numpy as np
from ultralytics import YOLO

# conexões de pose (não é essencial pro chapéu, só se quiser desenhar o esqueleto)
POSE_CONNECTIONS = [
    (5, 7), (7, 9),     # braço esquerdo
    (6, 8), (8, 10),    # braço direito
    (11, 13), (13, 15), # perna esquerda
    (12, 14), (14, 16), # perna direita
    (5, 6),             # ombros
    (11, 12),           # quadril
    (5, 11), (6, 12)    # tronco
]

# FATOR DE ESCALA DO CHAPÉU (aumente/diminua à vontade)
HAT_SCALE = 2.3   # antes era ~1.4
HAT_Y_OFFSET = 0.6  # controla o quanto ele sobe acima do nariz (antes 0.9)

def overlay_image_alpha(bg, fg, x, y):
    """
    Sobrepõe fg (RGBA) em bg (BGR) na posição (x,y) usando o canal alpha.
    bg é modificado in-place.
    """
    h_bg, w_bg = bg.shape[:2]
    h_fg, w_fg = fg.shape[:2]

    if x >= w_bg or y >= h_bg or x + w_fg <= 0 or y + h_fg <= 0:
        return

    x1_fg = max(0, -x)
    y1_fg = max(0, -y)
    x2_fg = min(w_fg, w_bg - x)
    y2_fg = min(h_fg, h_bg - y)

    x1_bg = max(0, x)
    y1_bg = max(0, y)
    x2_bg = x1_bg + (x2_fg - x1_fg)
    y2_bg = y1_bg + (y2_fg - y1_fg)

    fg_crop = fg[y1_fg:y2_fg, x1_fg:x2_fg]
    bg_crop = bg[y1_bg:y2_bg, x1_bg:x2_bg]

    fg_rgb = fg_crop[..., :3]
    alpha = fg_crop[..., 3:] / 255.0

    bg_crop[:] = (alpha * fg_rgb + (1 - alpha) * bg_crop).astype(np.uint8)


def main():
    model = YOLO("yolo11n-pose.pt")

    hat_rgba = cv2.imread("hat.png", cv2.IMREAD_UNCHANGED)
    if hat_rgba is None or hat_rgba.shape[2] != 4:
        print("Erro ao carregar hat.png (precisa ser PNG com transparência e 4 canais).")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Erro ao abrir a webcam.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        output = frame.copy()

        results = model(frame)

        for r in results:
            if r.keypoints is None:
                continue

            kps = r.keypoints.xy.cpu().numpy()

            for person_kps in kps:
                nose = person_kps[0]
                left_ear = person_kps[3]
                right_ear = person_kps[4]

                nx, ny = int(nose[0]), int(nose[1])
                lx, ly = int(left_ear[0]), int(left_ear[1])
                rx, ry = int(right_ear[0]), int(right_ear[1])

                if (lx > 0 and rx > 0):
                    head_width = int(np.hypot(rx - lx, ry - ly))
                else:
                    head_width = int(w * 0.2)

                # AQUI: chapéu bem maior
                hat_w = int(head_width * HAT_SCALE)
                if hat_w <= 0:
                    continue

                aspect = hat_rgba.shape[0] / hat_rgba.shape[1]
                hat_h = int(hat_w * aspect)
                if hat_h <= 0:
                    continue

                hat_resized = cv2.resize(hat_rgba, (hat_w, hat_h), interpolation=cv2.INTER_AREA)

                # posição do chapéu (um pouco mais acima com HAT_Y_OFFSET)
                hat_x = nx - hat_w // 2
                hat_y = int(ny - hat_h * HAT_Y_OFFSET)

                overlay_image_alpha(output, hat_resized, hat_x, hat_y)

        cv2.imshow("YOLO Pose + Chapéu de Natal", output)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
