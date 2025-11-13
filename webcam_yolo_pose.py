import cv2
from ultralytics import YOLO
import numpy as np

# Mapeamento padrão COCO (17 keypoints) – apenas para desenhar esqueletos simples
# índices dos pares de pontos que ligaremos com linhas
POSE_CONNECTIONS = [
    (5, 7), (7, 9),     # braço esquerdo
    (6, 8), (8, 10),    # braço direito
    (11, 13), (13, 15), # perna esquerda
    (12, 14), (14, 16), # perna direita
    (5, 6),             # ombros
    (11, 12),           # quadril
    (5, 11), (6, 12)    # tronco
]

def main():
    model = YOLO("yolo11n-pose.pt")  # ou yolov8n-pose.pt

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Erro ao abrir a webcam.")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = model(frame)

        annotated = frame.copy()

        for r in results:
            if r.keypoints is None:
                continue

            # r.keypoints.xy: [num_pessoas, num_keypoints, 2]
            kps = r.keypoints.xy.cpu().numpy()

            for person_kps in kps:
                # desenha pontos
                for x, y in person_kps:
                    cv2.circle(
                        annotated,
                        (int(x), int(y)),
                        3,
                        (0, 0, 255),
                        -1
                    )

                # desenha conexões (esqueleto simples)
                for i, j in POSE_CONNECTIONS:
                    x1, y1 = person_kps[i]
                    x2, y2 = person_kps[j]
                    cv2.line(
                        annotated,
                        (int(x1), int(y1)),
                        (int(x2), int(y2)),
                        (255, 0, 0),
                        2
                    )

        cv2.imshow("YOLO11 - Pose em tempo real", annotated)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
