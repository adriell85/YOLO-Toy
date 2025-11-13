import cv2
from ultralytics import YOLO
import numpy as np

def main():
    model = YOLO("yolo11n.pt")  # ou yolov8n.pt

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Erro ao abrir a webcam.")
        return

    CONF_THRES = 0.5

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]

        # cria versão borrada do frame
        blurred = cv2.GaussianBlur(frame, (31, 31), 0)

        # roda detecção
        results = model(frame, conf=CONF_THRES)
        r = results[0]

        # começamos com tudo borrado
        output = blurred.copy()

        for box in r.boxes:
            cls_id = int(box.cls[0])
            # no COCO, classe 0 = person
            if cls_id != 0:
                continue

            x1, y1, x2, y2 = box.xyxy[0].int().tolist()
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w-1, x2), min(h-1, y2)

            # substitui região borrada pela região original (nítida)
            output[y1:y2, x1:x2] = frame[y1:y2, x1:x2]

        cv2.imshow("Efeito: fundo borrado, pessoas nítidas", output)

        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
