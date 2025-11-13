import cv2
from ultralytics import YOLO

def main():
    # Escolha do modelo: yolo11n.pt, yolo11s.pt, yolov8n.pt, etc.
    model = YOLO("yolo11n.pt")  # baixa automaticamente na primeira vez

    # Abre webcam padrão (0). Se tiver mais câmeras, teste 1, 2...
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Erro ao abrir a webcam.")
        return

    # Opções:
    CONF_THRES = 0.4

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Falha ao capturar frame.")
            break

        # Executa YOLO no frame (BGR)
        results = model(frame, conf=CONF_THRES)

        # results é uma lista (1 por imagem); pegamos o primeiro
        r = results[0]

        # Vamos desenhar no próprio frame
        annotated = frame.copy()

        names = model.names  # dicionário id->classe

        for box in r.boxes:
            # coordenadas da bounding box
            x1, y1, x2, y2 = box.xyxy[0].int().tolist()
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])

            label = f"{names[cls_id]} {conf:.2f}"

            # retângulo e texto
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                annotated,
                label,
                (x1, max(0, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

        cv2.imshow("YOLO11 - Detecção em tempo real", annotated)

        # tecla ESC para sair
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
