import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("best (2).pt")


def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # Top-Left
    rect[2] = pts[np.argmax(s)]  # Bottom-Right
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # Top-Right
    rect[3] = pts[np.argmax(diff)]  # Bottom-Left

    return rect


def polygon_to_4_points(polygon):
    cnt = polygon.astype(np.int32)
    peri = cv2.arcLength(cnt, True)
    corners = cv2.approxPolyDP(cnt, 0.02 * peri, True)
    if len(corners) != 4:
        print("Peringatan: Poligon tidak memiliki 4 titik, menggunakan fallback.")
        rect = cv2.minAreaRect(cnt)
        corners = cv2.boxPoints(rect)
        corners = np.int32(corners)

    pts = corners.reshape(4, 2)
    rect = order_points(pts)
    return rect


def detect_cards(image_path):
    results = model(image_path, conf=0.4)
    img = cv2.imread(image_path)
    if img is None:
        print(f"Failed to load image {image_path}.")
        return

    orig = img.copy()

    card_detected = False
    polygon_points = []
    for r in results:
        if r.masks is not None and len(r.masks) > 0:
            r.save("output/detected.jpg")
            for i, mask in enumerate(r.masks.xy):
                class_id = int(r.boxes.cls[i])
                class_name = model.names[class_id]
                conf = r.boxes.conf[i]
                print(f"Deteksi: {class_name} dengan kepercayaan {conf:.2f}")
                if class_name.lower() == "card":
                    polygon_points = mask.astype(np.float32)
                    card_detected = True

    if card_detected:
        (tl, tr, br, bl) = polygon_to_4_points(polygon_points)

        # save the detected card with lines drawn
        debug_img = orig.copy()
        cv2.line(debug_img, tuple(map(int, tl)), tuple(map(int, tr)), (0, 255, 0), 2)
        cv2.line(debug_img, tuple(map(int, tr)), tuple(map(int, br)), (0, 255, 0), 2)
        cv2.line(debug_img, tuple(map(int, br)), tuple(map(int, bl)), (0, 255, 0), 2)
        cv2.line(debug_img, tuple(map(int, bl)), tuple(map(int, tl)), (0, 255, 0), 2)
        cv2.imwrite("output/detected_card.jpg", debug_img)

        widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
        widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
        maxWidth = max(int(widthA), int(widthB))

        heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
        heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
        maxHeight = max(int(heightA), int(heightB))

        dst = np.array(
            [
                [0, 0],
                [maxWidth - 1, 0],
                [maxWidth - 1, maxHeight - 1],
                [0, maxHeight - 1],
            ],
            dtype="float32",
        )

        print("Meluruskan kartu miring...")
        M = cv2.getPerspectiveTransform(
            np.array([tl, tr, br, bl], dtype="float32"), dst
        )
        warped = cv2.warpPerspective(orig, M, (maxWidth, maxHeight))

        output_path = "output/warped.jpg"
        cv2.imwrite(output_path, warped)
    else:
        print("Tidak ada kartu yang terdeteksi.")


if __name__ == "__main__":
    detect_cards("images (2).jpeg")
