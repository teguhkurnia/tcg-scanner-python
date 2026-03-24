import os

import cv2
import numpy as np

CONFIG = {
    "MIN_CARD_AREA": 1000,
    "ASPECT_RATIO_MIN": 0.55,
    "ASPECT_RATIO_MAX": 0.99,
    "BLUR_KERNEL_SIZE": 5,
    "CANNY_LOW_THRESHOLD": 50,
    "CANNY_HIGH_THRESHOLD": 150,
}


def is_centered(contour, image_shape):
    x, y, w, h = cv2.boundingRect(contour)
    center_x = x + w / 2
    center_y = y + h / 2
    img_center_x = image_shape[1] / 2
    img_center_y = image_shape[0] / 2
    return (
        abs(center_x - img_center_x) < image_shape[1] * 0.1
        and abs(center_y - img_center_y) < image_shape[0] * 0.1
    )


def preprocess_image(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(
        gray, (CONFIG["BLUR_KERNEL_SIZE"], CONFIG["BLUR_KERNEL_SIZE"]), 0
    )

    edges = cv2.Canny(
        blurred, CONFIG["CANNY_LOW_THRESHOLD"], CONFIG["CANNY_HIGH_THRESHOLD"]
    )

    kernel = np.ones((3, 3), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=1)
    return edges


def find_card_contours(edges):
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    card_contours = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < CONFIG["MIN_CARD_AREA"]:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = w / float(h)
        if CONFIG["ASPECT_RATIO_MIN"] < aspect_ratio < CONFIG["ASPECT_RATIO_MAX"]:
            if is_centered(contour, edges.shape):
                card_contours.append(contour)

    return [max(contours, key=cv2.contourArea)] if card_contours else []


def order_points(contours):
    rect = np.zeros((4, 2), dtype="float32")
    pts = contours.reshape(4, 2).astype("float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect


def warp_card(image, contour):
    rect = order_points(contour)
    (tl, tr, br, bl) = rect
    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxWidth = max(int(widthA), int(widthB))
    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxHeight = max(int(heightA), int(heightB))
    dst = np.array(
        [[0, 0], [maxWidth - 1, 0], [maxWidth - 1, maxHeight - 1], [0, maxHeight - 1]],
        dtype="float32",
    )
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (maxWidth, maxHeight))
    return warped


def scan_card(image_path):
    if not os.path.exists(image_path):
        print(f"File {image_path} does not exist.")
        return

    img = cv2.imread(image_path)
    if img is None:
        print(f"Failed to load image {image_path}.")
        return

    cv2.imshow("Card Scanner", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    preprocessed = preprocess_image(img)
    cv2.imshow("Card Scanner - Preprocessed", preprocessed)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    contours = find_card_contours(preprocessed)
    contour = contours[0] if contours else None
    if contour is None:
        print("No card detected.")
        return

    x, y, w, h = cv2.boundingRect(contour)
    points = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]])
    cv2.rectangle(
        img, (points[0][0], points[0][1]), (points[2][0], points[2][1]), (0, 255, 0), 2
    )

    cv2.imshow("Card Scanner - Detected Cards", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    warped = warp_card(img, points.reshape((-1, 1, 2)).astype(np.int32))
    cv2.imshow("Card Scanner - Warped Card", warped)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    # image_path = input("Enter the path to the card image: ")
    scan_card("il_1080xN.5699479758_t4o9.webp")
