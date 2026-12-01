
import cv2
import numpy as np


def detect_pacman(image_path="pacman_board.png"):
    image = cv2.imread(image_path)

    if image is None:
        raise FileNotFoundError(image_path)

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

    lower_yellow = np.array([20, 120, 150])
    upper_yellow = np.array([40, 255, 255])

    mask = cv2.inRange(hsv, lower_yellow, upper_yellow)

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    for contour in contours:
        area = cv2.contourArea(contour)
        x, y, w, h = cv2.boundingRect(contour)

        # Filter out large maze decorations
        if (
            80 <= area <= 1200
            and 15 <= w <= 40
            and 15 <= h <= 40
            and 0.65 <= w / h <= 1.4
        ):
            candidates.append((area, x, y, w, h))

    if not candidates:
        print("Pac-Man not detected.")
        return

    # Select the largest remaining candidate
    area, x, y, w, h = max(candidates)

    center_x = x + w // 2
    center_y = y + h // 2

    print("Pac-Man detected!")
    print("Position:", (center_x, center_y))
    print("Bounding box:", (x, y, w, h))

    cv2.rectangle(
        image,
        (x, y),
        (x + w, y + h),
        (0, 255, 0),
        2
    )

    cv2.circle(
        image,
        (center_x, center_y),
        4,
        (0, 0, 255),
        -1
    )

    cv2.imwrite("pacman_detection.png", image)

    print("Saved pacman_detection.png")


if __name__ == "__main__":
    detect_pacman()
