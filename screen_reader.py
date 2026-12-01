
import cv2
import mss
import numpy as np
import time


def capture_screen():
    with mss.mss() as screenshot:
        monitor = screenshot.monitors[1]
        frame = np.array(screenshot.grab(monitor))
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)


if __name__ == "__main__":
    print("Capturing game screen in 3 seconds...")
    time.sleep(3)

    frame = capture_screen()

    print("Select the maze area using your mouse.")
    print("Press ENTER after selecting.")

    x, y, w, h = cv2.selectROI(
        "Select Pac-Man Maze",
        frame,
        showCrosshair=True,
        fromCenter=False
    )

    cv2.destroyAllWindows()

    if w == 0 or h == 0:
        print("No area selected.")
    else:
        board = frame[y:y+h, x:x+w]

        cv2.imwrite("pacman_board.png", board)

        print("Maze saved as pacman_board.png")
        print("Board dimensions:", board.shape)
