import cv2


def find_available_cameras(max_index=5):
    available = []
    for index in range(max_index):
        capture = cv2.VideoCapture(index)
        if capture.isOpened():
            available.append(index)
        capture.release()
    return available
