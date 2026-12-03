import cv2
cap = cv2.VideoCapture("catan_game.mp4")
ret, frame = cap.read()
if ret:
    cv2.imwrite("examples/frame_0.jpg", frame)
cap.release()