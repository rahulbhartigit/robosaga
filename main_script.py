import cv2
import easyocr
import imutils
import numpy as np
import tkinter as tk

class OCRApp:
    def __init__(self, root, cap):
        self.root = root
        self.root.title("Text Recognition App")

        self.cap = cap
        self.canvas = tk.Canvas(root)
        self.canvas.pack()

        self.result_label = tk.Label(root, text="Recognized Text: ")
        self.result_label.pack()

        self.btn_quit = tk.Button(root, text="Quit", command=self.quit)
        self.btn_quit.pack()

        self.root.bind('<Key>', self.key_event)  # Bind key events

        self.update()






def processing(img):
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        bfilter = cv2.bilateralFilter(gray, 11, 17, 17)
        edged = cv2.Canny(bfilter, 30, 200)

        keypoints = cv2.findContours(edged.copy(), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        contours = imutils.grab_contours(keypoints)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]

        location = None
        for contour in contours:
            approx = cv2.approxPolyDP(contour, 10, True)
            if len(approx) == 4:
                location = approx
                break

        if location is not None:
            mask = np.zeros(gray.shape, np.uint8)
            new_image = cv2.drawContours(mask, [location], 0, 255, -1)
            new_image = cv2.bitwise_and(img, img, mask=mask)

            (x, y) = np.where(mask == 255)
            (x1, y1) = (np.min(x), np.min(y))
            (x2, y2) = (np.max(x), np.max(y))
            cropped_image = gray[x1:x2 + 1, y1:y2 + 1]

            # Print the result to the terminal
            reader = easyocr.Reader(['en'])
            result = reader.readtext(cropped_image)
            print("Result:", result)
    except Exception as e:
        print(f"Error in processing: {e}")

# Camera as input
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

while True:
    ret, frame = cap.read()

    if not ret:
        print("Error: Could not read frame.")
        break

    processing(frame)

    # Display the camera feed
    cv2.imshow('Camera Feed', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
