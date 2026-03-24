import cv2
import numpy as np

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # Orange color range
    lower_orange = np.array([10, 120, 120])
    upper_orange = np.array([25, 255, 255])

    mask = cv2.inRange(hsv, lower_orange, upper_orange)

    # Clean up noise
    kernel = np.ones((5,5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.dilate(mask, kernel, iterations=2)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        # Get largest contour (your box)
        largest = max(contours, key=cv2.contourArea)

        if cv2.contourArea(largest) > 500:
            x, y, w, h = cv2.boundingRect(largest)

            # Draw rectangle
            cv2.rectangle(frame, (x,y), (x+w,y+h), (0,255,0), 2)

            # Center point
            cx = x + w // 2
            cy = y + h // 2

            # Crosshair (jet-style)
            cv2.line(frame, (cx-20, cy), (cx+20, cy), (0,255,0), 2)
            cv2.line(frame, (cx, cy-20), (cx, cy+20), (0,255,0), 2)

            # Lock text
            cv2.putText(frame, "LOCKED", (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

    cv2.imshow("Orange Box Tracker", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()