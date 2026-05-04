import cv2

cap = cv2.VideoCapture("video.mp4")

ret, frame1 = cap.read()
ret, frame2 = cap.read()

vehicle_count = 0
line_position = 400
offset = 6
detected = []

while cap.isOpened():

    if not ret:
        break

    height, width = frame1.shape[:2]

    diff = cv2.absdiff(frame1, frame2)
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 20, 255, cv2.THRESH_BINARY)
    dilated = cv2.dilate(thresh, None, iterations=3)

    contours, _ = cv2.findContours(dilated, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    cv2.line(frame1, (0, line_position), (width, line_position), (0, 255, 0), 2)

    for contour in contours:

        (x, y, w, h) = cv2.boundingRect(contour)

        if cv2.contourArea(contour) < 800:
            continue

        cx = int(x + w / 2)
        cy = int(y + h / 2)

        cv2.rectangle(frame1, (x, y), (x + w, y + h), (0, 255, 0), 2)

        if (line_position - offset) < cy < (line_position + offset):

            if cx not in detected:
                vehicle_count += 1
                detected.append(cx)

    cv2.putText(frame1, f"Vehicles: {vehicle_count}", (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("Vehicle Detection", frame1)

    frame1 = frame2
    ret, frame2 = cap.read()

    if cv2.waitKey(30) == 27:
        break

cap.release()
cv2.destroyAllWindows()