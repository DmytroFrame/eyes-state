import cv2
import dlib
import numpy as np

LEFT_EYE_IDXS = list(range(42, 48))
RIGHT_EYE_IDXS = list(range(36, 42))

ZOOM_FACTOR = 1.3  

def apply_digital_zoom(frame, zoom_factor):
    if zoom_factor == 1.0:
        return frame
    h, w, _ = frame.shape
    new_h, new_w = int(h / zoom_factor), int(w / zoom_factor)
    dy = (h - new_h) // 2
    dx = (w - new_w) // 2
    cropped = frame[dy:dy+new_h, dx:dx+new_w]
    return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)

def calculate_ear(eye_points):
    vertical_1 = np.linalg.norm(eye_points[1] - eye_points[5])
    vertical_2 = np.linalg.norm(eye_points[2] - eye_points[4])
    horizontal = np.linalg.norm(eye_points[0] - eye_points[3])
    return (vertical_1 + vertical_2) / (2.0 * horizontal)

def get_pupil_and_offset(gray_image, eye_points):
    center_x = int(np.mean([p[0] for p in eye_points]))
    center_y = int(np.mean([p[1] for p in eye_points]))
    
    x_coords = [p[0] for p in eye_points]
    y_coords = [p[1] for p in eye_points]
    min_x, max_x = min(x_coords), max(x_coords)
    min_y, max_y = min(y_coords), max(y_coords)

    eye_roi = gray_image[min_y:max_y, min_x:max_x]
    if eye_roi.size == 0:
        return (center_x, center_y), (0, 0)

    eye_roi = cv2.bilateralFilter(eye_roi, 10, 15, 15)
    _, threshold = cv2.threshold(eye_roi, 45, 255, cv2.THRESH_BINARY_INV)
    
    contours, _ = cv2.findContours(threshold, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    pupil_x, pupil_y = center_x, center_y 
    
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        M = cv2.moments(largest_contour)
        if M["m00"] != 0:
            pupil_x = min_x + int(M["m10"] / M["m00"])
            pupil_y = min_y + int(M["m01"] / M["m00"])
            
    dx = pupil_x - center_x
    dy = pupil_y - center_y
    
    return (pupil_x, pupil_y), (dx, dy)

detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor("./models/shape_predictor_68_face_landmarks.dat")

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

EAR_THRESHOLD = 0.22

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    frame = apply_digital_zoom(frame, ZOOM_FACTOR)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    rects = detector(gray, 0)

    for rect in rects:
        shape = predictor(gray, rect)
        coords = np.zeros((68, 2), dtype="int")
        for i in range(0, 68):
            coords[i] = (shape.part(i).x, shape.part(i).y)
            
        left_eye = coords[LEFT_EYE_IDXS]
        right_eye = coords[RIGHT_EYE_IDXS]
        
        left_ear = calculate_ear(left_eye)
        right_ear = calculate_ear(right_eye)

        left_status = "CLOSED" if left_ear < EAR_THRESHOLD else "OPEN"
        left_color = (0, 0, 255) if left_status == "CLOSED" else (0, 255, 0)
        
        right_status = "CLOSED" if right_ear < EAR_THRESHOLD else "OPEN"
        right_color = (0, 0, 255) if right_status == "CLOSED" else (0, 255, 0)

        cv2.drawContours(frame, [cv2.convexHull(left_eye)], -1, left_color, 1)
        cv2.drawContours(frame, [cv2.convexHull(right_eye)], -1, right_color, 1)

        if left_status == "OPEN":
            pupil, offset = get_pupil_and_offset(gray, left_eye)
            cv2.circle(frame, pupil, 3, (255, 255, 0), -1)
     
            center_x = int(np.mean([p[0] for p in left_eye]))
            center_y = int(np.mean([p[1] for p in left_eye]))
            cv2.line(frame, (center_x, center_y), pupil, (0, 255, 255), 1)
            cv2.putText(frame, f"L Pupil offset: X:{offset[0]} Y:{offset[1]}", (30, 140), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        
        if right_status == "OPEN":
            pupil, offset = get_pupil_and_offset(gray, right_eye)
            cv2.circle(frame, pupil, 3, (255, 255, 0), -1)
            center_x = int(np.mean([p[0] for p in right_eye]))
            center_y = int(np.mean([p[1] for p in right_eye]))
            cv2.line(frame, (center_x, center_y), pupil, (0, 255, 255), 1)
            cv2.putText(frame, f"R Pupil offset: X:{offset[0]} Y:{offset[1]}", (30, 160), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

        cv2.putText(frame, f"Left Eye: {left_status} (EAR: {left_ear:.2f})", (30, 50), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, left_color, 2)
        cv2.putText(frame, f"Right Eye: {right_status} (EAR: {right_ear:.2f})", (30, 95), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, right_color, 2)

    cv2.imshow("Eyes state", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
