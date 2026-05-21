import cv2
import numpy as np


VIDEO_PATH      = 'traffic.mp4'

MIN_WIDTH       = 80        
MIN_HEIGHT      = 80

LINE1_Y         = 550         # entry line  
LINE2_Y         = 650         # exit  line  
OFFSET          = 8           # px tolerance around each line

REAL_DIST_M     = 3.0         # metres between LINE1 and LINE2 
MIN_FRAMES      = 3            

MAX_MATCH_DIST  = 90          # max px to consider two centroids the same vehicle
MAX_MISSING     = 20          # frames a vehicle can go undetected before ID is dropped

SPEED_MIN       = 2           # km/h — below this is noise
SPEED_MAX       = 200         # km/h — above this is noise



#  SETUP

cap          = cv2.VideoCapture(VIDEO_PATH)
bg_sub       = cv2.bgsegm.createBackgroundSubtractorMOG()
kernel       = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

fps = cap.get(cv2.CAP_PROP_FPS)
if not fps or fps != fps:
    fps = 25.0





#  VEHICLE TRACKER  (

next_id       = 0
tracked       = {}    

def update_tracker(centroids, frame_num):
    """Match new centroids to existing tracked vehicles, assign new IDs if needed."""
    global next_id

    # Mark all existing vehicles as potentially missing
    for vid in tracked:
        tracked[vid]['missing'] += 1

    used_ids = set()

    for (cx, cy) in centroids:
        best_id   = None
        best_dist = MAX_MATCH_DIST

        # Find the closest existing tracked vehicle
        for vid, v in tracked.items():
            if vid in used_ids:
                continue
            d = abs(v['cx'] - cx) + abs(v['cy'] - cy)
            if d < best_dist:
                best_dist = d
                best_id   = vid

        if best_id is not None:
            # Update existing vehicle
            tracked[best_id]['cx']      = cx
            tracked[best_id]['cy']      = cy
            tracked[best_id]['missing'] = 0
            used_ids.add(best_id)
        else:
            # Register new vehicle
            tracked[next_id] = {
                'cx':          cx,
                'cy':          cy,
                'missing':     0,
                'entry_frame': None,   # frame when it crossed LINE1
                'speed':       None,   # calculated speed km/h
                'counted':     False,  
            }
            used_ids.add(next_id)
            next_id += 1

    # Remove vehicles missing too long
    dead = [vid for vid, v in tracked.items() if v['missing'] > MAX_MISSING]
    for vid in dead:
        del tracked[vid]



#  MAIN LOOP
frame_num   = 0
car_count   = 0
speed_done  = set()   

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_num += 1

    #  Build foreground mask
    gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (3, 3), 5)
    fgmask  = bg_sub.apply(blurred)

    fgmask  = cv2.dilate(fgmask, np.ones((5, 5)))
    fgmask  = cv2.morphologyEx(fgmask, cv2.MORPH_CLOSE, kernel)
    fgmask  = cv2.morphologyEx(fgmask, cv2.MORPH_CLOSE, kernel)

    #  Find contours to centroids
    contours, _ = cv2.findContours(fgmask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    centroids_this_frame = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w < MIN_WIDTH or h < MIN_HEIGHT:
            continue
        cx = x + w // 2
        cy = y + h // 2
        centroids_this_frame.append((cx, cy))

    #  Update tracker 
    update_tracker(centroids_this_frame, frame_num)

    #  Draw detection lines
    cv2.line(frame, (0, LINE1_Y), (1280, LINE1_Y), (0, 165, 255), 2)
    cv2.line(frame, (0, LINE2_Y), (1280, LINE2_Y), (0, 0,   255), 2)
    cv2.putText(frame, "COUNT LINE", (5, LINE1_Y - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1)
    cv2.putText(frame, "SPEED LINE", (5, LINE2_Y - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    #  Per-vehicle logic
    for vid, v in tracked.items():
        cx, cy = v['cx'], v['cy']

        # Draw bounding dot and ID label
        cv2.circle(frame, (cx, cy), 6, (0, 255, 0), -1)
        label = f"ID:{vid}"
        if v['speed']:
            label += f" {v['speed']:.1f}km/h"
        cv2.putText(frame, label, (cx + 6, cy - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

        # ── Crossed LINE1 ──
        if (LINE1_Y - OFFSET) < cy < (LINE1_Y + OFFSET):
            # Record entry frame 
            if v['entry_frame'] is None:
                v['entry_frame'] = frame_num

            # Count vehicle (only once)
            if not v['counted']:
                v['counted'] = True
                car_count   += 1


        # ── Crossed LINE2 ──
        if (LINE2_Y - OFFSET) < cy < (LINE2_Y + OFFSET):
            if v['entry_frame'] is not None and vid not in speed_done:
                frame_diff = frame_num - v['entry_frame']

                if frame_diff >= MIN_FRAMES and frame_diff > 0:
                    time_sec  = frame_diff / fps
                    speed_kmh = (REAL_DIST_M / time_sec) * 3.6
                    if SPEED_MIN < speed_kmh < SPEED_MAX:
                        v["speed"] = speed_kmh
                        print(f"ID {vid}: {speed_kmh:.1f} km/h")

                speed_done.add(vid)

    #  overlay 
    cv2.rectangle(frame, (0, 0), (340, 60), (0, 0, 0), -1)
    cv2.putText(frame, f"VEHICLE COUNT: {car_count}",
                (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)

    cv2.imshow("Vehicle Detection", frame)

    if cv2.waitKey(1) == 27:  
        break

cap.release()
cv2.destroyAllWindows()
print(f"\n Total vehicles: {car_count}")