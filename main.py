"""
Smart Traffic Management System
================================
- Clean, user-friendly dashboard UI (2x2 grid + central status)
- Timing formula: ~1.25 sec per vehicle (20 vehicles ≈ 25 sec)
- Min green: 10s | Max green: 60s | Yellow: 3s | All-red: 2s
- Emergency ambulance override (red color + class detection)
- Auto-restart on video end | Webcam fallback
- Press Q to quit
"""

import cv2
from ultralytics import YOLO
import threading
import time
import queue
from collections import defaultdict
import numpy as np
from datetime import datetime

# ─────────────────────────────────────────────
#  Shared State
# ─────────────────────────────────────────────
vehicle_counts  = defaultdict(int)
ambulance_flags = defaultdict(bool)
current_green   = None          # direction currently GREEN
green_end_time  = 0             # when current green phase ends
phase_label     = "INITIALISING"
lock            = threading.Lock()

event_log  = []   # list of (datetime, str) — newest last
MAX_LOG    = 12

DIRECTIONS = ['north', 'south', 'east', 'west']

# ─────────────────────────────────────────────
#  Timing Constants
# ─────────────────────────────────────────────
SEC_PER_VEHICLE = 1.25   # 20 vehicles → 25 s
MIN_GREEN       = 10     # seconds
MAX_GREEN       = 60     # seconds
YELLOW_TIME     = 3      # seconds
ALL_RED_TIME    = 2      # seconds


# ─────────────────────────────────────────────
#  Utility
# ─────────────────────────────────────────────
def log(msg: str):
    """Append a timestamped entry to the event log."""
    with lock:
        event_log.append((datetime.now(), msg))
        if len(event_log) > MAX_LOG:
            event_log.pop(0)
    print(msg)


def green_time_for(count: int) -> float:
    """Calculate green phase duration from vehicle count."""
    t = count * SEC_PER_VEHICLE
    return max(MIN_GREEN, min(MAX_GREEN, t))


# ─────────────────────────────────────────────
#  Ambulance / Red-colour Helper
# ─────────────────────────────────────────────
def has_red_color(frame_roi) -> bool:
    if frame_roi.size == 0:
        return False
    hsv = cv2.cvtColor(frame_roi, cv2.COLOR_BGR2HSV)
    m1 = cv2.inRange(hsv, np.array([0,  50, 50]), np.array([10,  255, 255]))
    m2 = cv2.inRange(hsv, np.array([170, 50, 50]), np.array([180, 255, 255]))
    red_px = cv2.countNonZero(m1 + m2)
    total  = frame_roi.shape[0] * frame_roi.shape[1]
    return (red_px / total * 100) > 15.0 if total else False


# ─────────────────────────────────────────────
#  Per-Direction Detection Thread
# ─────────────────────────────────────────────
def process_direction(direction, video_path, display_queue):
    """
    Reads video frames, runs YOLO every 3 frames,
    updates shared vehicle_counts / ambulance_flags,
    pushes annotated thumbnail to display_queue.
    """
    model          = YOLO('yolov8n.pt')
    VEHICLE_CLS    = [2, 3, 5, 7]   # car, motorbike, bus, truck
    AMBULANCE_CLS  = 18
    DETECT_EVERY   = 3

    def open_cap():
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            fallback = {'north': 0, 'south': 1, 'east': 2, 'west': 3}
            cap = cv2.VideoCapture(fallback.get(direction, 0))
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    cap        = open_cap()
    frame_idx  = 0
    restarts   = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            restarts += 1
            cap.release()
            cap = open_cap()
            frame_idx = 0
            continue

        frame_idx += 1

        # ── Detection ──────────────────────────────
        if frame_idx % DETECT_EVERY == 0:
            h, w = frame.shape[:2]
            small  = cv2.resize(frame, (384, 288))
            sx, sy = w / 384, h / 288

            results = model(small,
                            classes=VEHICLE_CLS + [AMBULANCE_CLS],
                            verbose=False)[0]

            veh_count    = 0
            amb_detected = False

            for box in results.boxes:
                cls_id = int(box.cls)
                conf   = float(box.conf)
                x1, y1, x2, y2 = box.xyxy[0]
                ox1 = int(x1 * sx); oy1 = int(y1 * sy)
                ox2 = int(x2 * sx); oy2 = int(y2 * sy)

                if cls_id in VEHICLE_CLS:
                    cv2.rectangle(frame, (ox1, oy1), (ox2, oy2), (0, 220, 0), 2)
                    veh_count += 1
                elif cls_id == AMBULANCE_CLS and conf > 0.55:
                    roi = small[int(y1):int(y2), int(x1):int(x2)]
                    if has_red_color(roi):
                        cv2.rectangle(frame, (ox1, oy1), (ox2, oy2), (0, 0, 255), 3)
                        cv2.putText(frame, 'AMBULANCE',
                                    (ox1, oy1 - 8),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                        amb_detected = True

            with lock:
                vehicle_counts[direction]  = veh_count
                ambulance_flags[direction] = amb_detected

        # ── Push thumbnail ─────────────────────────
        thumb = cv2.resize(frame, (360, 270))
        try:
            display_queue.put(thumb, block=False)
        except queue.Full:
            try:
                display_queue.get_nowait()
                display_queue.put(thumb, block=False)
            except queue.Empty:
                pass

    cap.release()


# ─────────────────────────────────────────────
#  Traffic Light Controller
# ─────────────────────────────────────────────
def traffic_controller():
    global current_green, green_end_time, phase_label

    while True:
        # ── Emergency check ────────────────────────
        with lock:
            emg = next((d for d in DIRECTIONS if ambulance_flags[d]), None)

        if emg:
            gt = MAX_GREEN
            with lock:
                current_green = emg
                green_end_time = time.time() + gt
                phase_label   = f"EMERGENCY — {emg.upper()} PRIORITY"
            log(f"🚨 EMERGENCY OVERRIDE: {emg.upper()} | Duration: {gt}s")
            time.sleep(gt)
            continue

        # ── Pick direction with most vehicles ───────
        with lock:
            counts = {d: vehicle_counts[d] for d in DIRECTIONS}
        total = sum(counts.values())

        if total == 0:
            with lock:
                current_green = None
                phase_label   = "NO VEHICLES DETECTED"
            time.sleep(2)
            continue

        best_dir   = max(counts, key=counts.get)
        best_count = counts[best_dir]
        gt         = green_time_for(best_count)

        # ── GREEN phase ─────────────────────────────
        with lock:
            current_green = best_dir
            green_end_time = time.time() + gt
            phase_label   = f"GREEN — {best_dir.upper()}"
        log(f"🟢 GREEN: {best_dir.upper()} | {best_count} vehicles | {gt:.0f}s")
        time.sleep(gt)

        # ── YELLOW phase ────────────────────────────
        with lock:
            current_green = None
            green_end_time = time.time() + YELLOW_TIME
            phase_label   = f"YELLOW — {best_dir.upper()} clearing"
        log(f"🟡 YELLOW: {best_dir.upper()} clearing ({YELLOW_TIME}s)")
        time.sleep(YELLOW_TIME)

        # ── ALL RED ─────────────────────────────────
        with lock:
            phase_label = "ALL RED — switching"
        log("🔴 ALL RED — switching lanes")
        time.sleep(ALL_RED_TIME)


# ─────────────────────────────────────────────
#  Drawing Helpers
# ─────────────────────────────────────────────
FONT      = cv2.FONT_HERSHEY_SIMPLEX
FONT_BOLD = cv2.FONT_HERSHEY_DUPLEX

BG_DARK   = (18, 18, 28)
BG_PANEL  = (30, 30, 44)
BG_CARD   = (40, 40, 58)
ACCENT    = (0, 210, 255)
GREEN_C   = (50, 220, 80)
RED_C     = (50, 50, 230)
YELLOW_C  = (30, 200, 255)
WHITE     = (240, 240, 240)
GREY      = (120, 120, 140)

LABEL_COLORS = {
    'north': (255, 165,  50),   # orange
    'south': (80,  200, 255),   # sky
    'east':  (140, 255, 140),   # lime
    'west':  (255, 100, 200),   # pink
}


def filled_rect(img, x1, y1, x2, y2, color, radius=8):
    """Draw a rounded-corner filled rectangle."""
    cv2.rectangle(img, (x1 + radius, y1), (x2 - radius, y2), color, -1)
    cv2.rectangle(img, (x1, y1 + radius), (x2, y2 - radius), color, -1)
    for cx, cy in [(x1+radius, y1+radius), (x2-radius, y1+radius),
                   (x1+radius, y2-radius), (x2-radius, y2-radius)]:
        cv2.circle(img, (cx, cy), radius, color, -1)


def txt(img, text, x, y, scale=0.6, color=WHITE, thickness=1, bold=False):
    f = FONT_BOLD if bold else FONT
    cv2.putText(img, text, (x, y), f, scale, color, thickness, cv2.LINE_AA)


def traffic_light_icon(img, cx, cy, state):
    """
    Draw a simple 3-lamp traffic light icon.
    state: 'green' | 'yellow' | 'red' | 'off'
    """
    body_w, body_h = 28, 76
    x1 = cx - body_w // 2
    y1 = cy - body_h // 2
    filled_rect(img, x1, y1, x1 + body_w, y1 + body_h, (45, 45, 55), radius=6)
    cv2.rectangle(img, (x1, y1), (x1 + body_w, y1 + body_h), (70, 70, 90), 1)

    lamp_r  = 9
    offsets = [12, 38, 64]   # y offsets for red, yellow, green lamps
    colors_on  = [(30,  30, 220), (30, 200, 240), (50, 210, 60)]
    colors_off = [(20,  20,  60), (20,  60,  60), (20,  60, 20)]
    active = {'red': 0, 'yellow': 1, 'green': 2}.get(state, -1)

    for i, off in enumerate(offsets):
        c = colors_on[i] if i == active else colors_off[i]
        cv2.circle(img, (cx, y1 + off), lamp_r, c, -1)
        if i == active:
            cv2.circle(img, (cx, y1 + off), lamp_r + 2, c, 1)


def draw_vehicle_bar(img, x, y, w, count, max_count=30):
    """Horizontal bar showing vehicle count."""
    BAR_H = 10
    filled_rect(img, x, y, x + w, y + BAR_H, (55, 55, 70), radius=4)
    if max_count > 0 and count > 0:
        fill = int(w * min(count, max_count) / max_count)
        ratio = min(count / max_count, 1.0)
        r = int(50  + ratio * 180)
        g = int(210 - ratio * 160)
        b = 50
        filled_rect(img, x, y, x + fill, y + BAR_H, (b, g, r), radius=4)


def draw_countdown(img, cx, cy, seconds_left, total):
    """Draw a circular countdown arc."""
    radius = 30
    cv2.circle(img, (cx, cy), radius, (55, 55, 70), 4)
    if total > 0 and seconds_left > 0:
        frac   = seconds_left / total
        angle  = int(360 * frac)
        color  = GREEN_C if frac > 0.4 else YELLOW_C if frac > 0.15 else RED_C
        # Draw arc approximation with polyline
        pts = []
        for a in range(-90, -90 + angle, 4):
            rad = np.radians(a)
            pts.append([int(cx + radius * np.cos(rad)),
                        int(cy + radius * np.sin(rad))])
        if len(pts) > 1:
            cv2.polylines(img, [np.array(pts)], False, color, 4, cv2.LINE_AA)
    secs_str = f"{int(seconds_left)}s"
    (tw, _), _ = cv2.getTextSize(secs_str, FONT_BOLD, 0.55, 1)
    txt(img, secs_str, cx - tw // 2 - 4, cy + 6, scale=0.55, color=WHITE, bold=True)


# ─────────────────────────────────────────────
#  Direction Card (one quadrant)
# ─────────────────────────────────────────────
def draw_direction_card(canvas, direction, frame_thumb,
                        veh_count, is_ambulance, is_green,
                        x, y, w=480, h=360):
    """
    Draws a complete card for one direction:
      - Video feed top-left
      - Traffic light icon top-right
      - Vehicle count + bar
      - Status badge
      - Countdown if green
    """
    VIDEO_W, VIDEO_H = 320, 240

    # Card background
    filled_rect(canvas, x, y, x + w, y + h, BG_CARD, radius=10)
    border_color = GREEN_C if is_green else RED_C if not is_ambulance else (50, 80, 255)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), border_color, 2)

    # ── Direction label ──────────────────────────
    lc = LABEL_COLORS.get(direction, WHITE)
    txt(canvas, direction.upper(), x + 10, y + 22,
        scale=0.75, color=lc, thickness=2, bold=True)

    # ── Video feed ──────────────────────────────
    vx, vy = x + 8, y + 30
    if frame_thumb is not None:
        resized = cv2.resize(frame_thumb, (VIDEO_W, VIDEO_H))
        canvas[vy:vy+VIDEO_H, vx:vx+VIDEO_W] = resized
    else:
        filled_rect(canvas, vx, vy, vx + VIDEO_W, vy + VIDEO_H, (28, 28, 40))
        txt(canvas, "No feed", vx + 110, vy + 120, scale=0.7, color=GREY)
    cv2.rectangle(canvas, (vx, vy), (vx + VIDEO_W, vy + VIDEO_H), (70, 70, 90), 1)

    # ── Traffic light icon ───────────────────────
    tl_x = x + w - 30
    tl_y = y + 95
    state = 'red'
    if is_ambulance:
        state = 'red'   # all others red during emergency
        if is_green:
            state = 'green'
    elif is_green:
        state = 'green'
    traffic_light_icon(canvas, tl_x, tl_y, state)

    # ── Status badge ─────────────────────────────
    info_y = vy + VIDEO_H + 12
    if is_ambulance and is_green:
        badge_color = (50, 60, 220)
        badge_text  = "EMERGENCY"
    elif is_green:
        badge_color = (30, 130, 40)
        badge_text  = "GO"
    else:
        badge_color = (130, 30, 30)
        badge_text  = "STOP"

    bw = 90
    filled_rect(canvas, x + 8, info_y, x + 8 + bw, info_y + 26, badge_color, radius=5)
    txt(canvas, badge_text, x + 16, info_y + 18,
        scale=0.65, color=WHITE, thickness=2, bold=True)

    # ── Vehicle count ────────────────────────────
    txt(canvas, f"Vehicles: {veh_count}", x + 110, info_y + 18,
        scale=0.65, color=WHITE, thickness=1)

    # ── Vehicle bar ──────────────────────────────
    bar_y = info_y + 32
    draw_vehicle_bar(canvas, x + 8, bar_y, w - 16, veh_count)

    # ── Countdown (if green) ─────────────────────
    if is_green:
        with lock:
            end = green_end_time
        remaining = max(0, end - time.time())
        total_gt  = green_time_for(veh_count) if veh_count else MIN_GREEN
        draw_countdown(canvas, x + w - 44, info_y + 40, remaining, total_gt)


# ─────────────────────────────────────────────
#  Central Intersection Diagram
# ─────────────────────────────────────────────
def draw_intersection(canvas, cx, cy, size=180):
    """Simple top-down road intersection with coloured arrows."""
    road_w = size // 3

    # Road bodies
    cv2.rectangle(canvas,
                  (cx - road_w // 2, cy - size // 2),
                  (cx + road_w // 2, cy + size // 2),
                  (50, 50, 60), -1)   # vertical
    cv2.rectangle(canvas,
                  (cx - size // 2, cy - road_w // 2),
                  (cx + size // 2, cy + road_w // 2),
                  (50, 50, 60), -1)   # horizontal

    # Intersection box
    cv2.rectangle(canvas,
                  (cx - road_w // 2, cy - road_w // 2),
                  (cx + road_w // 2, cy + road_w // 2),
                  (40, 40, 50), -1)

    # Dashed centre lines
    for i in range(-size // 2, size // 2, 14):
        if abs(i) > road_w // 2 + 2:
            cv2.line(canvas, (cx, cy + i), (cx, cy + i + 8), (80, 80, 100), 1)
            cv2.line(canvas, (cx + i, cy), (cx + i + 8, cy), (80, 80, 100), 1)

    # Directional arrows — colour by light state
    with lock:
        green_dir  = current_green
        emg_flags  = dict(ambulance_flags)

    def arrow_color(direction):
        if emg_flags.get(direction):
            return (50, 50, 255)     # blue-red for emergency
        if green_dir == direction:
            return (50, 220, 80)     # green
        return (60, 60, 180)         # dim red

    tip = size // 2 - 12
    arm = 18

    def draw_arrow(pt1, pt2, color):
        cv2.arrowedLine(canvas, pt1, pt2, color, 3, cv2.LINE_AA, tipLength=0.3)

    draw_arrow((cx, cy + tip - arm), (cx, cy + arm + road_w // 2 + 2),
               arrow_color('south'))
    draw_arrow((cx, cy - tip + arm), (cx, cy - arm - road_w // 2 - 2),
               arrow_color('north'))
    draw_arrow((cx - tip + arm, cy), (cx - arm - road_w // 2 - 2, cy),
               arrow_color('west'))
    draw_arrow((cx + tip - arm, cy), (cx + arm + road_w // 2 + 2, cy),
               arrow_color('east'))

    # Direction labels around intersection
    txt(canvas, "N", cx - 7, cy - tip - 4, scale=0.55,
        color=LABEL_COLORS['north'], bold=True)
    txt(canvas, "S", cx - 7, cy + tip + 16, scale=0.55,
        color=LABEL_COLORS['south'], bold=True)
    txt(canvas, "W", cx - tip - 14, cy + 5, scale=0.55,
        color=LABEL_COLORS['west'],  bold=True)
    txt(canvas, "E", cx + tip + 4,  cy + 5, scale=0.55,
        color=LABEL_COLORS['east'],  bold=True)


# ─────────────────────────────────────────────
#  Event Log Panel
# ─────────────────────────────────────────────
def draw_log(canvas, x, y, w, h):
    filled_rect(canvas, x, y, x + w, y + h, BG_PANEL, radius=8)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), (70, 70, 90), 1)
    txt(canvas, "EVENT LOG", x + 10, y + 22, scale=0.65, color=ACCENT, bold=True)

    with lock:
        msgs = list(event_log)

    row_h = (h - 38) // MAX_LOG
    for i, (ts, msg) in enumerate(reversed(msgs)):
        ry = y + 38 + i * row_h
        if ry + row_h > y + h:
            break
        age = (datetime.now() - ts).total_seconds()
        alpha_color = WHITE if age < 10 else GREY

        if '🚨' in msg:
            alpha_color = (80, 100, 255)
        elif '🟢' in msg:
            alpha_color = GREEN_C
        elif '🟡' in msg:
            alpha_color = YELLOW_C

        time_str = ts.strftime("%H:%M:%S")
        txt(canvas, f"{time_str}  {msg}", x + 10, ry + row_h - 4,
            scale=0.52, color=alpha_color)


# ─────────────────────────────────────────────
#  Main Display Loop
# ─────────────────────────────────────────────
CANVAS_W = 1600
CANVAS_H = 900

# Layout constants
MARGIN  = 12
CARD_W  = 480
CARD_H  = 360
# Grid: NW, NE top row | SW, SE bottom row
CARD_POSITIONS = {
    'north': (MARGIN,            80),
    'east':  (MARGIN + CARD_W + MARGIN, 80),
    'south': (MARGIN,            80 + CARD_H + MARGIN),
    'west':  (MARGIN + CARD_W + MARGIN, 80 + CARD_H + MARGIN),
}
LOG_X = MARGIN * 2 + CARD_W * 2 + MARGIN
LOG_Y = 80
LOG_W = CANVAS_W - LOG_X - MARGIN
LOG_H = CARD_H * 2 + MARGIN


def create_display(display_queues):
    cv2.namedWindow('Smart Traffic Management', cv2.WINDOW_NORMAL)
    cv2.resizeWindow('Smart Traffic Management', CANVAS_W, CANVAS_H)

    latest_frames = {d: None for d in DIRECTIONS}

    while True:
        # Grab latest frames
        for d in DIRECTIONS:
            try:
                latest_frames[d] = display_queues[d].get_nowait()
            except queue.Empty:
                pass

        # ── Canvas ───────────────────────────────────
        canvas = np.full((CANVAS_H, CANVAS_W, 3), BG_DARK, dtype=np.uint8)

        # ── Top header bar ───────────────────────────
        filled_rect(canvas, 0, 0, CANVAS_W, 72, BG_PANEL)
        txt(canvas, "SMART TRAFFIC MANAGEMENT SYSTEM",
            16, 30, scale=0.9, color=ACCENT, thickness=2, bold=True)

        with lock:
            total_veh = sum(vehicle_counts.values())
            emg_count = sum(ambulance_flags.values())
            phase     = phase_label

        txt(canvas,
            f"Total Vehicles: {total_veh}   |   Emergencies: {emg_count}   |   Phase: {phase}   |   {datetime.now().strftime('%H:%M:%S')}",
            16, 56, scale=0.6, color=GREY)

        # Thin separator
        cv2.line(canvas, (0, 72), (CANVAS_W, 72), (60, 60, 80), 1)

        # ── Direction cards ──────────────────────────
        for d in DIRECTIONS:
            cx, cy = CARD_POSITIONS[d]
            with lock:
                vc   = vehicle_counts[d]
                amb  = ambulance_flags[d]
                grn  = (current_green == d) or (amb and emg_count > 0 and current_green == d)
            draw_direction_card(canvas, d, latest_frames[d],
                                vc, amb, current_green == d,
                                cx, cy, CARD_W, CARD_H)

        # ── Central intersection diagram ─────────────
        int_cx = LOG_X + LOG_W // 2
        int_cy = LOG_Y + LOG_H // 3
        draw_intersection(canvas, int_cx, int_cy, size=200)

        # ── Stats below intersection ─────────────────
        stats_y = int_cy + 115
        for i, d in enumerate(DIRECTIONS):
            with lock:
                vc = vehicle_counts[d]
                gt = green_time_for(vc)
            lc = LABEL_COLORS[d]
            sx = int_cx - 130 + i * 70
            txt(canvas, d[:1].upper(), sx, stats_y,      scale=0.55, color=lc, bold=True)
            txt(canvas, f"{vc}v",      sx, stats_y + 18, scale=0.5,  color=WHITE)
            txt(canvas, f"{gt:.0f}s",  sx, stats_y + 34, scale=0.5,  color=GREY)

        txt(canvas, "veh / est.green",
            int_cx - 110, stats_y + 52, scale=0.42, color=GREY)

        # ── Event log ────────────────────────────────
        draw_log(canvas, LOG_X, LOG_Y + LOG_H // 2 + 10,
                 LOG_W, LOG_H // 2 - 10)

        # ── Bottom hint ──────────────────────────────
        txt(canvas, "Press Q to quit  |  Green time = 1.25s × vehicle count  |  Min 10s · Max 60s  |  Emergency overrides all",
            16, CANVAS_H - 12, scale=0.48, color=GREY)

        cv2.imshow('Smart Traffic Management', canvas)
        if cv2.waitKey(16) & 0xFF == ord('q'):   # ~60 fps display
            break

    cv2.destroyAllWindows()


# ─────────────────────────────────────────────
#  Entry Point
# ─────────────────────────────────────────────
def main():
    display_queues = {d: queue.Queue(maxsize=2) for d in DIRECTIONS}

    # Controller thread
    threading.Thread(target=traffic_controller, daemon=True).start()

    # One detection thread per direction
    for d in DIRECTIONS:
        threading.Thread(
            target=process_direction,
            args=(d, f'videos/{d}.mp4', display_queues[d]),
            daemon=True
        ).start()

    log("System started — monitoring all 4 directions")

    # Main display (blocking, on main thread)
    create_display(display_queues)
    print("System shut down cleanly.")


if __name__ == "__main__":
    main()