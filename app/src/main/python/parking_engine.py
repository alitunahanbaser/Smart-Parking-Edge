import io
import json
import time
import numpy as np
from PIL import Image

tracks = {}
next_car_id = 1
entry_count = 0
exit_count = 0
MAX_MISSED = 8
RECOUNT_SEC = 1.5


def reset_counters():
    global entry_count, exit_count
    entry_count = 0
    exit_count = 0
    tracks.clear()


def preprocess_frame(jpeg_bytes):
    pil_img = Image.open(io.BytesIO(bytes(jpeg_bytes))).convert("RGB")
    w, h = pil_img.size
    img_resized = pil_img.resize((320, 320))
    img_np = np.array(img_resized, dtype=np.float32) / 255.0
    img_input = np.expand_dims(img_np.transpose(2, 0, 1), axis=0)
    return img_input.tobytes(), w, h


def nms_boxes(boxes, scores, iou_thresh=0.45):
    if len(boxes) == 0:
        return []
    b = np.array(boxes, dtype=np.float32)
    x1, y1, w, h = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    x2, y2 = x1 + w, y1 + h
    areas = w * h
    order = np.argsort(scores)[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(iou <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


def side_of(cy, line_y, margin):
    if cy > line_y + margin:
        return 1
    if cy < line_y - margin:
        return 0
    return None


def postprocess_detections(raw_output_bytes, orig_w, orig_h, line_ratio=0.55, reverse_direction=False):
    global next_car_id, entry_count, exit_count

    outputs = np.frombuffer(bytes(raw_output_bytes), dtype=np.float32).reshape(1, 84, -1)
    predictions = np.squeeze(outputs).T

    line_y = int(orig_h * line_ratio)
    margin = int(orig_h * 0.03)
    scale_x = orig_w / 320.0
    scale_y = orig_h / 320.0

    boxes = []
    scores = []
    for pred in predictions:
        car_conf = pred[6]
        if car_conf > 0.40:
            cx, cy, bw, bh = pred[:4]
            x1 = int((cx - bw / 2) * scale_x)
            y1 = int((cy - bh / 2) * scale_y)
            boxes.append([x1, y1, int(bw * scale_x), int(bh * scale_y)])
            scores.append(float(car_conf))

    indices = nms_boxes(boxes, scores, 0.45)
    dets = []
    for i in indices:
        x, y, bw, bh = boxes[i]
        dets.append((x + bw // 2, y + bh // 2, x, y, bw, bh))

    now = time.time()
    events = []

    pairs = []
    for tid, t in tracks.items():
        px = t["cx"] + t["vx"]
        py = t["cy"] + t["vy"]
        for i, (cx, cy, x, y, bw, bh) in enumerate(dets):
            dist = ((cx - px) ** 2 + (cy - py) ** 2) ** 0.5
            if dist < max(bw, bh) * 1.2:
                pairs.append((dist, tid, i))
    pairs.sort()

    used_t = set()
    used_d = set()
    for dist, tid, i in pairs:
        if tid in used_t or i in used_d:
            continue
        used_t.add(tid)
        used_d.add(i)
        cx, cy, x, y, bw, bh = dets[i]
        t = tracks[tid]
        t["vx"] = cx - t["cx"]
        t["vy"] = cy - t["cy"]
        t["cx"] = cx
        t["cy"] = cy
        t["missed"] = 0

        new_side = side_of(cy, line_y, margin)
        if new_side is None:
            continue
        if t["side"] is None:
            t["side"] = new_side
            continue
        if new_side != t["side"] and now - t["last_count"] > RECOUNT_SEC:
            moved_down = new_side == 1
            if moved_down:
                direction = "EXIT" if reverse_direction else "ENTRY"
            else:
                direction = "ENTRY" if reverse_direction else "EXIT"
            if direction == "ENTRY":
                entry_count += 1
            else:
                exit_count += 1
            events.append({
                "direction": direction,
                "crop": [max(0, x), max(0, y), min(orig_w, x + bw), min(orig_h, y + bh)],
                "time": time.strftime("%H:%M:%S")
            })
            t["side"] = new_side
            t["last_count"] = now

    for tid in list(tracks.keys()):
        if tid not in used_t:
            tracks[tid]["missed"] += 1
            if tracks[tid]["missed"] > MAX_MISSED:
                del tracks[tid]

    for i, (cx, cy, x, y, bw, bh) in enumerate(dets):
        if i in used_d:
            continue
        tracks[next_car_id] = {
            "cx": cx, "cy": cy, "vx": 0, "vy": 0,
            "side": side_of(cy, line_y, margin),
            "missed": 0, "last_count": 0.0
        }
        next_car_id += 1

    return json.dumps({
        "entry": entry_count,
        "exit": exit_count,
        "event": events[0] if events else None,
        "events": events
    })