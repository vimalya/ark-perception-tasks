import time
import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter

MODEL_PATH = "best_int8.tflite"
VIDEO_SOURCE = 0
CONF = 0.45

NAMES = {
    0: "0", 1: "1", 2: "2", 3: "3", 4: "4",
    5: "5", 6: "6", 7: "7", 8: "8", 9: "9",
    10: ".", 11: "A", 12: "V", 13: "U", 14: "-"
}

PATTERNS = {
    (1, 1, 1, 1, 1, 1, 0): "0",
    (0, 1, 1, 0, 0, 0, 0): "1",
    (1, 1, 0, 1, 1, 0, 1): "2",
    (1, 1, 1, 1, 0, 0, 1): "3",
    (0, 1, 1, 0, 0, 1, 1): "4",
    (1, 0, 1, 1, 0, 1, 1): "5",
    (1, 0, 1, 1, 1, 1, 1): "6",
    (1, 1, 1, 0, 0, 0, 0): "7",
    (1, 1, 1, 1, 1, 1, 1): "8",
    (1, 1, 1, 1, 0, 1, 1): "9",
    (0, 0, 0, 0, 0, 0, 1): "-",
    (0, 0, 0, 0, 0, 0, 0): "",
}

BARS = [
    (0.25, 0.02, 0.75, 0.16),
    (0.74, 0.14, 0.96, 0.46),
    (0.74, 0.54, 0.96, 0.86),
    (0.25, 0.84, 0.75, 0.98),
    (0.04, 0.54, 0.26, 0.86),
    (0.04, 0.14, 0.26, 0.46),
    (0.25, 0.43, 0.75, 0.57),
]


def load_model(path):
    net = Interpreter(model_path=path)
    net.allocate_tensors()
    return net, net.get_input_details()[0], net.get_output_details()[0]


def detect(frame, net, inp, out):
    h, w = frame.shape[:2]
    _, mh, mw, _ = inp["shape"]

    img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (mw, mh)).astype(np.float32) / 255.0

    if inp["dtype"] in (np.int8, np.uint8):
        scale, zero = inp["quantization"]
        img = np.round(img / scale + zero)
        info = np.iinfo(inp["dtype"])
        img = np.clip(img, info.min, info.max).astype(inp["dtype"])

    net.set_tensor(inp["index"], np.expand_dims(img, 0))
    net.invoke()
    preds = net.get_tensor(out["index"])[0]

    if out["dtype"] in (np.int8, np.uint8):
        scale, zero = out["quantization"]
        preds = (preds.astype(np.float32) - zero) * scale

    if preds.shape[0] < preds.shape[1]:
        preds = preds.T

    boxes = []
    scores = []
    ids = []

    for row in preds:
        if len(row) == 6:
            x1, y1, x2, y2, score, cid = row
            cid = int(round(cid))
        else:
            probs = row[4:]
            cid = int(np.argmax(probs))
            score = float(probs[cid])
            cx, cy, bw, bh = row[:4]
            x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2

        if score < CONF:
            continue

        if max(x1, y1, x2, y2) <= 1.5:
            x1, y1, x2, y2 = x1 * w, y1 * h, x2 * w, y2 * h
        else:
            x1, y1 = x1 * (w / mw), y1 * (h / mh)
            x2, y2 = x2 * (w / mw), y2 * (h / mh)

        x1, y1 = max(0, int(x1)), max(0, int(y1))
        x2, y2 = min(w - 1, int(x2)), min(h - 1, int(y2))

        if x2 > x1 and y2 > y1:
            boxes.append([x1, y1, x2 - x1, y2 - y1])
            scores.append(score)
            ids.append(cid)

    if not boxes:
        return []

    keep = cv2.dnn.NMSBoxes(boxes, scores, CONF, 0.45)
    found = []
    for i in np.array(keep).flatten():
        x, y, bw, bh = boxes[i]
        found.append({"box": (x, y, x + bw, y + bh), "label": NAMES.get(ids[i], "")})
    return found


def lock_digits(gray, found):
    digits = [f for f in found if f["label"] in "0123456789-"]
    dots = [f for f in found if f["label"] == "."]
    if not digits:
        return []

    digits.sort(key=lambda d: d["box"][0])
    locked = []

    for d in digits:
        x1, y1, x2, y2 = d["box"]
        w, h = x2 - x1, y2 - y1
        bars = []
        vals = []

        for rx1, ry1, rx2, ry2 in BARS:
            bx1 = int(x1 + rx1 * w)
            by1 = int(y1 + ry1 * h)
            bx2 = max(bx1 + 1, int(x1 + rx2 * w))
            by2 = max(by1 + 1, int(y1 + ry2 * h))
            bars.append((bx1, by1, bx2, by2))
            vals.append(float(np.mean(gray[by1:by2, bx1:bx2])))

        cutoff = (max(vals) + min(vals)) / 2.0

        dot_box = None
        for dot in dots:
            dx1, dy1, dx2, dy2 = dot["box"]
            mid_x = (dx1 + dx2) / 2.0
            if x1 <= mid_x <= x2 + w * 0.45:
                dot_box = (dx1, dy1, dx2, dy2)
                break

        locked.append({
            "box": (x1, y1, x2, y2),
            "bars": bars,
            "cutoff": cutoff,
            "dot": dot_box,
        })

    return locked


def read_digits(gray, locked):
    text = ""
    ok = True

    for d in locked:
        bits = []
        for bx1, by1, bx2, by2 in d["bars"]:
            light = float(np.mean(gray[by1:by2, bx1:bx2]))
            bits.append(1 if light >= d["cutoff"] else 0)

        ch = PATTERNS.get(tuple(bits))
        if ch is None:
            ok = False
            text += "?"
        else:
            text += ch

        if d["dot"] is not None:
            dx1, dy1, dx2, dy2 = d["dot"]
            if float(np.mean(gray[dy1:dy2, dx1:dx2])) >= d["cutoff"]:
                text += "."

    if text.strip("?.") == "":
        ok = False

    return text, ok


def main():
    net, inp, out = load_model(MODEL_PATH)
    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    mode = "SEARCHING"
    locked = []
    bad = 0
    prev = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = np.max(frame, axis=2)
        text = "---"

        if mode == "SEARCHING":
            found = detect(frame, net, inp, out)
            locked = lock_digits(gray, found)
            if locked:
                mode = "LOCKED"
                bad = 0
                text, _ = read_digits(gray, locked)
        else:
            text, ok = read_digits(gray, locked)
            if not ok:
                bad += 1
                if bad >= 3:
                    mode = "SEARCHING"
            else:
                bad = 0

        now = time.time()
        fps = 1.0 / max(1e-5, now - prev)
        prev = now

        color = (0, 255, 0) if mode == "LOCKED" else (0, 165, 255)
        for d in locked:
            x1, y1, x2, y2 = d["box"]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        cv2.putText(frame, f"{mode} | {text} | {fps:.1f} FPS", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
        cv2.imshow("Meter", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()