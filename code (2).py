import cv2
import numpy as np
import matplotlib.pyplot as plt

START, END = 195, 216
LEVELS = 2
W = 25


def shrink_list(img):
    pyramid = [img]
    for _ in range(LEVELS):
        pyramid.append(cv2.pyrDown(pyramid[-1]))
    return pyramid


def optical_flow(old, new, point):
    old_p, new_p = shrink_list(old), shrink_list(new)
    x, y = point
    dx, dy = 0.0, 0.0
    for level in range(LEVELS, -1, -1):
        px, py = x / 2**level, y / 2**level
        big = cv2.getRectSubPix(old_p[level], (W + 2, W + 2), (px, py))
        Ix = (big[1:-1, 2:] - big[1:-1, :-2]) / 2
        Iy = (big[2:, 1:-1] - big[:-2, 1:-1]) / 2
        A = np.array([[np.sum(Ix * Ix), np.sum(Ix * Iy)],
                      [np.sum(Ix * Iy), np.sum(Iy * Iy)]])
        if np.linalg.eigvalsh(A)[0] > 0.001:
            for _ in range(20):
                new_win = cv2.getRectSubPix(new_p[level], (W, W), (px + dx, py + dy))
                It = new_win - big[1:-1, 1:-1]
                b = np.array([-np.sum(Ix * It), -np.sum(Iy * It)])
                step = np.linalg.solve(A, b)
                dx, dy = dx + float(step[0]), dy + float(step[1])
        if level > 0:
            dx, dy = dx * 2, dy * 2
    return dx, dy


video = cv2.VideoCapture("video.mp4")
frames = []
while True:
    ok, frame = video.read()
    if not ok:
        break
    frames.append(frame)
video.release()

height, width = frames[0].shape[:2]
gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255 for f in frames]

view = frames[START].copy()
clicks = []


def on_click(event, x, y, flags, extra):
    if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 2:
        clicks.append((float(x), float(y)))
        cv2.circle(view, (x, y), 3, (0, 255, 255), -1)
        cv2.imshow("click", view)


cv2.imshow("click", view)
cv2.setMouseCallback("click", on_click)
print("click the LEFT character, then the RIGHT one, then press any key")
cv2.waitKey(0)
cv2.destroyAllWindows()

for s in range(2):
    cx, cy = int(clicks[s][0]), int(clicks[s][1])
    mask = np.zeros((height, width), np.uint8)
    mask[cy - 10:cy + 11, cx - 10:cx + 11] = 255
    best = cv2.goodFeaturesToTrack(gray[START], 1, 0.01, 5, mask=mask)
    if best is not None:
        clicks[s] = (float(best[0][0][0]), float(best[0][0][1]))

x_pos = [clicks[0][0], clicks[1][0]]
y_pos = [clicks[0][1], clicks[1][1]]
times, xs, ys = [[], []], [[], []], [[], []]
colors = [(0, 255, 255), (0, 0, 255)]
writer = cv2.VideoWriter("flow_output.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 8, (width, height))

print("tracking...")
for n in range(START, END):
    picture = frames[n + 1].copy()
    for s in range(2):
        dx, dy = optical_flow(gray[n], gray[n + 1], (x_pos[s], y_pos[s]))
        x_pos[s] += dx
        y_pos[s] += dy
        times[s].append(n + 1)
        xs[s].append(x_pos[s])
        ys[s].append(y_pos[s])
        start_dot = (int(clicks[s][0]), int(clicks[s][1]))
        now_dot = (int(x_pos[s]), int(y_pos[s]))
        cv2.circle(picture, start_dot, 6, (255, 255, 255), 2)
        cv2.line(picture, start_dot, now_dot, colors[s], 2)
    writer.write(picture)
writer.release()

line_a = np.polyfit(times[0], xs[0], 1)
line_b = np.polyfit(times[1], xs[1], 1)
meet_frame = (line_b[1] - line_a[1]) / (line_a[0] - line_b[0])
hit_x = np.polyval(line_a, meet_frame)
hit_y = (np.polyval(np.polyfit(times[0], ys[0], 1), meet_frame) +
         np.polyval(np.polyfit(times[1], ys[1], 1), meet_frame)) / 2
print("they meet at frame", round(float(meet_frame)), "x =", int(hit_x), "y =", int(hit_y))

for s in range(2):
    plt.subplot(2, 1, s + 1)
    plt.plot(xs[s], ys[s], ".")
    plt.plot(hit_x, hit_y, "k*", markersize=12)
    plt.xlim(0, width)
    plt.ylim(height, 0)
    plt.title("Subject " + "AB"[s])
plt.tight_layout()
plt.savefig("trajectories.png")

marked = frames[END].copy()
cv2.circle(marked, (int(hit_x), int(hit_y)), 8, (0, 255, 0), -1)
cv2.imwrite("collision_frame.png", marked)
print("done")
