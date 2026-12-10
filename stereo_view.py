#!/usr/bin/env python3
"""HP-ASC-H201 stereo camera: show camera image and stereo depth side by side.

Keys:  q/ESC quit | s swap L/R | c toggle colormap | p save snapshot
Trackbars: numDisparities (x16), blockSize, min disparity.
"""
import argparse
import time

import cv2
import numpy as np


def open_cam(dev, w, h, fps):
    cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {dev}")
    return cap


def make_colorbar(h, md, nd, scale, cmap_on, width=110, bar_w=22, margin=14):
    """Vertical bar: top = near (large disparity), bottom = far (small disparity).
    Labels are disparity in full-resolution pixels."""
    bar = np.zeros((h, width, 3), np.uint8)
    y0, y1 = 42, h - 46
    grad = np.linspace(255, 0, y1 - y0).astype(np.uint8).reshape(-1, 1)
    grad = np.repeat(grad, bar_w, axis=1)
    grad = cv2.applyColorMap(grad, cv2.COLORMAP_TURBO) if cmap_on else cv2.cvtColor(grad, cv2.COLOR_GRAY2BGR)
    x0 = 8
    bar[y0:y1, x0:x0 + bar_w] = grad
    cv2.rectangle(bar, (x0, y0), (x0 + bar_w - 1, y1 - 1), (200, 200, 200), 1)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(bar, "near", (x0, y0 - 8), font, 0.45, (255, 255, 255), 1)
    cv2.putText(bar, "far", (x0, y1 + 18), font, 0.45, (255, 255, 255), 1)
    for i in range(6):
        f = i / 5
        y = int(y0 + f * (y1 - y0 - 1))
        d = (md + (1 - f) * nd) / scale
        cv2.line(bar, (x0 + bar_w, y), (x0 + bar_w + 5, y), (200, 200, 200), 1)
        cv2.putText(bar, f"{d:.0f}", (x0 + bar_w + 8, y + 5), font, 0.45, (255, 255, 255), 1)
    cv2.putText(bar, "disp [px]", (x0, 16), font, 0.4, (180, 180, 180), 1)
    cv2.putText(bar, "black=invalid", (x0 - 4, h - 8), font, 0.35, (180, 180, 180), 1)
    return bar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="/dev/video4")
    ap.add_argument("--width", type=int, default=2560)
    ap.add_argument("--height", type=int, default=920)
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--scale", type=float, default=0.5,
                    help="downscale for depth computation (speed)")
    ap.add_argument("--rgb-device", default=None,
                    help="optional separate camera (e.g. /dev/video0) for the left pane")
    args = ap.parse_args()

    cap = open_cam(args.device, args.width, args.height, args.fps)
    rgb = None
    if args.rgb_device:
        rgb = cv2.VideoCapture(args.rgb_device, cv2.CAP_V4L2)

    win = "camera | stereo depth"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.createTrackbar("numDisp x16", win, 6, 16, lambda v: None)
    cv2.createTrackbar("blockSize", win, 5, 21, lambda v: None)
    cv2.createTrackbar("minDisp", win, 0, 64, lambda v: None)

    swap = False
    cmap_on = True
    t_prev, fps = time.time(), 0.0
    cbar, cbar_key = None, None
    while True:
        ok, frame = cap.read()
        if not ok:
            print("frame grab failed")
            break
        half = frame.shape[1] // 2
        left, right = frame[:, :half], frame[:, half:]
        if swap:
            left, right = right, left

        nd = max(1, cv2.getTrackbarPos("numDisp x16", win)) * 16
        bs = cv2.getTrackbarPos("blockSize", win) | 1
        bs = max(bs, 3)
        md = cv2.getTrackbarPos("minDisp", win)
        sgbm = cv2.StereoSGBM_create(
            minDisparity=md, numDisparities=nd, blockSize=bs,
            P1=8 * bs * bs, P2=32 * bs * bs, disp12MaxDiff=1,
            uniquenessRatio=10, speckleWindowSize=100, speckleRange=2,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

        gl = cv2.cvtColor(left, cv2.COLOR_BGR2GRAY)
        gr = cv2.cvtColor(right, cv2.COLOR_BGR2GRAY)
        if args.scale != 1.0:
            gl = cv2.resize(gl, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
            gr = cv2.resize(gr, None, fx=args.scale, fy=args.scale, interpolation=cv2.INTER_AREA)
        disp = sgbm.compute(gl, gr).astype(np.float32) / 16.0
        valid = disp > md
        vis = np.zeros(disp.shape, np.uint8)
        if valid.any():
            vis[valid] = np.clip((disp[valid] - md) * 255.0 / nd, 0, 255).astype(np.uint8)
        vis = cv2.medianBlur(vis, 5)
        if cmap_on:
            vis = cv2.applyColorMap(vis, cv2.COLORMAP_TURBO)
            vis[~valid] = 0
        else:
            vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)

        if rgb is not None:
            ok2, cam_img = rgb.read()
            if not ok2:
                cam_img = left
        else:
            cam_img = left
        h, w = vis.shape[:2]
        cam_img = cv2.resize(cam_img, (int(cam_img.shape[1] * h / cam_img.shape[0]), h))
        key = (h, md, nd, cmap_on)
        if key != cbar_key:
            cbar, cbar_key = make_colorbar(h, md, nd, args.scale, cmap_on), key
        out = np.hstack([cam_img, vis, cbar])

        now = time.time()
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
        t_prev = now
        info = f"{fps:4.1f} fps  numDisp={nd} block={bs} min={md} valid={valid.mean()*100:.0f}%{'  SWAPPED' if swap else ''}"
        cv2.putText(out, info, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow(win, out)

        k = cv2.waitKey(1) & 0xFF
        if k in (ord("q"), 27):
            break
        if k == ord("s"):
            swap = not swap
        if k == ord("c"):
            cmap_on = not cmap_on
        if k == ord("p"):
            ts = time.strftime("%Y%m%d_%H%M%S")
            cv2.imwrite(f"snap_{ts}_cam.png", cam_img)
            cv2.imwrite(f"snap_{ts}_depth.png", vis)
            cv2.imwrite(f"snap_{ts}_raw.png", frame)
            print("saved", ts)
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    if rgb is not None:
        rgb.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
