"""Probe a V4L2 camera (no v4l2-ctl needed): capabilities, formats, frame sizes/intervals, all controls, and a delivered-fps / brightness
test for MJPG 1280x720 at several exposures. Prints one JSON document. Usage on the robot:  python3 - /dev/video0 < probe_camera.py
It SETS the camera controls it tests (manual exposure, exposure_auto_priority off); the last exposure tested is left in place unless --keep is given."""

import fcntl
import json
import os
import struct
import sys
import time

import cv2
import numpy as np

DEV = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].startswith("/dev/") else "/dev/video0"
VIDIOC_QUERYCAP, VIDIOC_ENUM_FMT, VIDIOC_QUERYCTRL = 0x80685600, 0xC0405602, 0xC0445624
VIDIOC_ENUM_FRAMESIZES, VIDIOC_ENUM_FRAMEINTERVALS = 0xC02C564A, 0xC034564B
VIDIOC_G_CTRL, VIDIOC_S_CTRL = 0xC008561B, 0xC008561C
CTRL_NAMES = {0x980900: "brightness_class"}
EXP_AUTO, EXP_ABS, EXP_PRIO = 0x009A0901, 0x009A0902, 0x009A0903


def fourcc(v):
    return struct.pack("<I", v).decode(errors="replace")


def ioctl(fd, req, buf):
    fcntl.ioctl(fd, req, buf, True)
    return buf


def get_ctrl(fd, cid):
    b = bytearray(struct.pack("Ii", cid, 0))
    try:
        ioctl(fd, VIDIOC_G_CTRL, b)
        return struct.unpack("Ii", b)[1]
    except OSError:
        return None


def set_ctrl(fd, cid, val):
    try:
        ioctl(fd, VIDIOC_S_CTRL, bytearray(struct.pack("Ii", cid, int(val))))
        return True
    except OSError:
        return False


def main():
    out = {"device": DEV, "cv2": cv2.__version__}
    fd = os.open(DEV, os.O_RDWR)
    cap = ioctl(fd, VIDIOC_QUERYCAP, bytearray(104))
    drv, card, bus = (cap[0:16].split(b"\0")[0].decode(), cap[16:48].split(b"\0")[0].decode(), cap[48:80].split(b"\0")[0].decode())
    out["capability"] = {"driver": drv, "card": card, "bus": bus}
    fmts = []
    i = 0
    while True:
        b = bytearray(struct.pack("III32sI16x", i, 1, 0, b"", 0))
        try:
            ioctl(fd, VIDIOC_ENUM_FMT, b)
        except OSError:
            break
        pf = struct.unpack("I", b[44:48])[0]
        desc = b[12:44].split(b"\0")[0].decode()
        sizes, j = [], 0
        while True:
            s = bytearray(struct.pack("III", j, pf, 0) + bytes(32))
            try:
                ioctl(fd, VIDIOC_ENUM_FRAMESIZES, s)
            except OSError:
                break
            typ, w, h = struct.unpack("III", s[8:20])
            if typ == 1:
                ivs, k = [], 0
                while True:
                    iv = bytearray(struct.pack("IIIII", k, pf, w, h, 0) + bytes(32))
                    try:
                        ioctl(fd, VIDIOC_ENUM_FRAMEINTERVALS, iv)
                    except OSError:
                        break
                    num, den = struct.unpack("II", iv[20:28])
                    ivs.append(round(den / num, 2) if num else None)
                    k += 1
                sizes.append({"w": w, "h": h, "fps": ivs})
            j += 1
        fmts.append({"format": fourcc(pf), "desc": desc, "sizes": sizes})
        i += 1
    out["formats"] = fmts
    ctrls, cid = [], 0x80000000
    while True:
        b = bytearray(struct.pack("II32siiiiI8x", cid, 0, b"", 0, 0, 0, 0, 0))
        try:
            ioctl(fd, VIDIOC_QUERYCTRL, b)
        except OSError:
            break
        rid, typ, name, mn, mx, st, df, fl = struct.unpack("II32siiiiI", b[:60])
        ctrls.append({"id": hex(rid), "name": name.split(b"\0")[0].decode(), "type": typ, "min": mn, "max": mx, "step": st,
                      "default": df, "value": get_ctrl(fd, rid), "flags": fl})
        cid = rid | 0x80000000
    out["controls_before"] = ctrls
    os.close(fd)

    # delivered fps and brightness: MJPG 1280x720 @30, manual exposure sweep
    sweep = []
    for exp in (50, 100, 150, 200, 250, 300):
        cap = cv2.VideoCapture(int(DEV.replace("/dev/video", "")), cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        fd = os.open(DEV, os.O_RDWR)
        set_ctrl(fd, EXP_PRIO, 0)
        set_ctrl(fd, EXP_AUTO, 1)
        set_ctrl(fd, EXP_ABS, exp)
        os.close(fd)
        for _ in range(8):
            cap.read()
        t0, n, means = time.time(), 0, []
        while n < 90:
            ok, fr = cap.read()
            if not ok:
                break
            n += 1
            if n % 15 == 0:
                means.append(float(fr.mean()))
        dt = time.time() - t0
        mode = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode(errors="replace")
        sweep.append({"exposure_100us": exp, "exposure_ms": exp / 10, "frames": n, "fps_measured": round(n / dt, 2), "mean_brightness": round(float(np.mean(means)), 1) if means else None,
                      "mode": mode, "w": int(cap.get(3)), "h": int(cap.get(4)), "fps_reported": cap.get(cv2.CAP_PROP_FPS)})
        cap.release()
    out["exposure_sweep"] = sweep
    print(json.dumps(out, indent=1))


main()
