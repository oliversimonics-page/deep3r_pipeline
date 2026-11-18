"""Minimal V4L2 control access without v4l2-ctl (ioctl) and a GStreamer MJPEG source that returns the camera's JPEG frames undecoded."""

import fcntl
import os
import struct
import time

VIDIOC_G_CTRL, VIDIOC_S_CTRL, VIDIOC_QUERYCTRL = 0xC008561B, 0xC008561C, 0xC0445624
EXPOSURE_AUTO, EXPOSURE_ABSOLUTE, EXPOSURE_AUTO_PRIORITY = 0x009A0901, 0x009A0902, 0x009A0903   # auto: 1 = manual, 3 = aperture priority; abs: 100 us units
GAIN, BRIGHTNESS = 0x00980913, 0x00980900


def get_ctrl(dev, cid):
    fd = os.open(dev, os.O_RDWR)
    try:
        b = bytearray(struct.pack("Ii", cid, 0))
        fcntl.ioctl(fd, VIDIOC_G_CTRL, b, True)
        return struct.unpack("Ii", b)[1]
    except OSError:
        return None
    finally:
        os.close(fd)


def set_ctrl(dev, cid, value):
    fd = os.open(dev, os.O_RDWR)
    try:
        fcntl.ioctl(fd, VIDIOC_S_CTRL, bytearray(struct.pack("Ii", cid, int(value))), True)
        return True
    except OSError:
        return False
    finally:
        os.close(fd)


def set_manual_exposure(dev, exposure_100us):
    """Manual exposure with the dynamic frame-rate drop disabled (otherwise the camera lowers the fps in dim light). Returns the read-back values."""
    set_ctrl(dev, EXPOSURE_AUTO_PRIORITY, 0)
    set_ctrl(dev, EXPOSURE_AUTO, 1)
    set_ctrl(dev, EXPOSURE_ABSOLUTE, exposure_100us)
    return {"exposure_auto": get_ctrl(dev, EXPOSURE_AUTO), "exposure_absolute_100us": get_ctrl(dev, EXPOSURE_ABSOLUTE),
            "exposure_auto_priority": get_ctrl(dev, EXPOSURE_AUTO_PRIORITY), "gain": get_ctrl(dev, GAIN)}


def pipeline_string(dev, width, height, fps):
    return (f"v4l2src device={dev} io-mode=mmap do-timestamp=true ! image/jpeg,width={width},height={height},framerate={fps}/1 ! "
            f"appsink name=sink emit-signals=true max-buffers=8 drop=false sync=false")


def start_jpeg_source(dev, width, height, fps, on_frame):
    """Start a GStreamer pipeline; on_frame(jpeg_bytes, capture_realtime_ns) is called from the GLib thread for every camera frame.
    capture_realtime_ns maps the driver capture timestamp (CLOCK_MONOTONIC) onto the wall clock."""
    import gi
    gi.require_version("Gst", "1.0")
    gi.require_version("GstApp", "1.0")
    from gi.repository import GLib, Gst, GstApp  # noqa: F401
    Gst.init(None)
    pipe = Gst.parse_launch(pipeline_string(dev, width, height, fps))
    sink = pipe.get_by_name("sink")

    def new_sample(s):
        sample = s.emit("pull-sample")
        buf = sample.get_buffer()
        ok, info = buf.map(Gst.MapFlags.READ)
        if ok:
            data = bytes(info.data)
            buf.unmap(info)
            mono_now, real_now = time.clock_gettime_ns(time.CLOCK_MONOTONIC), time.time_ns()
            pts = buf.pts
            base = pipe.get_base_time()
            cap_mono = base + pts if pts != Gst.CLOCK_TIME_NONE else mono_now
            on_frame(data, real_now - (mono_now - cap_mono), real_now)
        return Gst.FlowReturn.OK

    sink.connect("new-sample", new_sample)
    pipe.set_state(Gst.State.PLAYING)
    loop = GLib.MainLoop()
    import threading
    threading.Thread(target=loop.run, daemon=True).start()
    return pipe, loop
