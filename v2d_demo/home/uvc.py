"""The webcam's own controls (exposure, gain, white balance, ...) set straight over USB: UVC class requests through
Homebrew's libusb (ctypes, nothing to install), for webcams whose controls the browser does not offer (Chrome on
macOS offers none for the owner's "USB Kamera", 5258:4a55).

    python -m home.uvc                                    # the controls this webcam has: now, min, max, default
    python -m home.uvc --set ae_mode=1 exposure=150       # 1 = manual exposure; exposure in 0.1 ms units
    python -m home.uvc --set ae_mode=8                    # back to automatic (8 = aperture priority, the usual auto)
    python -m home.uvc --save                             # keep the current values: home_calib/uvc.json

Every program that opens the webcam (home.auto.open_camera) applies home_calib/uvc.json, so a run sees the same
picture as the calibration whatever the webcam did since it was plugged in.

Only control requests on the default pipe: the webcam stays with macOS's video driver and the browser keeps
streaming while they are sent.
"""
import argparse
import ctypes
import ctypes.util
import json
import os
import time

LIBUSB = ['/opt/homebrew/lib/libusb-1.0.dylib', '/usr/local/lib/libusb-1.0.dylib']
SETTINGS = 'uvc.json'

SET_CUR, GET_CUR, GET_MIN, GET_MAX, GET_RES, GET_INFO, GET_DEF = 0x01, 0x81, 0x82, 0x83, 0x84, 0x86, 0x87

# name: (unit: 'ct' camera terminal / 'pu' processing unit, selector, bytes, signed, bit in the unit's bmControls)
CONTROLS = {
    'ae_mode': ('ct', 0x02, 1, False, 1),        # 1 manual, 2 auto, 4 shutter priority, 8 aperture priority
    'ae_priority': ('ct', 0x03, 1, False, 2),    # 0: keep the frame rate, 1: the exposure may lower it
    'exposure': ('ct', 0x04, 4, False, 3),       # in 0.1 ms; only with ae_mode 1 (or 4)
    'focus_auto': ('ct', 0x08, 1, False, 17),
    'backlight': ('pu', 0x01, 2, False, 8),
    'brightness': ('pu', 0x02, 2, True, 0),
    'contrast': ('pu', 0x03, 2, False, 1),
    'gain': ('pu', 0x04, 2, False, 9),
    'power_line': ('pu', 0x05, 1, False, 10),    # 0 off, 1 50 Hz, 2 60 Hz
    'hue': ('pu', 0x06, 2, True, 2),
    'saturation': ('pu', 0x07, 2, False, 3),
    'sharpness': ('pu', 0x08, 2, False, 4),
    'gamma': ('pu', 0x09, 2, False, 5),
    'wb_auto': ('pu', 0x0B, 1, False, 12),
    'wb_temp': ('pu', 0x0A, 2, False, 6),        # Kelvin; only with wb_auto 0
}
ORDER = list(CONTROLS)                         # modes before the values they unlock (ae_mode, then exposure; wb_auto ...)


class UVC:
    def __init__(self, vid=0x5258, pid=0x4A55):
        path = next((p for p in LIBUSB if os.path.exists(p)), None) or ctypes.util.find_library('usb-1.0')
        if not path:
            raise RuntimeError('libusb not found (brew install libusb)')
        L = self.L = ctypes.CDLL(path)
        vp, u8, u16 = ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint16
        L.libusb_init.argtypes = [ctypes.POINTER(vp)]
        L.libusb_open_device_with_vid_pid.argtypes = [vp, u16, u16]
        L.libusb_open_device_with_vid_pid.restype = vp
        L.libusb_control_transfer.argtypes = [vp, u8, u8, u16, u16, ctypes.POINTER(ctypes.c_ubyte), u16, ctypes.c_uint]
        L.libusb_control_transfer.restype = ctypes.c_int
        L.libusb_close.argtypes = [vp]
        L.libusb_exit.argtypes = [vp]
        L.libusb_error_name.argtypes = [ctypes.c_int]
        L.libusb_error_name.restype = ctypes.c_char_p
        self.ctx = vp()
        if L.libusb_init(ctypes.byref(self.ctx)) != 0:
            raise RuntimeError('libusb_init failed')
        self.h = L.libusb_open_device_with_vid_pid(self.ctx, vid, pid)
        if not self.h:
            L.libusb_exit(self.ctx)
            raise RuntimeError(f'no USB device {vid:04x}:{pid:04x} (is the webcam plugged in?)')
        self._units()

    def _xfer(self, rtype, req, value, index, n, data=None):
        buf = (ctypes.c_ubyte * max(n, 1))(*(data or []))
        r = self.L.libusb_control_transfer(self.h, rtype, req, value, index, buf, n, 1000)
        if r < 0:
            raise OSError(self.L.libusb_error_name(r).decode())
        return bytes(buf[:r])

    def _units(self):
        """The video-control interface, the camera terminal's and the processing unit's ids and control bitmaps, from
        the configuration descriptor."""
        head = self._xfer(0x80, 0x06, 0x0200, 0, 9)
        cfg = self._xfer(0x80, 0x06, 0x0200, 0, head[2] | head[3] << 8)
        self.vc_if, self.units, i, in_vc = None, {}, 0, False
        while i + 2 <= len(cfg) and cfg[i] > 0:
            d = cfg[i:i + cfg[i]]
            if d[1] == 0x04:                                       # interface: video (14), control (1)?
                in_vc = d[5] == 14 and d[6] == 1
                if in_vc and self.vc_if is None:
                    self.vc_if = d[2]
            elif d[1] == 0x24 and in_vc:
                if d[2] == 0x02 and (d[4] | d[5] << 8) == 0x0201:  # input terminal, camera
                    n = d[14]
                    self.units['ct'] = (d[3], int.from_bytes(d[15:15 + n], 'little'))
                elif d[2] == 0x05:                                 # processing unit
                    n = d[7]
                    self.units['pu'] = (d[3], int.from_bytes(d[8:8 + n], 'little'))
            i += cfg[i]
        if self.vc_if is None:
            raise RuntimeError('the device has no video-control interface (not a UVC webcam?)')

    def has(self, name):
        unit, _, _, _, bit = CONTROLS[name]
        return unit in self.units and bool(self.units[unit][1] >> bit & 1)

    def _req(self, req, name, value=None):
        unit, sel, n, signed, _ = CONTROLS[name]
        uid = self.units[unit][0]
        index = uid << 8 | self.vc_if
        if req == SET_CUR:
            self._xfer(0x21, SET_CUR, sel << 8, index, n, list(int(value).to_bytes(n, 'little', signed=signed)))
            return None
        b = self._xfer(0xA1, req, sel << 8, index, n)
        return int.from_bytes(b, 'little', signed=signed)

    def get(self, name):
        return self._req(GET_CUR, name)

    def set(self, name, value):
        self._req(SET_CUR, name, value)

    def info(self, name):
        """dict(now, min, max, step, default) as far as the webcam answers (ae_mode: 'modes' instead, a bitmap)."""
        out = {}
        reqs = (('now', GET_CUR), ('modes', GET_RES), ('default', GET_DEF)) if name == 'ae_mode' else \
            (('now', GET_CUR), ('min', GET_MIN), ('max', GET_MAX), ('step', GET_RES), ('default', GET_DEF))
        for k, r in reqs:
            try:
                out[k] = self._req(r, name)
            except OSError as e:
                out[k] = f'({e})'
        return out

    def all(self):
        return {n: self.info(n) for n in ORDER if self.has(n)}

    def apply(self, values):
        """Set several controls in a safe order (modes first). Returns {name: value read back}."""
        got = {}
        for n in ORDER:
            if n in values and self.has(n):
                self.set(n, values[n])
                time.sleep(0.05)
                got[n] = self.get(n)
        return got

    def close(self):
        if self.h:
            self.L.libusb_close(self.h)
            self.h = None
            self.L.libusb_exit(self.ctx)


def load(calib_dir):
    p = os.path.join(calib_dir, SETTINGS)
    return json.load(open(p)) if os.path.exists(p) else None


def apply_saved(calib_dir, say=print):
    """Apply <calib_dir>/uvc.json if there is one (quietly does nothing otherwise). Returns what was read back."""
    s = load(calib_dir)
    if not s:
        return None
    try:
        u = UVC(*(int(x, 16) for x in s.get('vidpid', '5258:4a55').split(':')))
        try:
            got = u.apply(s['values'])
        finally:
            u.close()
    except Exception as e:                               # the picture then is what the webcam does by itself
        say(f'could not set the webcam\'s controls from {SETTINGS} ({e}): its picture may differ from the calibration')
        return None
    off = {k: (v, got.get(k)) for k, v in s['values'].items() if k in got and got[k] != v}
    if off:
        say(f'the webcam did not take some controls from {SETTINGS}: {off}')
    return got


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--vidpid', default='5258:4a55')
    ap.add_argument('--calib-dir', default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                        'home_calib'))
    ap.add_argument('--set', nargs='*', default=None, metavar='NAME=VALUE', help=', '.join(ORDER))
    ap.add_argument('--saved', action='store_true', help=f'apply <calib-dir>/{SETTINGS}')
    ap.add_argument('--save', action='store_true', help=f'save the current values as <calib-dir>/{SETTINGS}')
    a = ap.parse_args()
    u = UVC(*(int(x, 16) for x in a.vidpid.split(':')))
    try:
        if a.saved:
            print('applied:', apply_saved(a.calib_dir))
        if a.set:
            print('set:', u.apply({k: int(v) for k, v in (x.split('=', 1) for x in a.set)}))
        info = u.all()
        print(f'video-control interface {u.vc_if}; units {[(k, v[0], hex(v[1])) for k, v in u.units.items()]}')
        for n, v in info.items():
            print(f'  {n:12s} {v}')
        if a.save:
            p = os.path.join(a.calib_dir, SETTINGS)
            json.dump(dict(vidpid=a.vidpid, values={n: v['now'] for n, v in info.items() if isinstance(v['now'], int)},
                           t=time.strftime('%Y-%m-%d %H:%M:%S')), open(p, 'w'), indent=1)
            print(f'saved: {p}')
    finally:
        u.close()


if __name__ == '__main__':
    main()
