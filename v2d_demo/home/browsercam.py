"""A webcam read through a web browser, for when the program itself may not open the camera.

On macOS a program started from an app that has no camera permission (an editor, an agent, a background job) cannot
open the webcam with OpenCV: the system blocks it, sometimes by hanging. A browser that has camera permission can.
This starts a small web server on this computer only (127.0.0.1) with a page that opens the webcam and sends a frame
to the server every 0.1 s (?ms=<interval> changes it). Open the page once in your browser and allow the camera; the browser remembers that.

    --camera browser          (port 8931)
    --camera browser:8932     (another port)

Only the page this server serves may talk to it: every request must carry a key (cam_key(), kept in
~/.config/so101-home/webcam.key) and come with this server's own address, so another web site open in the browser
cannot send it frames. The page itself is served only at its address with the key (/?k=...), which the
programs open for you; a tab at the bare address, or one opened before the key existed, gets 403s: close it.

The page picks the first camera whose name contains "USB" (an external webcam rather than the laptop's own); add
?label=<part of the name> to the address to choose another one. Frames stop when the screen locks.

The webcam's own controls (exposure, white balance, ...) are set through the page too, with the browser's
MediaStreamTrack constraints: home_calib/webcam.json, if it exists, is applied by every program that opens the webcam
(see `python -m home.browsercam --help` to list what this webcam offers, try values and save them).
"""
import http.server
import json
import os
import hmac
import secrets
import subprocess
import threading
import time
import urllib.parse

import cv2
import numpy as np

PAGE = """<!doctype html><html><head><title>robot webcam</title></head>
<body style="margin:0;background:#111;color:#ccc;font:13px sans-serif">
<div style="padding:6px">robot webcam: <select id=sel></select> <span id=st>starting</span>
 - keep this tab open while the robot works</div>
<video id=v autoplay playsinline muted style="width:960px"></video><canvas id=c style="display:none"></canvas>
<script>
const v=document.getElementById('v'), c=document.getElementById('c'), st=document.getElementById('st'),
      sel=document.getElementById('sel'), qs=new URLSearchParams(location.search),
      want=qs.get('label')||'USB', every=+(qs.get('ms')||100);
let stream=null, n=0, busy=false, gen=0, applied=null;
const H={'X-Cam-Key':'%(key)s'};   // this server's key: requests without it are refused
function sent(r){
  n++; st.textContent=stream.getVideoTracks()[0].label+', frames sent: '+n;
  const g=r&&r.headers.get('X-Settings-Gen');
  if(g && g!==applied){ applied=g; settings(g); }
}
// the server's camera controls (exposure, ...): applied with the size kept (applyConstraints replaces all constraints),
// then what the camera offers and what it is set to now are reported back
async function settings(g){
  const t=stream.getVideoTracks()[0];
  let err=null, s={constraints:{}};
  try{
    s=await (await fetch('/settings',{headers:H})).json();
    if(Object.keys(s.constraints).length)
      await t.applyConstraints({width:{ideal:%(w)d},height:{ideal:%(h)d},advanced:[s.constraints]});
  }catch(e){ err=String(e); }
  const caps=t.getCapabilities?t.getCapabilities():{};
  fetch('/caps',{method:'POST',headers:H,body:JSON.stringify({gen:g,label:t.label,error:err,caps,settings:t.getSettings()})})
    .catch(()=>{});
}
// Frames come straight from the camera track (MediaStreamTrackProcessor) and go out as raw pixels: in a background
// tab Chrome slows timers and canvas JPEG encoding to about one frame a second, but not these. Older browsers fall
// back to a timer and a canvas.
async function pump(track, my){
  const reader=new MediaStreamTrackProcessor({track}).readable.getReader();
  let last=0;
  while(my===gen){
    const {value:f, done}=await reader.read();
    if(done) break;
    const now=performance.now();
    if(now-last<every-5 || busy){ f.close(); continue; }
    last=now; busy=true;
    const buf=new Uint8Array(f.allocationSize()), q=`fmt=${f.format}&w=${f.codedWidth}&h=${f.codedHeight}&v=2`;
    try { await f.copyTo(buf); } catch(e) { f.close(); busy=false; continue; }
    f.close();
    fetch('/frame?'+q,{method:'POST',headers:H,body:buf}).then(sent).catch(()=>{}).finally(()=>busy=false);
  }
  reader.cancel().catch(()=>{});
}
async function start(id){
  if(stream) stream.getTracks().forEach(t=>t.stop());
  const size={width:{ideal:%(w)d},height:{ideal:%(h)d}};
  stream=await navigator.mediaDevices.getUserMedia({video: id?{deviceId:{exact:id},...size}:size});
  v.srcObject=stream;
  const devs=(await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind=='videoinput');
  sel.innerHTML=devs.map(d=>`<option value="${d.deviceId}">${d.label}</option>`).join('');
  sel.value=stream.getVideoTracks()[0].getSettings().deviceId;
  gen++; applied=null;
  if('MediaStreamTrackProcessor' in window) pump(stream.getVideoTracks()[0], gen);
}
sel.onchange=()=>start(sel.value);
(async()=>{
  await start(null);
  const devs=(await navigator.mediaDevices.enumerateDevices()).filter(d=>d.kind=='videoinput');
  const pick=devs.find(d=>d.label.toLowerCase().includes(want.toLowerCase()));
  if(pick) await start(pick.deviceId);
})().catch(e=>st.textContent='error: '+e);
if(!('MediaStreamTrackProcessor' in window)) setInterval(()=>{
  if(!v.videoWidth||busy) return;
  busy=true; c.width=v.videoWidth; c.height=v.videoHeight; c.getContext('2d').drawImage(v,0,0);
  c.toBlob(b=>fetch('/frame?v=2',{method:'POST',headers:H,body:b}).then(sent).catch(()=>{}).finally(()=>busy=false),
    'image/jpeg',0.9);
},every);
</script></body></html>"""


def to_bgr(data, q):
    """A posted frame as a BGR image: raw pixels (?fmt=NV12|I420|BGRA|BGRX|RGBA|RGBX&w=&h=) or a JPEG."""
    if 'fmt' not in q:
        return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    fmt, w, h = q['fmt'][0], int(q['w'][0]), int(q['h'][0])
    a = np.frombuffer(data, np.uint8)
    if fmt == 'NV12':
        return cv2.cvtColor(a[:w * h * 3 // 2].reshape(h * 3 // 2, w), cv2.COLOR_YUV2BGR_NV12)
    if fmt == 'I420':
        return cv2.cvtColor(a[:w * h * 3 // 2].reshape(h * 3 // 2, w), cv2.COLOR_YUV2BGR_I420)
    if fmt in ('BGRA', 'BGRX'):
        return a[:w * h * 4].reshape(h, w, 4)[..., :3].copy()
    if fmt in ('RGBA', 'RGBX'):
        return cv2.cvtColor(a[:w * h * 4].reshape(h, w, 4), cv2.COLOR_RGBA2BGR)
    raise ValueError(f'unknown pixel format {fmt}')


SETTINGS = 'webcam.json'          # in the calibration folder: the webcam controls every program applies
KEY_FILE = os.path.expanduser('~/.config/so101-home/webcam.key')
MAX_BODY = 64 << 20               # bytes: a 4K frame as raw pixels is 33 MB


def launcher(url, path=None):
    """A local HTML file (readable by this user only) that sends the browser on to url: opening it keeps the key out of
    the command line (which other accounts can see) and out of anything printed."""
    path = path or os.path.join(os.path.dirname(KEY_FILE), 'open-webcam.html')
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w') as f:
        f.write(f'<!doctype html><meta charset=utf-8><title>robot webcam</title>'
                f'<script>location.replace({json.dumps(url)})</script>')
    return path


def cam_key(path=KEY_FILE):
    """The key the webcam page sends with every request; the server refuses requests without it. Any web page open in
    the browser can send requests to 127.0.0.1, and frames from one would be what the robot sees and plans from. The
    key lives in a file (readable by this user only), so a webcam tab opened by an earlier run keeps working."""
    try:
        k = open(path).read().strip()
        if len(k) >= 20:
            return k
    except OSError:
        pass
    os.makedirs(os.path.dirname(path), mode=0o700, exist_ok=True)
    k = secrets.token_urlsafe(24)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), 'w') as f:
        f.write(k + '\n')
    return k


def load_settings(calib_dir):
    p = os.path.join(calib_dir, SETTINGS)
    return json.load(open(p)).get('constraints', {}) if os.path.exists(p) else {}


class BrowserCam:
    def __init__(self, port=8931, width=1280, height=720, open_page=True, wait_s=30, settings=None):
        """settings: webcam controls to apply (MediaStreamTrack constraints, e.g. {'exposureMode': 'manual',
        'exposureTime': 150}); see load_settings."""
        self.port, self.latest, self.t_latest, self.n = port, None, 0.0, 0
        self.recording = None                                # list of (time, jpeg bytes) while recording
        self.constraints, self.instance, self.gen = dict(settings or {}), secrets.token_hex(3), 0
        self.report = None                                   # the page's last word on the controls (see controls())
        self.v2 = False                                      # a page with the controls is sending: drop older pages'
        key = cam_key()
        page = (PAGE % dict(w=width, h=height, key=key)).encode()
        hosts = {f'127.0.0.1:{port}', f'localhost:{port}'}
        origins = {f'http://{h}' for h in hosts}
        cam = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def allowed(self):
                """Only this server's own page: the Host is ours (not a DNS-rebound name), no other site's Origin,
                and the key: in the address for the page itself (/?k=...), in X-Cam-Key for everything else."""
                if self.headers.get('Host') not in hosts:
                    return False
                origin = self.headers.get('Origin')
                if origin is not None and origin not in origins:
                    return False
                u = urllib.parse.urlparse(self.path)
                if self.command == 'GET' and u.path == '/':
                    given = urllib.parse.parse_qs(u.query).get('k', [''])[0]
                else:
                    given = self.headers.get('X-Cam-Key', '')
                return hmac.compare_digest(given.encode(), key.encode())

            def refuse(self, code=403):
                try:                                         # read what was sent (not too much), else the client
                    size = int(self.headers.get('Content-Length', 0))    # sees a reset instead of the answer
                    if 0 < size <= MAX_BODY:
                        self.rfile.read(size)
                except (ValueError, OSError):
                    pass
                self.send_response(code)
                self.send_header('Connection', 'close')
                self.end_headers()

            def do_GET(self):
                if not self.allowed():
                    return self.refuse()
                body, kind = page, 'text/html'
                if self.path.startswith('/settings'):
                    body, kind = json.dumps(dict(gen=cam._gen_tag(), constraints=cam.constraints)).encode(), \
                        'application/json'
                self.send_response(200)
                self.send_header('Content-Type', kind)
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                if not self.allowed():
                    return self.refuse()
                try:
                    size = int(self.headers.get('Content-Length', ''))
                except ValueError:
                    return self.refuse(411)
                if not 0 <= size <= MAX_BODY:
                    return self.refuse(413)
                data = self.rfile.read(size)
                t = time.monotonic()
                if self.path.startswith('/caps'):
                    try:
                        cam.report = dict(json.loads(data), t=t)
                    except ValueError:
                        pass
                    self.send_response(204)
                    self.end_headers()
                    return
                q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
                if 'v' in q:
                    cam.v2 = True
                elif cam.v2:                                 # an old copy of the page in another tab: not its frames
                    self.send_response(204)
                    self.end_headers()
                    return
                try:
                    img = to_bgr(data, q)
                except Exception:
                    img = None
                if img is not None:
                    cam.latest, cam.t_latest, cam.n = img, t, cam.n + 1
                    if cam.recording is not None:
                        jpg = data if 'fmt' not in q else cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]
                        cam.recording.append((t, bytes(jpg)))
                self.send_response(204)
                self.send_header('X-Settings-Gen', cam._gen_tag())
                self.end_headers()

        try:
            self.server = http.server.ThreadingHTTPServer(('127.0.0.1', port), Handler)
        except OSError as e:
            raise RuntimeError(f'port {port} is in use ({e}); pick another with --camera browser:<port>')
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f'http://127.0.0.1:{port}/?k={key}'      # the page is served only with the key (never printed)
        self.launcher = launcher(self.url)                  # what to open instead: the key stays out of argv and text
        t0 = time.monotonic()
        opened = False
        while self.latest is None:
            if not opened and time.monotonic() - t0 > 4:
                print(f'waiting for the webcam page (opening {self.launcher}; allow the camera if the browser asks)')
                if open_page:
                    subprocess.run(['open', self.launcher], check=False)
                opened = True
            if time.monotonic() - t0 > wait_s:
                self.close()
                raise RuntimeError(f'no webcam frames: open {self.launcher} in a browser and allow the camera')
            time.sleep(0.1)
        if self.constraints:
            self.controls()                                  # applied before the first frame a program uses
        for _ in range(4):                                   # let the auto exposure settle on a few frames
            self.read()

    def _gen_tag(self):
        return f'{self.instance}-{self.gen}'

    def controls(self, timeout=5.0):
        """The page's report once it has applied the current settings: dict(label, error, caps (what the webcam
        offers: ranges and modes), settings (what it is set to now))."""
        t0 = time.monotonic()
        while not (self.report and self.report.get('gen') == self._gen_tag()):
            if time.monotonic() - t0 > timeout:
                raise RuntimeError('the webcam page did not report its controls (an old page: reload the webcam tab)')
            time.sleep(0.05)
        return self.report

    def set_controls(self, constraints, timeout=5.0):
        """Apply webcam controls (they replace the ones set before); returns the page's report (see controls)."""
        self.constraints, self.gen = dict(constraints), self.gen + 1
        return self.controls(timeout)

    def read(self, timeout=5.0):
        """A frame captured after this call started (the scene as it is now), BGR."""
        t = time.monotonic()
        while self.t_latest <= t + 0.05:
            if time.monotonic() - t > timeout:
                raise RuntimeError('webcam frames stopped (is the screen locked, or the webcam tab closed?)')
            time.sleep(0.02)
        return self.latest.copy()

    def record(self, on):
        """Start keeping every frame (on=True); on=False stops and returns [(time, jpeg bytes)]."""
        if on:
            self.recording = []
            return None
        out, self.recording = self.recording or [], None
        return out

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def _value(v):
    try:
        return float(v) if '.' in v else int(v)
    except ValueError:
        return v


def main():
    import argparse
    ap = argparse.ArgumentParser(description='The webcam\'s controls through the browser page: list them, try values '
                                             '(each with a picture), save them for every program.')
    ap.add_argument('--port', type=int, default=8931)
    ap.add_argument('--calib-dir', default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                        'home_calib'))
    ap.add_argument('--set', nargs='*', default=None, metavar='NAME=VALUE',
                    help='controls to apply, e.g. exposureMode=manual exposureTime=150 (none: back to the saved ones)')
    ap.add_argument('--snap', help='save a picture after applying (path)')
    ap.add_argument('--wait', type=float, default=5.0, help='seconds to wait for the page to report (s)')
    ap.add_argument('--save', action='store_true', help=f'save the applied controls as <calib-dir>/{SETTINGS}')
    a = ap.parse_args()
    cam = BrowserCam(a.port, settings=load_settings(a.calib_dir))
    try:
        if a.set is not None:
            cam.set_controls({k: _value(v) for k, v in (x.split('=', 1) for x in a.set)}, timeout=a.wait)
        r = cam.controls(timeout=a.wait)
        print(json.dumps({k: r[k] for k in ('label', 'error', 'caps', 'settings')}, indent=1))
        img = cam.read()
        for _ in range(6):                                   # a moment for the new exposure to reach the frames
            img = cam.read()
        print(f'mean brightness {img.mean():.1f}, saturated {(img.min(2) >= 250).mean():.1%}')
        if a.snap:
            cv2.imwrite(a.snap, img)
        if a.save:
            p = os.path.join(a.calib_dir, SETTINGS)
            json.dump(dict(constraints=cam.constraints, t=time.strftime('%Y-%m-%d %H:%M:%S'),
                           camera=r['label']), open(p, 'w'), indent=1)
            print(f'saved: {p}')
    finally:
        cam.close()


if __name__ == '__main__':
    main()
