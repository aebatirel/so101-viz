"""A webcam read through a web browser, for when the program itself may not open the camera.

On macOS a program started from an app that has no camera permission (an editor, an agent, a background job) cannot
open the webcam with OpenCV: the system blocks it, sometimes by hanging. A browser that has camera permission can.
This starts a small web server on this computer only (127.0.0.1) with a page that opens the webcam and sends a frame
to the server every 0.1 s (?ms=<interval> changes it). Open the page once in your browser and allow the camera; the browser remembers that.

    --camera browser          (port 8931)
    --camera browser:8932     (another port)

The page picks the first camera whose name contains "USB" (an external webcam rather than the laptop's own); add
?label=<part of the name> to the address to choose another one. Frames stop when the screen locks.
"""
import http.server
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
let stream=null, n=0, busy=false, gen=0;
function sent(){ n++; st.textContent=stream.getVideoTracks()[0].label+', frames sent: '+n; }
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
    const buf=new Uint8Array(f.allocationSize()), q=`fmt=${f.format}&w=${f.codedWidth}&h=${f.codedHeight}`;
    try { await f.copyTo(buf); } catch(e) { f.close(); busy=false; continue; }
    f.close();
    fetch('/frame?'+q,{method:'POST',body:buf}).then(sent).catch(()=>{}).finally(()=>busy=false);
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
  gen++;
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
  c.toBlob(b=>fetch('/frame',{method:'POST',body:b}).then(sent).catch(()=>{}).finally(()=>busy=false),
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


class BrowserCam:
    def __init__(self, port=8931, width=1280, height=720, open_page=True, wait_s=30):
        self.port, self.latest, self.t_latest, self.n = port, None, 0.0, 0
        self.recording = None                                # list of (time, jpeg bytes) while recording
        page = (PAGE % dict(w=width, h=height)).encode()
        cam = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                self.send_response(200)
                self.send_header('Content-Type', 'text/html')
                self.end_headers()
                self.wfile.write(page)

            def do_POST(self):
                data = self.rfile.read(int(self.headers['Content-Length']))
                t = time.monotonic()
                q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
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
                self.end_headers()

        try:
            self.server = http.server.ThreadingHTTPServer(('127.0.0.1', port), Handler)
        except OSError as e:
            raise RuntimeError(f'port {port} is in use ({e}); pick another with --camera browser:<port>')
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f'http://127.0.0.1:{port}/'
        t0 = time.monotonic()
        opened = False
        while self.latest is None:
            if not opened and time.monotonic() - t0 > 4:
                print(f'waiting for the webcam page: {self.url} (allow the camera if the browser asks)')
                if open_page:
                    subprocess.run(['open', self.url], check=False)
                opened = True
            if time.monotonic() - t0 > wait_s:
                self.close()
                raise RuntimeError(f'no webcam frames: open {self.url} in a browser and allow the camera')
            time.sleep(0.1)
        for _ in range(4):                                   # let the auto exposure settle on a few frames
            self.read()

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
