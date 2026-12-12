"""List / extract members of a remote zip over HTTP range requests (no full download)."""
import io, sys, zipfile, urllib.request

class HTTPFile(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, method='HEAD')
        with urllib.request.urlopen(req) as r:
            self.url = r.geturl(); self.size = int(r.headers['Content-Length'])
    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos
    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos
    def readinto(self, b):
        if self.pos >= self.size: return 0
        end = min(self.size, self.pos + len(b)) - 1
        req = urllib.request.Request(self.url, headers={'Range': f'bytes={self.pos}-{end}'})
        with urllib.request.urlopen(req) as r: data = r.read()
        b[:len(data)] = data; self.pos += len(data); return len(data)

def open_zip(url):
    return zipfile.ZipFile(io.BufferedReader(HTTPFile(url), buffer_size=1 << 20))

if __name__ == '__main__':
    z = open_zip(sys.argv[1])
    if len(sys.argv) == 2:
        for i in z.infolist(): print(i.filename, i.file_size)
    else:
        for name in sys.argv[3:]:
            out = sys.argv[2] + '/' + name.replace('/', '__')
            open(out, 'wb').write(z.read(name)); print('wrote', out)
