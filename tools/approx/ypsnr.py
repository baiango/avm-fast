import sys, numpy as np
def frames(path, n=None):
    f=open(path,'rb'); hdr=b''
    while True:
        line=f.readline()
        if not line: return None
        hdr+=line
        if line.startswith(b'FRAME'): break
    parts=hdr.split(); W=int([p for p in parts if p.startswith(b'W')][0][1:]); H=int([p for p in parts if p.startswith(b'H')][0][1:])
    fs=W*H*3//2; out=[]
    while True:
        d=f.read(fs)
        if len(d)<fs: break
        out.append(np.frombuffer(d[:W*H],dtype=np.uint8))
        if n and len(out)>=n: break
    return W,H,out
W,H,a=frames(sys.argv[1]); _,_,b=frames(sys.argv[2])
ps=[]
for i in range(min(len(a),len(b))):
    mse=np.mean((a[i].astype(np.float64)-b[i])**2)
    ps.append(10*np.log10(255.0**2/mse) if mse>0 else 99.0)
ps2=ps[1:] if len(ps)>1 else ps
print(f"{sys.argv[1]} mean_all {sum(ps)/len(ps):.3f} mean_skip0 {sum(ps2)/len(ps2):.3f}")
