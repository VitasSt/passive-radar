import subprocess, numpy as np, os
U="ip:192.168.3.1"; SC=os.path.dirname(os.path.abspath(__file__)); N=262144
def attr(ch,a,v,inp=True):
    subprocess.run(["iio_attr","-u",U]+(["-i"] if inp else [])+["-c","ad9361-phy",ch,a,str(v)],capture_output=True)
def setlo(hz): attr("altvoltage0","frequency",int(hz),inp=False)
def setgain(g):
    for ch in ("voltage0","voltage1"): attr(ch,"hardwaregain",g)
def grab():
    f=os.path.join(SC,"cap.bin")
    with open(f,"wb") as fh:
        subprocess.run(["iio_readdev","-u",U,"-b",str(N),"-s",str(N),"cf-ad9361-lpc",
                        "voltage0","voltage1","voltage2","voltage3"],stdout=fh,stderr=subprocess.DEVNULL)
    d=np.fromfile(f,dtype='<i2'); d=d[:(d.size//4)*4].reshape(-1,4).astype(np.float64)
    return d[:,0]+1j*d[:,1], d[:,2]+1j*d[:,3]
def spec(x,nb=64):
    w=np.hanning(4096); S=np.zeros(4096)
    for i in range(len(x)//4096): S+=np.abs(np.fft.fftshift(np.fft.fft(x[i*4096:(i+1)*4096]*w)))**2
    S=10*np.log10(S/(len(x)//4096)+1e-30)
    S[4096//2-12:4096//2+12]=np.nan                      # blank the LO/DC spike
    return np.nanmax(S.reshape(nb,-1),axis=1)
def bar(S,lo,hi,ch=None):
    out=""
    for v in S:
        n=int(np.clip((v-lo)/(hi-lo)*8,0,8))
        out+=" ▁▂▃▄▅▆▇█"[n]
    return out
def pwr(x): return 10*np.log10(np.mean(np.abs(x)**2)/2048**2+1e-30)
def clip(x): return np.mean((np.abs(x.real)>=2040)|(np.abs(x.imag)>=2040))*100

print("Re-measured at a gain low enough not to clip. Spectrum = RX2, 10 MHz wide, LO centred.\n")
for f,name,g in [(796e6,"LTE800 B20 DL",5),(942e6,"GSM900 DL",5),
                 (1827.959e6,"LTE1800 DL (project LO)",20),(2140e6,"UMTS2100 DL",20),
                 (1400e6,"1400 QUIET CONTROL",20)]:
    setgain(g); setlo(f); grab(); a,b=grab()
    lo=np.nanpercentile(spec(b),5); S=spec(b)
    print(f"{name}  @ {f/1e6:.1f} MHz, gain {g} dB")
    print(f"   RX1 {pwr(a):7.1f} dBFS   RX2 {pwr(b):7.1f} dBFS   delta {pwr(b)-pwr(a):+.1f} dB   clip {max(clip(a),clip(b)):.2f}%")
    print(f"   RX2 |{bar(S,lo,lo+35)}|  ({np.nanmax(S)-lo:.0f} dB peak over floor)\n")
