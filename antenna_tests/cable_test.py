import subprocess, numpy as np, os
U="ip:192.168.3.1"; SC=os.path.dirname(os.path.abspath(__file__))
FS=10e6; N=262144; GAIN=50

def attr(ch,a,v,inp=True):
    c=["iio_attr","-u",U]+(["-i"] if inp else [])+["-c","ad9361-phy",ch,a,str(v)]
    subprocess.run(c,capture_output=True)

def setlo(hz): attr("altvoltage0","frequency",int(hz),inp=False)

def grab():
    f=os.path.join(SC,"cap.bin")
    with open(f,"wb") as fh:
        subprocess.run(["iio_readdev","-u",U,"-b",str(N),"-s",str(N),
                        "cf-ad9361-lpc","voltage0","voltage1","voltage2","voltage3"],
                       stdout=fh,stderr=subprocess.DEVNULL)
    d=np.fromfile(f,dtype='<i2'); d=d[:(d.size//4)*4].reshape(-1,4).astype(np.float64)
    return d[:,0]+1j*d[:,1], d[:,2]+1j*d[:,3]      # RX1(chan0), RX2(chan1)

def metrics(x):
    FULL=2048.0
    p=10*np.log10(np.mean(np.abs(x)**2)/FULL**2+1e-30)        # dBFS
    clip=np.mean((np.abs(x.real)>=2040)|(np.abs(x.imag)>=2040))*100
    w=np.hanning(8192); nseg=len(x)//8192
    S=np.zeros(8192)
    for i in range(nseg):
        S+=np.abs(np.fft.fftshift(np.fft.fft(x[i*8192:(i+1)*8192]*w)))**2
    S=10*np.log10(S/nseg+1e-30)
    S=S-np.median(S)                                           # spectrum vs its own floor
    # ignore the DC-offset spike (centre bins) when judging structure
    m=np.ones(8192,bool); m[8192//2-40:8192//2+40]=False
    return p, clip, np.percentile(S[m],99.9), S, m

for ch in ("voltage0","voltage1"):
    attr(ch,"gain_control_mode","manual"); attr(ch,"hardwaregain",GAIN)

BANDS=[(796e6,"LTE800 B20 downlink"),(942e6,"GSM900 downlink"),
       (1400e6,"1400 MHz - QUIET CONTROL"),(1827.959e6,"LTE1800 DL (project LO)"),
       (2140e6,"UMTS/LTE2100 downlink"),(2437e6,"WiFi ch6 2.4G")]

print(f"gain={GAIN} dB manual both ch | fs=10 MSPS | {N} samples/capture\n")
print(f"{'band':<28}{'RX1 dBFS':>10}{'RX2 dBFS':>10}{'RX2-RX1':>9}{'RX1 pk/fl':>11}{'RX2 pk/fl':>11}{'clip%':>8}")
print("-"*87)
res={}
for f,name in BANDS:
    setlo(f); grab()                       # discard first (settling)
    a,b=grab()
    pa,ca,ka,Sa,m=metrics(a); pb,cb,kb,Sb,_=metrics(b)
    res[name]=(pa,pb,ka,kb,Sa,Sb,m)
    print(f"{name:<28}{pa:>10.1f}{pb:>10.1f}{pb-pa:>+9.1f}{ka:>11.1f}{kb:>11.1f}{max(ca,cb):>8.2f}")
np.save(os.path.join(SC,"res.npy"),np.array([[res[n][4],res[n][5]] for _,n in [(f,n) for f,n in BANDS]]))
import json; json.dump({n:[res[n][0],res[n][1],res[n][2],res[n][3]] for _,n in BANDS},
                       open(os.path.join(SC,"res.json"),"w"),indent=1)
