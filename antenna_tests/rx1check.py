import subprocess, numpy as np, os
U="ip:192.168.3.1"; SC=os.path.dirname(os.path.abspath(__file__)); N=131072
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
def pwr(x): return 10*np.log10(np.mean(np.abs(x)**2)/2048**2+1e-30)
def clp(x): return np.mean((np.abs(x.real)>=2040)|(np.abs(x.imag)>=2040))*100
def psd(x):
    w=np.hanning(4096); S=np.zeros(4096)
    for i in range(len(x)//4096): S+=np.abs(np.fft.fftshift(np.fft.fft(x[i*4096:(i+1)*4096]*w)))**2
    S=10*np.log10(S/(len(x)//4096)+1e-30); S[2048-15:2048+15]=-300
    return S
for ch in ("voltage0","voltage1"): attr(ch,"gain_control_mode","manual")

for f,name in [(796e6,"LTE800 B20 DL"),(1827.959e6,"LTE1800 DL (project LO)"),(1400e6,"1400 QUIET CONTROL")]:
    setlo(f); print(f"\n=== {name} @ {f/1e6:.3f} MHz ===")
    print(f"{'gain':>5} {'RX1 dBFS':>10} {'RX1 clip%':>10} | {'RX2 dBFS':>10} {'RX2 clip%':>10}")
    print("-"*56)
    for g in (10,20,30,40,50,60,70):
        setgain(g); grab(); a,b=grab()
        print(f"{g:>5} {pwr(a):>10.1f} {clp(a):>10.2f} | {pwr(b):>10.1f} {clp(b):>10.2f}")

# intermittent test on RX1, constant-power GSM carrier
setlo(942e6); setgain(30); grab(); a,b=grab()
S=psd(a); k=int(np.argmax(S))
print(f"\n=== RX1 intermittent test: carrier at {942+(k-2048)*10e6/4096/1e6:.3f} MHz, {S[k]-np.median(S):.1f} dB over floor ===")
v=[]
for i in range(15):
    grab(); a,b=grab(); v.append(psd(a)[k])
v=np.array(v); v-=v.mean()
print("   " + "  ".join(f"{x:+.2f}" for x in v))
print(f"   spread = {v.max()-v.min():.2f} dB    std = {v.std():.3f} dB")
