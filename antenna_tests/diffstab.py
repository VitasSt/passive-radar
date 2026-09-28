import subprocess, numpy as np, os
U="ip:192.168.3.1"; SC=os.path.dirname(os.path.abspath(__file__)); N=131072
def attr(ch,a,v,inp=True):
    subprocess.run(["iio_attr","-u",U]+(["-i"] if inp else [])+["-c","ad9361-phy",ch,a,str(v)],capture_output=True)
def grab():
    f=os.path.join(SC,"cap.bin")
    with open(f,"wb") as fh:
        subprocess.run(["iio_readdev","-u",U,"-b",str(N),"-s",str(N),"cf-ad9361-lpc",
                        "voltage0","voltage1","voltage2","voltage3"],stdout=fh,stderr=subprocess.DEVNULL)
    d=np.fromfile(f,dtype='<i2'); d=d[:(d.size//4)*4].reshape(-1,4).astype(np.float64)
    return d[:,0]+1j*d[:,1], d[:,2]+1j*d[:,3]
def psd(x):
    w=np.hanning(4096); S=np.zeros(4096)
    for i in range(len(x)//4096): S+=np.abs(np.fft.fftshift(np.fft.fft(x[i*4096:(i+1)*4096]*w)))**2
    S=10*np.log10(S/(len(x)//4096)+1e-30); S[2048-15:2048+15]=-300
    return S
attr("altvoltage0","frequency",942000000,inp=False)
for ch in ("voltage0","voltage1"): attr(ch,"gain_control_mode","manual"); attr(ch,"hardwaregain",30)
grab(); a,b=grab()
k=int(np.argmax(psd(a)+psd(b)))
print(f"Same carrier on both ports: {942+(k-2048)*10e6/4096/1e6:.3f} MHz, 30 captures\n")
r1=[];r2=[]
for i in range(30):
    grab(); a,b=grab(); r1.append(psd(a)[k]); r2.append(psd(b)[k])
r1=np.array(r1); r2=np.array(r2); d=r1-r2
print("RX1 (re mean): "+" ".join(f"{x:+5.1f}" for x in r1-r1.mean()))
print("RX2 (re mean): "+" ".join(f"{x:+5.1f}" for x in r2-r2.mean()))
print("RX1-RX2      : "+" ".join(f"{x:+5.1f}" for x in d-d.mean()))
print(f"\n  RX1 alone      std {r1.std():.2f} dB   spread {r1.max()-r1.min():.2f} dB")
print(f"  RX2 alone      std {r2.std():.2f} dB   spread {r2.max()-r2.min():.2f} dB")
print(f"  RX1-RX2 (diff) std {d.std():.2f} dB   spread {d.max()-d.min():.2f} dB")
print(f"  correlation of the two channels' fading: {np.corrcoef(r1,r2)[0,1]:.3f}")
print(f"  mean offset RX1-RX2 = {d.mean():+.2f} dB")
# biggest single-capture jump in the differential
print(f"  largest capture-to-capture step in RX1-RX2: {np.abs(np.diff(d)).max():.2f} dB")
