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
    S=10*np.log10(S/(len(x)//4096)+1e-30); S[2048-15:2048+15]=-300   # blank LO spike
    return S
attr("altvoltage0","frequency",942000000,inp=False)
for ch in ("voltage0","voltage1"): attr(ch,"hardwaregain",30)
grab(); a,b=grab(); S=psd(b); k=int(np.argmax(S))
fo=(k-2048)*10e6/4096
print(f"GSM900 band, gain 30 dB. Tracking the strongest carrier: bin {k} = {942+fo/1e6:.3f} MHz")
print(f"That carrier is {S[k]-np.median(S):.1f} dB above the in-band noise floor on RX2.\n")
print("15 consecutive captures, level of that one carrier (dB, arbitrary ref):")
v=[]
for i in range(15):
    grab(); a,b=grab(); S=psd(b); v.append(S[k])
v=np.array(v); v-=v.mean()
print("   " + "  ".join(f"{x:+.2f}" for x in v))
print(f"\n   spread = {v.max()-v.min():.2f} dB    std = {v.std():.3f} dB")
# same carrier on RX1 for reference
print(f"   (same bin on RX1 sits {psd(a)[k]-np.median(psd(a)):.1f} dB over its floor)")
