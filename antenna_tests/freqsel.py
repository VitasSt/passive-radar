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
grab(); a,b=grab(); S=psd(a)
# pick 6 strong, well-separated carriers
idx=[]
Sc=S.copy()
while len(idx)<6:
    k=int(np.argmax(Sc))
    if all(abs(k-j)>60 for j in idx): idx.append(k)
    Sc[max(0,k-60):k+60]=-300
idx=sorted(idx)
print("Tracking 6 separate carriers on RX1 simultaneously, 25 captures:")
print("   " + "  ".join(f"{942+(k-2048)*10e6/4096/1e6:8.3f}" for k in idx) + "  MHz\n")
L=[]
for i in range(25):
    grab(); a,b=grab(); L.append(psd(a)[idx])
L=np.array(L); L=L-L.mean(0)
for i,row in enumerate(L):
    print("   " + "  ".join(f"{x:+8.2f}" for x in row))
C=np.corrcoef(L.T)
off=C[np.triu_indices(6,1)]
print(f"\n  per-carrier std (dB): {', '.join(f'{s:.2f}' for s in L.std(0))}")
print(f"  pairwise correlation between carriers: mean {off.mean():+.3f}, max {off.max():+.3f}, min {off.min():+.3f}")
print("\n  common-mode (all carriers move together) vs independent:")
cm=L.mean(1)
print(f"    variance explained by common mode: {100*cm.var()/L.var(1).mean():.1f}%")
