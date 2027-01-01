# waits until the CPUs are idle (<4% busy over 1.5 s), then runs the command; up to argv[1] chunks
import sys,time,subprocess
def busy(cs):
    def rd():
        return {l.split()[0]:list(map(int,l.split()[1:9])) for l in open('/proc/stat') if l.startswith('cpu')}
    a=rd(); time.sleep(1.5); b=rd(); m=0
    for c in cs:
        d=[y-x for x,y in zip(a[f'cpu{c}'],b[f'cpu{c}'])]; m=max(m,1-(d[3]+d[4])/max(1,sum(d)))
    return m
chunks=int(sys.argv[1]); cs=range(4,12); end=time.time()+float(sys.argv[2]); done=0
while done<chunks and time.time()<end:
    if busy(cs)<0.04:
        try: r=subprocess.run(sys.argv[3:],capture_output=True,text=True,timeout=20)
        except subprocess.TimeoutExpired: print('chunk timeout',flush=True); continue
        after=busy(cs); print(f'chunk idle_after={after<0.04}',r.stdout,r.stderr,flush=True); done+=1
print('chunks',done)
