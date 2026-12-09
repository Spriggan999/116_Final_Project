"""Resume MAIN render calls in short GPU-lock turns, prioritising missing validation/held-out scenes."""
from pathlib import Path
import argparse, os, signal, shutil, subprocess, sys, time
E=Path('/var/tmp/realism-94445/enc'); Q=E/'data/queue'; DONE=Q/'done'
START_FLOOR=int(9.0*1024**3); STOP_FLOOR=int(8.4*1024**3)  # renders write ~0.1 GB per turn; MidAir downloads pause at 9.5 GiB

def run_turn(ids):
    # Forest scenes are large: at most MAX_FOREST forest renders on the GPU at once (4 in parallel ran out of GPU memory
    # at 16:28 for ours_fo6 981/984). Other calls start immediately; waiting calls start when a slot frees.
    MAX_FOREST=1; MAX_PAR=4
    if shutil.disk_usage(E).free < START_FLOOR: return 75
    env=dict(os.environ, GUARD='test "$(df --output=avail -B1 / | tail -1)" -gt 9663676416')
    waiting=[i for i in ids if not (DONE/i).exists() and not (DONE/(i+'.failed')).exists()]
    procs=[]
    start=time.monotonic()
    while waiting or any(p.poll() is None for _,p in procs):
        running_forest=sum(1 for i,p in procs if p.poll() is None and '_fo' in i)
        for ident in list(waiting):
            if sum(1 for _,p in procs if p.poll() is None)>=MAX_PAR: break   # 06:07 at most 4 renders at once (big c5 turns)
            if '_fo' in ident and 's3fo' not in ident and running_forest>=MAX_FOREST: continue
            waiting.remove(ident)
            procs.append((ident,subprocess.Popen(['bash',str(Q/'calls'/f'{ident}.sh')],cwd=E,env=env,start_new_session=True)))
            if '_fo' in ident: running_forest+=1
        if shutil.disk_usage(E).free < STOP_FLOOR or time.monotonic()-start>480:
            reason='disk floor' if shutil.disk_usage(E).free < STOP_FLOOR else '8-minute turn limit'
            print(f'PAUSE {reason}',flush=True)
            for ident,p in procs:
                if p.poll() is None:
                    os.killpg(p.pid,signal.SIGTERM)
            for _,p in procs:
                try:p.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(p.pid,signal.SIGKILL);p.wait()
            return 75
        time.sleep(5)
    return 0

def calls(chunk):
    text=(Q/f'{chunk}.sh').read_text()
    return text.split("<<'IDS'\n",1)[1].split('\nIDS',1)[0].splitlines()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--turn',nargs='*');a=ap.parse_args()
    if a.turn is not None:return run_turn(a.turn)
    def priority(i):
        if i.startswith('g-'):return (-1,i)
        if i.startswith('h-'):return (1,i)    # 03:10 host-like agile motion, FOV 75-135 on fresh training scenes (chunk c4)
        # 2026-12-05: held-out sources first, then TRAINING diversity (teacher is diversity-limited), test scenes last
        if 'ours_wh6' in i or 'ours_fo6' in i:return (0,i)
        if 'ours_wh7' in i or 'ours_fo7' in i:return (1,i)
        # 01:30 coordinator: metric depth worst in large outdoor / warehouse scenes -> our warehouses/forests before HSSD rooms
        if 'ours_wh8' in i or 'ours_fo8' in i:return (2,i)
        if i.startswith('b-thssd'):return (3,i)
        if i.startswith('b-vhssd') and int(i.rsplit('-',1)[1])<21:return (4,i)
        if 'procthor' in i:return (5,i)
        return (6,i)
    def load_ids():   # re-read every round: chunks may be appended (c4); calls whose '# needs: PATH' is missing wait
        ids=list(dict.fromkeys((calls('c5') if (Q/'c5.sh').exists() else [])+(calls('c4') if (Q/'c4.sh').exists() else [])+calls('c3')+calls('c2')))
        def ready(i):
            for l in (Q/'calls'/f'{i}.sh').read_text().splitlines():
                if l.startswith('# needs: ') and not Path(l[9:].strip()).exists():return False
            return True
        return sorted([i for i in ids if ready(i)],key=priority)
    while True:
        ids=load_ids()
        pending=[i for i in ids if not (DONE/i).exists() and not (DONE/(i+'.failed')).exists()]
        if not pending:print('ALL RENDER CALLS FINISHED',flush=True);return 0
        if shutil.disk_usage(E).free < START_FLOOR:
            print('PAUSED awaiting 9.0 GiB disk headroom',flush=True);time.sleep(60);continue
        batch=pending[:4]
        if batch[0].startswith('g-'):batch=[i for i in pending if i.startswith('g-')][:16]   # 06:07 c5 calls are ~90 s: 12 per turn (3 waves, ~5 min)
        print(time.strftime('%F %T'),'WAIT GPU',batch,flush=True)
        rc=subprocess.run(['flock',str(E/'gpu.lock'),sys.executable,__file__,'--turn',*batch]).returncode
        print(time.strftime('%F %T'),'RELEASE GPU',rc,flush=True)
        # Give training/evaluation waiters a turn; publish snapshots elsewhere.
        time.sleep(30 if rc==0 else 60)
if __name__=='__main__':raise SystemExit(main())
