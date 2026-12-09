import sys, importlib.util, time
sys.path.insert(0, '/var/tmp/realism-94445/real2/pylib')
import h5py, numpy as np
spec = importlib.util.spec_from_file_location('rz', '/var/tmp/realism-94445/real2/tools/rzhttp.py'); rz = importlib.util.module_from_spec(spec); spec.loader.exec_module(rz)
rz.HttpFile.BLOCK = 1 << 20; rz.HttpFile.NCACHE = 256
hf = rz.HttpFile(sys.argv[1])
f = h5py.File(hf, 'r')
print('root', list(f.keys()), dict(f.attrs), flush=True)
print('ovc', list(f['ovc'].keys()), flush=True)
for p in ['ovc/left/data', 'ovc/ts', 'ovc/imu/accel', 'ovc/imu/omega', 'ovc/imu/ts']:
    d = f[p]; print(p, d.shape, d.dtype, d.chunks, d.compression, d.compression_opts, flush=True)
for g in ['ovc/left/calib', 'ovc/imu/calib']:
    for k in f[g].keys(): print(g, k, f[g][k][()], flush=True)
ts = f['ovc/ts'][:]; print('ts', ts[:5], np.median(np.diff(ts)), ts[-1] - ts[0], flush=True)
it = f['ovc/imu/ts'][:]; print('imu ts', it[:3], np.median(np.diff(it)), flush=True)
t0 = time.time(); b0 = hf.bytes; im = f['ovc/left/data'][100]; print('one frame', im.shape, im.dtype, im.mean(), hf.bytes - b0, 'bytes', time.time() - t0, 's', flush=True)
print('total bytes', hf.bytes)
