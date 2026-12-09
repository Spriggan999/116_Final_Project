"""throughput of the loader: bench_loader.py [index] [workers ...]"""
import sys, time
sys.path.insert(0, '/var/tmp/realism-94445/enc/lib')
import dataset as D
if __name__ == '__main__':
    name = sys.argv[1] if len(sys.argv) > 1 else 'smoke'
    for w in [int(v) for v in sys.argv[2:]] or [8]:
        for size in ((240, 320), (120, 160)):
            dl = D.make_loader(name, 'train', size=size, batch_size=32, workers=w, balance='domain')
            it = iter(dl); [next(it) for _ in range(8)]; t = time.time(); n = 0
            for _ in range(30):
                n += next(it)['img0'].shape[0]
            print(f'{name} size {size} workers {w}: {n / (time.time() - t):.0f} samples/s', flush=True)
            del it, dl
