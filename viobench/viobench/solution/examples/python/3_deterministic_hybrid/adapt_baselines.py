"""Refresh full/lite snapshots and register unchanged-weight baseline adaptation."""
import json
from pathlib import Path
from baseline_compatibility import digest

HERE = Path(__file__).resolve().parent


def main():
    from prepare import NAMES, generate
    from lite_profile import generate as generate_lite
    for profile, filename in [('full', 'solution.cpp'), ('lite', 'solution_lite.cpp')]:
        root = HERE if profile == 'full' else HERE/'lite'
        canonical = HERE.parent/'2_deterministic'/filename
        snapshot = root/'base/solution.cpp'
        archived = root/'base/previous_solution.cpp'
        if not archived.exists():
            if snapshot.read_bytes() == canonical.read_bytes():
                raise RuntimeError('Previous training baseline must be archived before replacing the snapshot')
            archived.write_bytes(snapshot.read_bytes())
        snapshot.write_bytes(canonical.read_bytes())
        (generate if profile == 'full' else generate_lite)()
        old, new = digest(archived), digest(canonical)
        models = {}
        for name in NAMES:
            directory = root/'models'/name
            info = json.loads((directory/'training.json').read_text())
            if info['base_sha256'] == new:
                continue  # Fresh training already targets this baseline.
            if info['base_sha256'] != old or info.get('public_episodes_used') is not False:
                raise RuntimeError(f'Unexpected training baseline for {profile}/{name}')
            models[name] = dict(trained_base_sha256=old, weights_sha256=digest(directory/'weights.h'),
                                training_metadata_sha256=digest(directory/'training.json'),
                                method='unchanged weights; matching network dimensions, normalization and hook feature units',
                                retrained=False, accuracy_on_new_baseline='not established')
        manifest = dict(profile=profile, canonical_source=str(canonical.relative_to(HERE.parent)),
                        trained_snapshot='base/previous_solution.cpp', trained_snapshot_sha256=old,
                        inference_base_sha256=new, models=models,
                        historical_reports='Predate this adaptation; use a fresh benchmark output directory')
        (root/'baseline_compatibility.json').write_text(json.dumps(manifest, indent=2)+'\n')
        print(f'{profile}: generated current estimator; retained weights for {len(models)} adapted models')


if __name__ == '__main__':
    main()
