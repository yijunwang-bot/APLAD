"""Read training JPEG bytes into the OS page cache; never decode or transform."""
import hashlib
import json
import os
from pathlib import Path
import pickle
import time


def paths_for(infos, image_root):
    root = Path(os.path.abspath(image_root))
    paths = sorted({Path(os.path.abspath(cam['data_path']))
                    for row in infos for cam in row['cams'].values()})
    for path in paths:
        path.relative_to(root)
        if path.suffix.lower() not in ('.jpg', '.jpeg'):
            raise ValueError('Only original training JPEG paths are accepted')
    return paths


def main():
    os.sched_setaffinity(0, range(10))
    root = Path('activead_native_attempt_20261229')
    out = root/'diagnostics/image_read_ahead.json'
    assert not out.exists(), 'Do not repeat or overwrite this measurement'
    source = Path('inputs/m0/train.pkl')
    checksum = hashlib.sha256(source.read_bytes()).hexdigest()
    assert checksum == json.loads((root/'protocol.json').read_text())['train_sha']
    with source.open('rb') as stream:
        infos = pickle.load(stream)['infos']
    assert len(infos) == 2813
    files = paths_for(infos, 'data/nuscenes/samples')
    began, total, failures = time.perf_counter(), 0, []
    for index, path in enumerate(files):
        try:
            before = path.stat()
            count = 0
            with path.open('rb') as stream:
                for block in iter(lambda: stream.read(1024*1024), b''):
                    count += len(block)
            after = path.stat()
            assert count == before.st_size > 0
            assert (before.st_size, before.st_mtime_ns, before.st_ino) == \
                   (after.st_size, after.st_mtime_ns, after.st_ino)
            total += count
        except (OSError, AssertionError) as error:
            failures.append(dict(path=str(path), error=repr(error)))
        if (index+1) % 2000 == 0:
            print('READ_AHEAD', index+1, '/', len(files), 'failed', len(failures), flush=True)
    assert hashlib.sha256(source.read_bytes()).hexdigest() == checksum
    report = dict(training_sha=checksum, unique_training_images=len(files), bytes_read=total,
                  failures=failures, seconds=time.perf_counter()-began,
                  cpu_affinity=sorted(os.sched_getaffinity(0)),
                  decoded_images=0, model_calls=0, optimizer_updates=0,
                  training_process_modified=False, raw_file_content_modified=False,
                  limitations=['OS page cache residency is not guaranteed',
                               'No decoded image/augmentation/feature cache is installed',
                               'IO warming does not establish deterministic CUDA equivalence'])
    out.write_text(json.dumps(report, indent=2))
    print('NATIVE_READ_AHEAD_DONE', report, flush=True)
    if failures:
        raise SystemExit('Some image reads failed; training was not restarted')


if __name__ == '__main__':
    main()
