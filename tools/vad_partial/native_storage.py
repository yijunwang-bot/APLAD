"""Preserve completed checkpoints on a separate volume without changing training."""
import hashlib
import json
import os
from pathlib import Path
import shutil


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            result.update(block)
    return result.hexdigest()


def archive_completed(root, storage, completed_epoch):
    assert 0 <= completed_epoch <= 20
    source_parent = (root/'train').resolve()
    ledger_path = root/'checkpoint_archive.json'
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
    for epoch in range(1, completed_epoch+1):
        source = root/'train'/('epoch_%d.pth' % epoch)
        if not source.exists():
            continue
        target = storage/'checkpoints'/source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_symlink():
            assert source.resolve() == target.resolve() and target.is_file()
            if source.name in ledger:
                continue
            sha, size = digest(target), target.stat().st_size
        else:
            assert source.resolve().parent == source_parent
            before = source.stat()
            sha, size = digest(source), before.st_size
            assert shutil.disk_usage(target.parent).free > size+2*1024**3
            if not target.exists():
                temporary = target.with_suffix('.pth.copying')
                with source.open('rb') as incoming, temporary.open('xb') as outgoing:
                    shutil.copyfileobj(incoming, outgoing, 8*1024*1024)
                    outgoing.flush()
                    os.fsync(outgoing.fileno())
                assert digest(temporary) == sha
                os.link(temporary, target)
                temporary.unlink()
            assert target.stat().st_size == size and digest(target) == sha
            after = source.stat()
            assert (before.st_size, before.st_mtime_ns, before.st_ino) == \
                   (after.st_size, after.st_mtime_ns, after.st_ino)
            link = source.with_name(source.name+'.archive-link')
            os.symlink(str(target.resolve()), link)
            os.replace(link, source)
        ledger[source.name] = dict(original=str(source.absolute()), archive=str(target.resolve()),
                                   bytes=size, sha256=sha, observed_completed_epoch=completed_epoch)
        temporary = ledger_path.with_suffix('.tmp')
        temporary.write_text(json.dumps(ledger, indent=2))
        temporary.replace(ledger_path)


def evaluation_storage(root, storage):
    target = storage/'eval_epoch20'
    target.mkdir(parents=True, exist_ok=True)
    original = root/'eval_epoch20'
    if original.is_symlink():
        assert original.resolve() == target.resolve()
    else:
        assert not original.exists(), 'Inspect existing evaluation directory before relocating'
        os.symlink(str(target.resolve()), original, target_is_directory=True)
