"""Durable offline training artifacts, independent of browser state and checkouts."""
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
import hashlib
import json
import os
import shutil
import tempfile
import uuid


def file_digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def relative_path(value):
    path = PurePosixPath(value)
    if not value or '\\' in value or ':' in value or path.is_absolute() or any(p in ('..', '.') for p in value.split('/')):
        raise ValueError(f'Unsafe relative path: {value}')
    return Path(*path.parts)


def atomic_json(path, value):
    path = Path(path)
    data = json.dumps(value, indent=2, allow_nan=False).encode('utf8')
    handle, temporary = tempfile.mkstemp(prefix='.pending-', dir=path.parent)
    try:
        with os.fdopen(handle, 'wb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextmanager
def project_lock(root):
    """OS-owned lock releases when a process exits, including abnormal exits."""
    with (Path(root) / '.project.lock').open('a+b') as stream:
        stream.seek(0, 2)
        if stream.tell() == 0:
            stream.write(b'0')
            stream.flush()
        stream.seek(0)
        if os.name == 'nt':
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            stream.seek(0)
            if os.name == 'nt':
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def inventory(root):
    files = {}
    for path in sorted(Path(root).rglob('*')):
        if path.is_symlink():
            raise ValueError(f'Symlink not allowed in archive: {path}')
        if path.is_file():
            name = path.relative_to(root).as_posix()
            if name == '.project.lock' or name.startswith('.staging/'):
                continue
            files[name] = {'sha256': file_digest(path), 'bytes': path.stat().st_size}
    return files


class TrainingProject:
    def __init__(self, root):
        self.root = Path(root).resolve()
        if 'worktrees' in [p.lower() for p in self.root.parts] or any((p / '.git').exists() for p in (self.root, *self.root.parents)):
            raise ValueError('Training data must be outside Git checkouts and managed worktrees')
        self.root.mkdir(parents=True, exist_ok=True)
        with project_lock(self.root):
            marker = self.root / 'project.json'
            if not marker.exists():
                atomic_json(marker, {'schema_version': 1, 'project_id': str(uuid.uuid4()), 'storage': 'filesystem', 'manual_keypoint_labeling': False})
            self.project = json.loads(marker.read_text())
            if self.project['schema_version'] != 1:
                raise ValueError('Unsupported project schema')

    def publish(self, collection, version, sources, metadata):
        if collection not in ('assets', 'datasets', 'runs', 'evaluations'):
            raise ValueError('Unknown artifact collection')
        if len(relative_path(version).parts) != 1 or not sources:
            raise ValueError('A version name and files are required')
        target = self.root / collection / version
        with project_lock(self.root):
            if target.exists():
                raise FileExistsError(target)
            staging_root = self.root / '.staging'
            staging_root.mkdir(exist_ok=True)
            staging = Path(tempfile.mkdtemp(prefix='version-', dir=staging_root))
            try:
                for name, source in sources.items():
                    destination = staging / relative_path(name)
                    if name == 'manifest.json':
                        raise ValueError('manifest.json is reserved')
                    source = Path(source)
                    if source.is_symlink() or not source.is_file():
                        raise ValueError(f'Expected regular file: {source}')
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, destination)
                    with destination.open('r+b') as stream:
                        os.fsync(stream.fileno())
                manifest = {'schema_version': 1, 'project_id': self.project['project_id'], 'collection': collection, 'version': version, 'metadata': metadata, 'files': inventory(staging)}
                atomic_json(staging / 'manifest.json', manifest)
                target.parent.mkdir(exist_ok=True)
                staging.rename(target)
            finally:
                if staging.exists():
                    shutil.rmtree(staging)
        self.verify(collection, version)
        return target

    def verify(self, collection, version):
        target = self.root / relative_path(collection) / relative_path(version)
        manifest = json.loads((target / 'manifest.json').read_text())
        actual = inventory(target)
        actual.pop('manifest.json')
        if manifest['project_id'] != self.project['project_id'] or manifest['collection'] != collection or manifest['version'] != version or actual != manifest['files']:
            raise ValueError(f'Artifact integrity failure: {target}')
        return manifest

    def backup(self, destination):
        destination = Path(destination).resolve()
        if destination == self.root or self.root in destination.parents:
            raise ValueError('Backup must be outside the project')
        with project_lock(self.root):
            if destination.exists():
                raise FileExistsError(destination)
            for collection in ('assets', 'datasets', 'runs', 'evaluations'):
                for manifest in (self.root / collection).glob('*/manifest.json'):
                    self.verify(collection, manifest.parent.name)
            files = inventory(self.root)
            destination.mkdir(parents=True)
            for name in files:
                target = destination / relative_path(name)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(self.root / relative_path(name), target)
            if inventory(destination) != files:
                raise ValueError('Backup verification failed')
            atomic_json(destination / 'backup-manifest.json', {'schema_version': 1, 'project_id': self.project['project_id'], 'files': files})
        return destination

    @classmethod
    def restore(cls, backup, destination):
        backup = Path(backup).resolve()
        destination = Path(destination).resolve()
        manifest = json.loads((backup / 'backup-manifest.json').read_text())
        actual = inventory(backup)
        actual.pop('backup-manifest.json')
        if actual != manifest['files']:
            raise ValueError('Backup integrity failure')
        if destination.exists():
            raise FileExistsError(destination)
        if 'worktrees' in [p.lower() for p in destination.parts] or any((p / '.git').exists() for p in (destination, *destination.parents)):
            raise ValueError('Restore must be outside checkouts')
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix='.restore-', dir=destination.parent))
        try:
            for name in manifest['files']:
                target = staging / relative_path(name)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(backup / relative_path(name), target)
            if inventory(staging) != manifest['files']:
                raise ValueError('Restored content differs from backup')
            staging.rename(destination)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        return cls(destination)
