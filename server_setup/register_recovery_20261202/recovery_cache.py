"""Bounded, byte-preserving local cache for immutable LasHeR source files."""
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import tempfile


class ImageCache:
    def __init__(self, root, limit=8*1024**3, min_free=32*1024**3):
        self.root = Path(root)
        self.limit = limit
        self.min_free = min_free
        self.root.mkdir(parents=True, exist_ok=True)

    def _adjust(self, delta, reserve=False):
        with (self.root/'budget.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            counter = self.root/'reserved_bytes'
            used = int(counter.read_text()) if counter.exists() else 0
            if reserve and (used+delta > self.limit or shutil.disk_usage(self.root).free < self.min_free):
                return False
            used = max(0, used+delta)
            fd, name = tempfile.mkstemp(prefix='budget-', dir=str(self.root))
            with os.fdopen(fd, 'w') as output:
                output.write(str(used))
            os.replace(name, counter)
            return True

    def path(self, source):
        source = Path(source)
        key = hashlib.sha256(str(source).encode()).hexdigest()
        destination = self.root/(key+source.suffix)
        if destination.is_file():
            return str(destination)
        # Source metadata is touched only on cache misses; hits stay entirely local.
        with source.open('rb') as stream:
            size = os.fstat(stream.fileno()).st_size
            if not self._adjust(size, reserve=True):
                return str(source)
            temporary = None
            try:
                fd, temporary = tempfile.mkstemp(prefix=key+'-', suffix='.partial', dir=str(self.root))
                with os.fdopen(fd, 'wb') as output:
                    shutil.copyfileobj(stream, output)
                if Path(temporary).stat().st_size != size:
                    raise IOError('Source size changed while caching '+str(source))
                os.replace(temporary, destination)
                return str(destination)
            except BaseException:
                if temporary and Path(temporary).exists():
                    Path(temporary).unlink()
                self._adjust(-size)
                raise


def cached_sequence_info(self, sequence):
    if not hasattr(self, '_recovery_annotations'):
        self._recovery_annotations = {}
    if sequence not in self._recovery_annotations:
        self._recovery_annotations[sequence] = self._recovery_original_info(sequence)
    # Preserve the original independent-return behavior; callers cannot mutate the cache.
    return {key: value.clone() for key, value in self._recovery_annotations[sequence].items()}


def cached_frame_path(self, sequence, frame):
    rgb, thermal = self._recovery_original_paths(sequence, frame)
    if not hasattr(self, '_recovery_images'):
        self._recovery_images = ImageCache(os.environ['REGISTER_IMAGE_CACHE'])
    try:
        return self._recovery_images.path(rgb), self._recovery_images.path(thermal)
    except OSError:
        # Cache is optional; failure to populate it must not alter the source images.
        return rgb, thermal


def install_lasher_cache(cls):
    if hasattr(cls, '_recovery_original_info'):
        return
    cls._recovery_original_info = cls.get_sequence_info
    cls._recovery_original_paths = cls._get_frame_path
    cls.get_sequence_info = cached_sequence_info
    cls._get_frame_path = cached_frame_path
