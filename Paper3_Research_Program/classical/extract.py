"""Stream the classical member from the fixed V1 CKP archive. No solver."""
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import sys
import tarfile
from time import process_time, monotonic
import zlib

from reports import DENSITIES, IDS

START = 910022
STORED = 5354696719
SIZE = 5353065454
CRC = 0x4305e18e
STEP = 64 << 20
BLOCK = 1 << 20
KEYS = tuple(sorted((d, n, i) for d in DENSITIES for n in IDS for i in IDS[n]))
LETTERS = 'CPDWB'
WANTED = {f'CKP_Classical_Instances/{d}/{a}_{i}_{n}_{d}.txt': f'{d}_{n}_{i}_{a}'
          for d, n, i in KEYS for a in LETTERS}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def manifest(lines):
    """Use every successful transfer receipt, in original order, including across resumes."""
    rows = []
    finished = False
    for line in lines:
        parts = line.split()
        if not parts:
            continue
        require(not finished, 'trailing records')
        if parts == ['TRANSFER_COMPLETE', str(STORED)]:
            finished = True
            continue
        if parts[1:3] == ['fetch', 'failure'] or parts[1:2] == ['retained']:
            continue  # No replacement for the original digest.
        require(len(parts) == 6, 'unexpected receipt')
        name, lo, hi, size, checksum, elapsed = parts
        offset = len(rows)*STEP
        count = min(STEP, STORED-offset)
        require(count > 0 and name == f'{len(rows):04d}.part', 'receipt index')
        require((int(lo), int(hi), int(size)) == (START+offset, START+offset+count-1, count),
                'receipt range')
        require(re.fullmatch('[0-9a-f]{64}', checksum), 'checksum format')
        rows.append((name, count, checksum))
    require(finished and sum(row[1] for row in rows) == STORED, 'incomplete transfer')
    return rows


def inflate(pieces, rows, size=SIZE, crc=CRC):
    """Yield only the ZIP member body. Require exact raw-DEFLATE and file boundaries."""
    decoder = zlib.decompressobj(-15)
    length = check = 0
    for filename, count, expected in rows:
        path = pieces / filename
        require(path.is_file() and not path.is_symlink() and path.stat().st_size == count, filename)
        h = sha256()
        seen = 0
        with path.open('rb') as stream:
            while data := stream.read(BLOCK):
                h.update(data)
                seen += len(data)
                while data:
                    require(not decoder.eof, 'bytes after deflate end')
                    out = decoder.decompress(data, BLOCK)
                    data = decoder.unconsumed_tail
                    require(not decoder.unused_data, 'trailing deflate input')
                    if out:
                        length += len(out)
                        require(length <= size, 'member too large')
                        check = zlib.crc32(out, check)
                        yield out
        require(seen == count and h.hexdigest() == expected, 'piece mismatch ' + filename)
    require(decoder.eof and length == size and check == crc, 'member truncated or CRC mismatch')


class Reader(io.RawIOBase):
    """Bridge the bounded generator to gzip without materializing the member."""

    def __init__(self, blocks):
        self.blocks = iter(blocks)
        self.left = memoryview(b'')
        self.done = False

    def readable(self):
        return True

    def readinto(self, buf):
        if not self.left:
            self.left = memoryview(next(self.blocks, b''))
            if not self.left:
                self.done = True
        used = min(len(buf), len(self.left))
        buf[:used] = self.left[:used]
        self.left = self.left[used:]
        return used


class StrictInfo(tarfile.TarInfo):
    @classmethod
    def fromtarfile(cls, archive):
        # TarFile.next normally treats a bad checksum after the first member
        # like an end block. Accept only the actual all-zero header.
        try:
            return super().fromtarfile(archive)
        except tarfile.EOFHeaderError:
            raise
        except tarfile.HeaderError as error:
            raise ValueError('malformed or absent tar end block') from error


def collect(blocks, target, wanted=WANTED):
    """A directory without a seal is unusable. Never extract an archive pathname."""
    target.mkdir(mode=0o700, exist_ok=False)
    found = {}
    raw = Reader(blocks)
    with io.BufferedReader(raw, buffer_size=BLOCK) as compressed, \
            gzip.GzipFile(fileobj=compressed, mode='rb') as stream, \
            tarfile.open(fileobj=stream, mode='r|', bufsize=BLOCK, tarinfo=StrictInfo) as archive:
        for member in archive:
            if member.name not in wanted:
                continue
            safe = wanted[member.name]
            require(safe not in found and member.type in (tarfile.REGTYPE, tarfile.AREGTYPE)
                    and member.sparse is None and 0 < member.size <= 16*BLOCK, member.name)
            with archive.extractfile(member) as part:
                body = part.read()
            require(len(body) == member.size, 'short selection')
            with (target / safe).open('xb') as out:
                out.write(body)
            found[safe] = sha256(body).hexdigest()
        # tarfile stops at the first empty header. Drain its read-ahead *and*
        # gzip footer before trusting any byte, including files near the start.
        padding = 0
        while tail := archive.fileobj.read(BLOCK):
            require(not tail.strip(b'\0'), 'unexpected trailing tar content')
            padding += len(tail)
        require(padding >= 512 and padding % 512 == 0, 'missing second end block')
        require(compressed.read(1) == b'' and raw.done, 'unfinished stream')
    require(len(found) == len(wanted) and set(found) == set(wanted.values()), 'incomplete roster')
    return found


def stage(log, pieces, target, expected):
    started, clock = process_time(), monotonic()
    data = log.read_bytes()
    require(sha256(data).hexdigest() == expected, 'receipt digest changed')
    rows = manifest(data.decode('utf8').splitlines())
    require(len(WANTED) == 60 and len(KEYS) == 12 and len(rows) == 80, 'fixed roster')
    found = collect(inflate(pieces, rows), target)
    receipt = dict(files=found, chunks=len(rows), stored=STORED, size=SIZE,
                   crc32=f'{CRC:08x}', log_sha256=expected,
                   cpu_seconds=process_time()-started, wall_seconds=monotonic()-clock)
    with (target / 'seal.json').open('x') as out:
        json.dump(receipt, out, sort_keys=True)
    print('EXTRACTION_OK', digest(target / 'seal.json'), flush=True)
    print('DONE classical extraction', flush=True)


if __name__ == '__main__':
    # One serial scheduleurm item from a clean stage directory.
    require(len(sys.argv) == 5 and sys.argv[2:] == ['0', '1', '1'], 'expected digest 0 1 1')
    stage(Path('transfer.log'), Path('../pieces'), Path('selected'), sys.argv[1])
