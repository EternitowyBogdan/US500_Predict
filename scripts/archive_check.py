"""Independent verification of paired single-CSV WinZip volumes and recorded daily signs.

Supports exactly disk 1 (.z01) and disk 2 (.zip), classic ZIP deflate without
encryption or a trailing descriptor. Never extracts paths from archives.
"""
from pathlib import Path
from decimal import Decimal
import argparse
import csv
import hashlib
import io
import shutil
import struct
import tempfile
import zipfile
import zlib
import pandas as pd
import numpy as np
from us500.core import digest, now, require, read, save


def join_volumes(first, last, target):
    """Rebase a two-volume directory, preserving the original deflated bytes.

    Only the supported one-member format is accepted. Verify the complete
    result before creating the destination, and never replace an input.
    """
    a, b = first.stat().st_size, last.stat().st_size
    require(a > 34 and b >= 68 and a + b < 700000000, 'VOLUME_LENGTH')
    with first.open('rb') as head, last.open('rb') as tail:
        require(head.read(4) == b'PK\x07\x08', 'INVALID_FIRST_VOLUME')
        tail.seek(-22, 2)
        sig, disk, start, here, total, length, offset, comment = struct.unpack('<I4H2IH', tail.read(22))
        require((sig, disk, start, here, total, comment) == (0x06054b50, 1, 1, 1, 1, 0), 'VOLUME_COUNT')
        require(46 <= length < 200000 and offset + length + 22 == b, 'DIRECTORY_SIZE')
        tail.seek(offset)
        table = bytearray(tail.read(length))
        require(table[:4] == b'PK\x01\x02' and len(table) == length, 'DIRECTORY_SIGNATURE')
        n, extra, note, volume = struct.unpack_from('<4H', table, 28)
        require(volume == 0 and length == 46 + n + extra + note and
                struct.unpack_from('<I', table, 42)[0] == 4, 'DIRECTORY_OFFSETS')
        struct.pack_into('<I', table, 42, 0)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as temp:
            path = Path(temp) / 'assembled.zip'
            with path.open('xb') as f:
                shutil.copyfileobj(head, f, 1024 * 1024)
                tail.seek(0)
                remaining = offset
                while remaining:
                    chunk = tail.read(min(1024 * 1024, remaining))
                    require(bool(chunk), 'TRUNCATED_VOLUME')
                    f.write(chunk)
                    remaining -= len(chunk)
                f.write(table)
                f.write(struct.pack('<I4H2IH', sig, 0, 0, 1, 1, length, a - 4 + offset, 0))
            proof = original_check(first, last, path)
            with path.open('rb') as src, target.open('xb') as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
    require(digest(target) == proof['zip_hash'], 'COPY_FAILED')
    return proof


def original_check(first, last, joined):
    """Compare the deflated stream in the two input parts with the merged archive."""
    raw, packed = hashlib.sha256(), hashlib.sha256()
    with first.open('rb') as disk1, last.open('rb') as disk2:
        require(disk1.read(4) == b'PK\x07\x08', 'INVALID_FIRST_VOLUME')
        header = disk1.read(30)
        require(len(header) == 30, 'TRUNCATED_VOLUME')
        sig, _, flags, method, _, _, crc, compressed, length, n, extra = struct.unpack('<I5H3I2H', header)
        require(sig == 0x04034b50 and (flags & 9) == 0 and method == 8, 'UNSUPPORTED_ARCHIVE')
        require(0 < length < 650000000 and compressed > 0, 'SIZE_LIMIT')
        name = disk1.read(n)
        require(name.lower().endswith(b'.csv') and not any(v in name for v in (b'/', b'\\')), 'NOT_SINGLE_CSV')
        disk1.seek(extra, 1)
        remaining = compressed
        decomp = zlib.decompressobj(-15)
        size = check = 0
        for stream in (disk1, disk2):
            while remaining:
                buf = stream.read(min(1024 * 32, remaining))
                if not buf:
                    break
                packed.update(buf)
                remaining -= len(buf)
                plain = decomp.decompress(buf, length - size + 1)
                size += len(plain)
                require(size <= length and not decomp.unused_data, 'DEFLATE_LENGTH')
                raw.update(plain)
                check = zlib.crc32(plain, check)
        require(decomp.eof and remaining == 0 and size == length and check == crc, 'SOURCE_CRC')
        require(disk2.read(4) == b'PK\x01\x02', 'VOLUME_BOUNDARY')
        disk2.seek(-22, 2)
        sig, disk, start, here, total, _, _, comment = struct.unpack('<I4H2IH', disk2.read(22))
        require((sig, disk, start, here, total, comment) == (0x06054b50, 1, 1, 1, 1, 0), 'VOLUME_COUNT')
    with zipfile.ZipFile(joined) as z:
        require(len(z.infolist()) == 1, 'ARCHIVE_ENTRIES')
        entry = z.infolist()[0]
        require(entry.filename.encode('utf-8') == name and entry.CRC == crc and entry.file_size == length,
                'CSV_NOT_MATCHED')
        with z.open(entry) as csv_file:
            require(hashlib.file_digest(csv_file, 'sha256').digest() == raw.digest(), 'CSV_SHA256_MISMATCH')
    return dict(first_bytes=first.stat().st_size, last_bytes=last.stat().st_size, zip_bytes=joined.stat().st_size,
                csv_bytes=length, first_hash=digest(first), last_hash=digest(last), zip_hash=digest(joined),
                csv_hash=raw.hexdigest(), compressed_hash=packed.hexdigest(), crc32=f'{check:08x}')


def pair(input_dir, merged, out, *, join=False):
    info = {}
    if join:
        require(not merged.exists() and not out.exists(), 'NEW_OUTPUT_REQUIRED')
    operation = join_volumes if join else original_check
    for side in ('bid', 'ask'):
        ends = list(input_dir.glob('*-' + side + '-*.zip'))
        require(len(ends) == 1, 'AMBIGUOUS_SIDES')
        last = ends[0]
        info[side] = operation(last.with_suffix('.z01'), last, merged / last.name)
    save(out, dict(utc=now(), checks=info, status='MATCH'))


def endpoints(archive, starts, ends):
    """Parse UTC milliseconds and decimal prices directly, independently of pandas CSV intake."""
    opened, closed = {}, {}
    stamp = -1
    count = 0
    with zipfile.ZipFile(archive) as z, z.open(z.infolist()[0]) as stream:
        reader = csv.reader(io.TextIOWrapper(stream, encoding='utf-8-sig', newline=''))
        fields = next(reader)
        ts, o, c = [fields.index(x) for x in ('timestamp', 'open', 'close')]
        for row in reader:
            t = int(row[ts])
            require(t > stamp and t % 60000 == 0, 'INDEPENDENT_CLOCK')
            stamp = t
            count += 1
            if t in starts:
                opened[t] = Decimal(row[o])
            if t in ends:
                closed[t] = Decimal(row[c])
    return opened, closed, count


def verify_daily(lab, merged, details, out):
    require((lab / 'test/receipt.json').is_file(), 'WAIT_UNTIL_FINAL')
    calendar = pd.concat([pd.read_csv(lab/'data'/part/'calendar.csv', index_col='date', parse_dates=['date'])
                          for part in ('development', 'sealed')])
    original = read(details)['checks']
    inputs = read(lab/'data/audit.json')['inputs']
    starts = [int(pd.Timestamp(str(i.date())+' 09:30', tz='America/New_York').value//1000000)
              for i in calendar.index]
    ends = [int((pd.Timestamp(str(i.date()) + (' 12:59' if s else ' 15:59'), tz='America/New_York')).value//1000000)
            for i, s in calendar.early_close.items()]
    values = {}
    for side in ('bid', 'ask'):
        files = list(merged.glob('*-' + side + '-*.zip'))
        require(len(files) == 1 and digest(files[0]) == original[side]['zip_hash']
                and inputs[side+'_sha256'] == [digest(files[0])], 'SOURCE_CHANGED')
        opened, closed, n = endpoints(files[0], set(starts), set(ends))
        require(n == inputs[side]['rows'], 'DIFFERENT_ROWS')
        values[side] = [closed[b] - opened[a] if a in opened and b in closed else None
                        for a,b in zip(starts, ends, strict=True)]
    y = []
    for bid,ask in zip(values['bid'], values['ask'], strict=True):
        if bid is None or ask is None:
            y.append(np.nan)
        else:
            change = round((bid + ask) / 2, 6)
            y.append(int(change > 0) - int(change < 0))
    labels = pd.read_parquet(lab/'test/stage/labels.parquet')
    require(labels.index.equals(calendar.index), 'DIFFERENT_SESSIONS')
    np.testing.assert_equal(labels.y.to_numpy(float), np.array(y, dtype=float))
    require(np.array_equal(labels.eligible.to_numpy(), np.isfinite(y)), 'ELIGIBILITY')
    save(out, dict(utc=now(), input=digest(details), labels=digest(lab/'test/stage/labels.parquet'),
                   scheduled=len(y), eligible=int(np.isfinite(y).sum()), different=0, status='MATCH'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--parts', type=Path)
    p.add_argument('--join', action='store_true', help='Create a new --merged directory from the two pairs.')
    p.add_argument('--merged', type=Path, required=True)
    p.add_argument('--receipt', type=Path, required=True)
    p.add_argument('--run', type=Path)
    p.add_argument('--audit', type=Path)
    args = p.parse_args()
    if (args.join and not args.parts) or bool(args.run) != bool(args.audit) or not (args.parts or args.run):
        p.error('Provide --parts [--join] and/or both --run and --audit')
    if args.parts:
        pair(args.parts, args.merged, args.receipt, join=args.join)
    if args.run and args.audit:
        verify_daily(args.run, args.merged, args.receipt, args.audit)
    print('MATCH')
