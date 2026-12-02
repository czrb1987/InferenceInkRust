"""Rewrite a checkpoint directory so that the tensor data of every safetensors shard starts at a multiple of 16 bytes.

    python3 tools/realign_safetensors.py <src_dir> <dst_dir>

The engine maps a shard into Metal without copying only when its data starts at an offset divisible by 4; a shard
that does not is read into memory instead (D-005), which for a whole checkpoint costs its full size in RAM. The
safetensors format allows the JSON header to be padded with spaces, so the fix changes no tensor byte: the header is
padded, the data is copied as it is. Small files are copied; nothing in <src_dir> is modified."""
import os, shutil, struct, sys

ALIGN = 16
src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=False)
for name in sorted(os.listdir(src)):
    a, b = os.path.join(src, name), os.path.join(dst, name)
    if not os.path.isfile(a):
        continue
    if not name.endswith(".safetensors"):
        shutil.copyfile(a, b)
        continue
    with open(a, "rb") as f, open(b, "wb") as g:
        (n,) = struct.unpack("<Q", f.read(8))
        header = f.read(n)
        pad = (-(8 + n)) % ALIGN
        g.write(struct.pack("<Q", n + pad))
        g.write(header + b" " * pad)
        shutil.copyfileobj(f, g, 64 << 20)
    print(f"{name}: header {n} -> {n + pad} bytes, data starts at {8 + n + pad}")
