"""Write golden/tensor_index.json: shape, dtype, byte length and CRC-32 (IEEE, first 65536
bytes) of every tensor in the checkpoint. Oracle for the Rust loader. Standard library only.

    python3 tools/tensor_checksums.py <model_dir> golden/tensor_index.json
"""
import glob, json, struct, sys, zlib

def main():
    model_dir, out = sys.argv[1], sys.argv[2]
    index = {}
    for path in sorted(glob.glob(f"{model_dir}/model-*.safetensors")):
        with open(path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(n))
            base = 8 + n
            for name, meta in header.items():
                if name == "__metadata__":
                    continue
                begin, end = meta["data_offsets"]
                fh.seek(base + begin)
                head = fh.read(min(end - begin, 65536))
                index[name] = {"shard": path.rsplit("/", 1)[1], "dtype": meta["dtype"], "shape": meta["shape"],
                               "nbytes": end - begin, "crc32_head": zlib.crc32(head)}
    json.dump(index, open(out, "w"), indent=0, sort_keys=True)
    print(len(index), "tensors")

if __name__ == "__main__":
    main()
