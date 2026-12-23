"""Create image indices explicitly on CPU and verify them before training."""
import json
import os
from pathlib import Path
from train.configuration import canonical, file_sha


def load_readable_items(config):
    name = config.get("readable_index")
    if not name:
        if config.get("require_readable_index"):
            raise ValueError("A completed, pinned CPU readable-image index is required")
        return None
    path = Path(name).resolve(strict=True)
    expected = config.get("readable_index_sha256")
    if not isinstance(expected, str) or len(expected) != 64 or file_sha(path) != expected:
        raise ValueError("Readable-index header byte SHA256 differs from the explicit configuration")
    manifest = json.loads(path.read_text())
    if (manifest.get("kind") != "AIR_READABLE_IMAGE_INDEX_V1" or manifest.get("completed") is not True
            or manifest.get("replacement_enabled") is not False
            or manifest.get("sha256") != canonical({k: v for k, v in manifest.items() if k != "sha256"})):
        raise ValueError("Incomplete or unsealed readable-image audit")
    decoder = Path(__file__).resolve().with_name("image_io.py")
    if manifest.get("decoder_sha256") != file_sha(decoder):
        raise ValueError("Audit and training must use the exact same image decoder")
    items_path = (path.parent / manifest["items_file"]).resolve(strict=True)
    if items_path.parent != path.parent or file_sha(items_path) != manifest["items_sha256"]:
        raise ValueError("Readable-index items identity mismatch")
    allowed = {d["name"]: (str(Path(d["path"]).resolve(strict=True)), d.get("label_type", "unknown"))
               for d in config["datasets"]}
    items = []
    with items_path.open() as stream:
        for line in stream:
            item = json.loads(line)
            root, label = allowed[item["dataset"]]
            if os.path.commonpath((root, os.path.abspath(item["file_path"]))) != root or item["label_type"] != label:
                raise ValueError("Readable index contains an image outside the configured dataset")
            items.append({key: item[key] for key in ("dataset", "file_path", "label_type")})
    if not items or len(items) != manifest["readable_count"]:
        raise ValueError("Readable-index image count mismatch")
    return items


def bind_indices(config, directory):
    """Pin the two local index headers in the effective training configuration."""
    directory = Path(directory).resolve(strict=True)
    for split, key in (("train", "train_data"), ("val", "valid_data")):
        path = directory / f"{split}.json"
        digest = path.with_suffix(".json.sha256").read_text().strip()
        if file_sha(path) != digest:
            raise ValueError(f"Modified image index: {path}")
        header = json.loads(path.read_text())
        if header["split"] != split or header["readable_count"] < config[key].get("max_valid_num", 1):
            raise ValueError(f"Wrong split or too few images in {path}")
        config[key].update(readable_index=str(path), readable_index_sha256=digest,
                           datasets=[{"name": split, "path": header["root"], "weight": 1.0, "label_type": "normal"}])


def build_index(root, split, directory, extensions):
    """Decode each candidate once and publish a header only for a complete scan."""
    from train.image_io import read_image

    rows = directory / f"{split}.jsonl"
    count = 0
    with rows.open("x", encoding="utf-8") as stream:
        for path in sorted(root.rglob("*")):
            if path.suffix.lower() not in extensions or not path.is_file():
                continue
            if not path.resolve(strict=True).is_relative_to(root):
                raise ValueError(f"Image resolves outside {root}: {path}")
            try:
                read_image(path)
            except Exception as error:
                raise ValueError(f"Cannot decode {path}") from error
            item = {"dataset": split, "file_path": str(path), "label_type": "normal"}
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
            count += 1
    if not count:
        raise ValueError(f"No supported images under {root}")
    header = {"kind": "AIR_READABLE_IMAGE_INDEX_V1", "completed": True, "replacement_enabled": False,
              "split": split, "root": str(root), "items_file": rows.name, "items_sha256": file_sha(rows),
              "decoder_sha256": file_sha(Path(__file__).with_name("image_io.py")), "readable_count": count}
    header["sha256"] = canonical(header)
    path = rows.with_suffix(".json")
    path.write_text(json.dumps(header, indent=2) + "\n")
    path.with_suffix(".json.sha256").write_text(file_sha(path) + "\n")
    print(f"{split}: {count:,} images")


def main():
    import argparse
    import tempfile

    parser = argparse.ArgumentParser(description="Create verified training and validation indices on CPU.")
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--val", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the two indices")
    args = parser.parse_args()
    train, val = args.train.resolve(strict=True), args.val.resolve(strict=True)
    if not train.is_dir() or not val.is_dir() or train.is_relative_to(val) or val.is_relative_to(train):
        parser.error("Provide two separate non-overlapping image directories")
    if args.output.exists():
        parser.error("Choose a new index directory")
    common = json.loads((Path(__file__).resolve().parents[1] / "configs/common.json").read_text())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        directory = Path(tmp) / "index"
        directory.mkdir()
        for split, root, key in (("train", train, "train_data"), ("val", val, "valid_data")):
            build_index(root, split, directory, {ext.lower() for ext in common[key]["accept_image_format"]})
        directory.rename(args.output)
    print(f"Use --data {args.output.resolve()}")


if __name__ == "__main__":
    main()
