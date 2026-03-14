#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Create an oversampled YOLO dataset directory + data.yaml for Ultralytics YOLO.
- Scan original train images/labels (YOLO txt).
- Compute class frequencies (presence-based or instance-based).
- Compute per-image repeat factors.
- Materialize repeated samples into a new folder via copy or link.
- Emit data_oversampled.yaml for training.

Classes are assumed to be 0:car, 1:motorcycle, 2:person, 3:hov by default (configurable).
"""

import os
import sys
import math
import argparse
import shutil
from collections import defaultdict, Counter
from pathlib import Path

NAMES_DEFAULT = ["car", "motorcycle", "person", "hov"]
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

def list_images(img_dir: Path):
    return sorted([p for p in img_dir.rglob("*") if p.suffix.lower() in IMG_EXTS])

def read_yolo_labels(label_path: Path):
    # YOLO txt: cls cx cy w h (per line). Return list of class ids (int).
    if not label_path.exists():
        return []
    cls_ids = []
    with open(label_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            try:
                cid = int(float(parts[0]))
                cls_ids.append(cid)
            except Exception:
                continue
    return cls_ids

def gather_stats(train_img_dir: Path, train_label_dir: Path, num_classes: int):
    images = list_images(train_img_dir)
    per_img_counts = []  # Counter per image
    img_presence = defaultdict(int)  # for presence frequency
    inst_count = defaultdict(int)    # for instance frequency
    valid_image_entries = []

    for img in images:
        # infer label relative path by replacing folder root + extension
        rel = img.relative_to(train_img_dir)
        lbl = (train_label_dir / rel).with_suffix(".txt")
        cls_ids = read_yolo_labels(lbl)
        cnt = Counter(cls_ids)
        # skip images with no labels?
        # we keep them with empty Counter (rep=1 later)
        per_img_counts.append(cnt)
        valid_image_entries.append((img, lbl))
        # presence
        for c in set(cnt.keys()):
            img_presence[c] += 1
        # instances
        for c, k in cnt.items():
            inst_count[c] += k

    N_images = len(valid_image_entries)
    N_instances = sum(inst_count.values())
    return valid_image_entries, per_img_counts, img_presence, inst_count, N_images, N_instances

def compute_repeat_factors(
    per_img_counts,
    img_presence, inst_count, N_images, N_instances,
    num_classes,
    mode="instance_max",
    thresh=0.005,
    alpha=0.5,
    beta=0.5,
    max_repeat=5.0
):
    # class frequency
    if mode == "presence":
        f = {c: (img_presence.get(c, 0) / max(1, N_images)) for c in range(num_classes)}
        r = {c: (max(1.0, math.sqrt(thresh / f[c])) if f[c] > 0 else max_repeat) for c in f}
    else:
        f = {c: (inst_count.get(c, 0) / max(1, N_instances)) for c in range(num_classes)}
        r = {c: (max(1.0, (thresh / f[c]) ** alpha) if f[c] > 0 else max_repeat) for c in f}

    # clamp
    for c in r:
        r[c] = min(r[c], max_repeat)

    rep_factors = []
    for cnt in per_img_counts:
        if not cnt:
            rep_factors.append(1.0)
            continue
        if mode in ("presence", "instance_max"):
            rep = max(r[c] for c in cnt.keys())
        elif mode == "instance_sum":
            val = 0.0
            for c, k in cnt.items():
                val += r[c] * (k ** beta)
            rep = min(max(val, 1.0), max_repeat)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        rep_factors.append(rep)
    return rep_factors, f, r

def safe_link_or_copy(src: Path, dst: Path, link: str):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    if link == "auto":
        # try hardlink, fallback to copy on failure
        try:
            os.link(src, dst)
            return "hardlink"
        except Exception:
            shutil.copy2(src, dst)
            return "copy"
    elif link == "hard":
        os.link(src, dst)
        return "hardlink"
    elif link == "symlink":
        # symlink keeps relative?
        try:
            rel = os.path.relpath(src, dst.parent)
            os.symlink(rel, dst)
        except Exception:
            os.symlink(src, dst)
        return "symlink"
    else:
        shutil.copy2(src, dst)
        return "copy"

def materialize_oversampled_set(
    entries, per_img_counts, rep_factors,
    out_root: Path,
    names,
    link="auto"
):
    """
    entries: list of (img_path, lbl_path)
    Create out_root/{images,labels} with repeated items, using suffixes to avoid name collisions.
    Returns list of created image paths (for sanity printing).
    """
    out_img = out_root / "images" / "train"
    out_lbl = out_root / "labels" / "train"
    created = []
    mode_used = None
    for i, ((img, lbl), cnt, rep) in enumerate(zip(entries, per_img_counts, rep_factors)):
        # stochastic rounding around rep (like detectron2), but simpler deterministic:
        base = int(math.floor(rep))
        frac = rep - base
        repeat = base + (1 if frac > 0 and (hash((img.as_posix(), i)) % 1000)/1000.0 < frac else 0)
        repeat = max(1, repeat)

        stem = img.stem
        ext = img.suffix.lower()

        # copy/link label once per repeat with aligned names
        with open(lbl, "r", encoding="utf-8") as f:
            label_content = f.read() if lbl.exists() else ""

        for k in range(repeat):
            suffix = f"__rep{k}"
            out_img_path = out_img / img.relative_to(entries[0][0].parents[1]).with_suffix("")
            # The above is tricky; safer: rebuild simple flat-ish structure preserving subdirs:
            rel_img = img.relative_to(img.parents[1])  # assume .../images/train/<rel>
            rel_lbl = lbl.relative_to(lbl.parents[1])  # .../labels/train/<rel>.txt
            # Now add suffix to filename only
            out_img_path = out_img / rel_img.parent / f"{rel_img.stem}{suffix}{ext}"
            out_lbl_path = out_lbl / rel_lbl.parent / f"{rel_lbl.stem}{suffix}.txt"

            mode_used = safe_link_or_copy(img, out_img_path, link)
            out_lbl_path.parent.mkdir(parents=True, exist_ok=True)
            if label_content:
                with open(out_lbl_path, "w", encoding="utf-8") as fw:
                    fw.write(label_content)
            else:
                # still create empty file to be explicit
                open(out_lbl_path, "a").close()

            created.append(out_img_path)

    # Write a data.yaml
    yaml_path = "data_oversampled.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write(
f"""# Auto-generated by make_yolo_oversampled_set.py
path: {out_root.as_posix()}
train: images/train
val: images/val   # <-- set/prepare if you also copy val below
test: images/test # <-- optional
names:
"""
        )
        for i, n in enumerate(names):
            f.write(f"  {i}: {n}\n")

    return created, yaml_path, mode_used or "copy"

def maybe_copy_split(src_root: Path, dst_root: Path, split: str, link="auto"):
    # optional: copy/link val/test untouched
    img_dir = src_root / "images" / split
    lbl_dir = src_root / "labels" / split
    if not img_dir.exists():
        return
    for img in list_images(img_dir):
        rel_img = img.relative_to(img_dir)
        dst_img = dst_root / "images" / split / rel_img
        safe_link_or_copy(img, dst_img, link)
        lbl = (lbl_dir / rel_img).with_suffix(".txt")
        dst_lbl = (dst_root / "labels" / split / rel_img).with_suffix(".txt")
        dst_lbl.parent.mkdir(parents=True, exist_ok=True)
        if lbl.exists():
            shutil.copy2(lbl, dst_lbl)
        else:
            open(dst_lbl, "a").close()

def main(args):
    src_root = Path(args.src).resolve()
    out_root = Path(args.out).resolve()
    train_img = src_root / "images" / "train"
    train_lbl = src_root / "labels" / "train"

    if not train_img.exists() or not train_lbl.exists():
        print("ERROR: Expect src/images/train and src/labels/train", file=sys.stderr)
        sys.exit(1)

    num_classes = len(args.names)

    entries, per_img_counts, img_presence, inst_count, N_images, N_instances = gather_stats(train_img, train_lbl, num_classes)

    print(f"[scan] train images: {N_images}, total instances: {N_instances}")
    # Print class histograms
    by_cls_inst = [inst_count.get(i,0) for i in range(num_classes)]
    print("[instances]", dict(zip(range(num_classes), by_cls_inst)))
    by_cls_img = [img_presence.get(i,0) for i in range(num_classes)]
    print("[image_presence]", dict(zip(range(num_classes), by_cls_img)))

    rep_factors, f, r = compute_repeat_factors(
        per_img_counts, img_presence, inst_count, N_images, N_instances,
        num_classes, mode=args.mode, thresh=args.thresh, alpha=args.alpha,
        beta=args.beta, max_repeat=args.max_repeat
    )

    # summary
    print("[freq (sum=1 for instance-mode, <=1 for presence-mode)]")
    for c in range(num_classes):
        print(f"  cls {c} '{args.names[c]}': {f.get(c,0):.6f}")
    print("[class repeat multipliers]")
    for c in range(num_classes):
        print(f"  cls {c} '{args.names[c]}': x{r.get(c,1.0):.3f}")

    # materialize oversampled train
    created, yaml_path, mode_used = materialize_oversampled_set(
        entries, per_img_counts, rep_factors, out_root, args.names, link=args.link
    )
    print(f"[write] created {len(created)} oversampled train images ({mode_used}).")
    print(f"[yaml]  {yaml_path}")

    # optionally mirror val/test split (no oversampling)
    if args.copy_val_test:
        for split in ["val", "test"]:
            maybe_copy_split(src_root, out_root, split, link=args.link)
        print("[mirror] val/test copied (no oversampling).")

    print("\nDone. Point Ultralytics to the generated data_oversampled.yaml.")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Original YOLO dataset root. Expect images/train and labels/train under it.")
    ap.add_argument("--out", required=True, help="Output root for oversampled dataset.")
    ap.add_argument("--names", nargs="*", default=NAMES_DEFAULT, help="Class names in order.")
    ap.add_argument("--mode", choices=["presence","instance_max","instance_sum"], default="instance_max")
    ap.add_argument("--thresh", type=float, default=0.25, help="Frequency threshold (presence or instance).")
    ap.add_argument("--alpha", type=float, default=0.5, help="Instance mode exponent.")
    ap.add_argument("--beta", type=float, default=0.5, help="Instance_sum count exponent in [0,1].")
    ap.add_argument("--max_repeat", type=float, default=5.0, help="Clamp per-image repeat.")
    ap.add_argument("--link", choices=["auto","hard","symlink","copy"], default="auto",
                    help="How to materialize files. 'auto' tries hardlink else copies.")
    ap.add_argument("--copy_val_test", action="store_true", help="Also mirror val/test splits (without oversampling).")
    args = ap.parse_args()
    main(args)
