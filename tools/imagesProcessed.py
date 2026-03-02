# split_and_flatten_left_right.py
from pathlib import Path
import shutil
import csv
from typing import Optional

# ======== 你只需要改这里 ========
INPUT_ROOT = Path(r"D:\your_big_folder")        # 原始大文件夹
OUT_STANDARD_ROOT = Path(r"D:\out_standard")   # 标准输出大文件夹（125张）
OUT_NONSTANDARD_ROOT = Path(r"D:\out_nonstandard")  # 非标准输出大文件夹
OUT_CSV_DIR = Path(r"D:\out_csv")              # CSV 输出目录
# =================================

EXPECTED_COUNT = 125
PREFER_SIDE = "left"  # 固定优先 left
ALLOWED_EXT = {".png", ".jpg", ".jpeg", ".bmp"}

RENAME_TO_3DIGIT = True     # True: 重命名为 000.png ~ ; False: 保持原文件名
OVERWRITE_DEST = True       # True: 目标 id 文件夹已存在就清空重建；False: 已存在就跳过


def pick_side_folder(id_dir: Path) -> Optional[Path]:
    """优先 left，没有则 right，其它不考虑"""
    left = id_dir / "left"
    right = id_dir / "right"
    if left.is_dir():
        return left
    if right.is_dir():
        return right
    return None


def list_images(folder: Path):
    """列出允许的图片文件并排序：优先按数字文件名排序，否则按名字排序"""
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in ALLOWED_EXT]
    if not files:
        return []

    # 尝试按纯数字 stem 排序（例如 000, 001, 124）
    def try_int(p: Path):
        try:
            return int(p.stem)
        except:
            return None

    ints = [try_int(p) for p in files]
    if all(v is not None for v in ints):
        files = [p for _, p in sorted(zip(ints, files), key=lambda x: x[0])]
    else:
        files = sorted(files, key=lambda p: p.name.lower())

    return files


def prepare_dest_folder(dest_dir: Path):
    if dest_dir.exists():
        if OVERWRITE_DEST:
            shutil.rmtree(dest_dir)
        else:
            return False
    dest_dir.mkdir(parents=True, exist_ok=True)
    return True


def copy_flatten(src_files, dest_dir: Path):
    """复制并扁平化到 dest_dir；可选重命名为 000.xxx"""
    for idx, src in enumerate(src_files):
        if RENAME_TO_3DIGIT:
            # 统一用原扩展名（一般是 .png）
            dst_name = f"{idx:03d}{src.suffix.lower()}"
        else:
            dst_name = src.name

        dst = dest_dir / dst_name
        shutil.copy2(src, dst)


def write_id_csv(path: Path, ids):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id"])
        for i in ids:
            w.writerow([i])


def main():
    OUT_STANDARD_ROOT.mkdir(parents=True, exist_ok=True)
    OUT_NONSTANDARD_ROOT.mkdir(parents=True, exist_ok=True)
    OUT_CSV_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT_ROOT.exists():
        raise FileNotFoundError(f"INPUT_ROOT 不存在: {INPUT_ROOT}")

    id_dirs = [p for p in INPUT_ROOT.iterdir() if p.is_dir()]
    if not id_dirs:
        print(f"[ERR] {INPUT_ROOT} 下没有任何 id 子文件夹")
        return

    standard_ids = []
    nonstandard_ids = []

    # 额外可选：保存详细原因（不要求，但有助排查）
    detail_rows = []  # [id, side, count, status, reason]

    for id_dir in sorted(id_dirs, key=lambda x: x.name):
        vid_id = id_dir.name
        side_dir = pick_side_folder(id_dir)

        if side_dir is None:
            # 没有 left/right
            nonstandard_ids.append(vid_id)
            detail_rows.append([vid_id, "", 0, "nonstandard", "no_left_or_right"])
            # 也可以选择创建空文件夹（这里创建，方便你后续对齐）
            dest = OUT_NONSTANDARD_ROOT / vid_id
            prepare_dest_folder(dest)
            print(f"[NONSTD] {vid_id}: no left/right")
            continue

        src_files = list_images(side_dir)
        count = len(src_files)
        side = side_dir.name

        if count == EXPECTED_COUNT:
            # 标准
            dest = OUT_STANDARD_ROOT / vid_id
            ok_to_write = prepare_dest_folder(dest)
            if not ok_to_write:
                print(f"[SKIP] {vid_id}: dest exists (standard)")
                detail_rows.append([vid_id, side, count, "standard", "dest_exists_skip"])
                continue

            copy_flatten(src_files, dest)
            standard_ids.append(vid_id)
            detail_rows.append([vid_id, side, count, "standard", "ok"])
            print(f"[STD]   {vid_id}: {side} ({count}) -> {dest}")
        else:
            # 非标准（不是125张）
            dest = OUT_NONSTANDARD_ROOT / vid_id
            ok_to_write = prepare_dest_folder(dest)
            if not ok_to_write:
                print(f"[SKIP] {vid_id}: dest exists (nonstandard)")
                detail_rows.append([vid_id, side, count, "nonstandard", "dest_exists_skip"])
                continue

            # 仍然把已有帧复制过去（你要的是整理成扁平结构）
            copy_flatten(src_files, dest)
            nonstandard_ids.append(vid_id)
            detail_rows.append([vid_id, side, count, "nonstandard", f"count_not_125({count})"])
            print(f"[NONSTD] {vid_id}: {side} ({count}) -> {dest}")

    # 输出 CSV（只含 id）
    standard_csv = OUT_CSV_DIR / "standard_ids.csv"
    nonstandard_csv = OUT_CSV_DIR / "nonstandard_ids.csv"
    write_id_csv(standard_csv, standard_ids)
    write_id_csv(nonstandard_csv, nonstandard_ids)

    # 可选：输出一个详细报告（含原因/取的left还是right/数量）
    detail_csv = OUT_CSV_DIR / "detail_report.csv"
    with open(detail_csv, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "picked_side", "image_count", "group", "reason"])
        w.writerows(detail_rows)

    print("\n====== Summary ======")
    print(f"Total IDs      : {len(id_dirs)}")
    print(f"Standard (125) : {len(standard_ids)}")
    print(f"Nonstandard    : {len(nonstandard_ids)}")
    print(f"CSV Standard   : {standard_csv}")
    print(f"CSV Nonstandard: {nonstandard_csv}")
    print(f"Detail Report  : {detail_csv}")


if __name__ == "__main__":
    main()