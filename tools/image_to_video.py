# convert_and_collect_errors.py
from pathlib import Path
import csv
import cv2

# ====== 你只需要改这两个路径 ======
INPUT_ROOT = Path("../data")   # 大文件夹：里面是很多 id 子文件夹
OUTPUT_DIR = Path("../videodata")           # 输出 mp4 的目录
# ===================================

FPS = 25
FRAMES_EXPECTED = 125
EXT = ".png"
FOURCC = "mp4v"  # 如果生成的 mp4 播放不了，改成 "avc1"
ERROR_CSV = OUTPUT_DIR / "error.csv"


def frame_path(folder: Path, idx: int) -> Path:
    # 000.png, 001.png ... 124.png
    return folder / f"{idx:03d}{EXT}"


def check_strict_125(id_dir: Path):
    """
    返回 (ok: bool, reason: str)
    """
    if not id_dir.is_dir():
        return False, "not_a_dir"

    # 统计该目录下所有 png 数量（严格等于 125）
    png_files = list(id_dir.glob(f"*{EXT}"))
    if len(png_files) != FRAMES_EXPECTED:
        return False, f"file_count_not_125(found={len(png_files)})"

    # 严格检查 000~124 是否都存在
    missing = []
    for i in range(FRAMES_EXPECTED):
        if not frame_path(id_dir, i).exists():
            missing.append(i)
    if missing:
        # 只展示前几个缺失帧，避免太长
        preview = ",".join(str(x) for x in missing[:10])
        more = "" if len(missing) <= 10 else f"...(+{len(missing)-10})"
        return False, f"missing_frames({preview}{more})"

    return True, "ok"


def folder_to_mp4(id_dir: Path, out_path: Path):
    """
    返回 (ok: bool, reason: str)
    """
    first = frame_path(id_dir, 0)
    img0 = cv2.imread(str(first), cv2.IMREAD_COLOR)
    if img0 is None:
        return False, "read_first_frame_failed"

    h, w = img0.shape[:2]

    # mp4 保险：宽高偶数
    w2, h2 = (w // 2) * 2, (h // 2) * 2
    if (w2, h2) != (w, h):
        img0 = cv2.resize(img0, (w2, h2), interpolation=cv2.INTER_AREA)
        w, h = w2, h2

    fourcc = cv2.VideoWriter_fourcc(*FOURCC)
    writer = cv2.VideoWriter(str(out_path), fourcc, FPS, (w, h), True)
    if not writer.isOpened():
        return False, "video_writer_open_failed(try_fourcc_avc1)"

    writer.write(img0)

    for i in range(1, FRAMES_EXPECTED):
        p = frame_path(id_dir, i)
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            writer.release()
            return False, f"read_frame_failed({i:03d}{EXT})"

        if img.shape[1] != w or img.shape[0] != h:
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)

        writer.write(img)

    writer.release()
    return True, "ok"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT_ROOT.exists():
        raise FileNotFoundError(f"INPUT_ROOT 不存在: {INPUT_ROOT}")

    id_dirs = [p for p in INPUT_ROOT.iterdir() if p.is_dir()]
    if not id_dirs:
        print(f"[ERR] {INPUT_ROOT} 下没有任何子文件夹")
        return

    errors = []
    ok_count = 0
    skip_exist = 0

    for id_dir in sorted(id_dirs, key=lambda x: x.name):
        vid_id = id_dir.name
        out_mp4 = OUTPUT_DIR / f"{vid_id}.mp4"

        # 已存在就跳过（不算错误）
        if out_mp4.exists():
            print(f"[SKIP] {vid_id}: 已存在 {out_mp4.name}")
            skip_exist += 1
            continue

        ok, reason = check_strict_125(id_dir)
        if not ok:
            print(f"[ERROR] {vid_id}: {reason}")
            errors.append((vid_id, reason))
            continue

        ok2, reason2 = folder_to_mp4(id_dir, out_mp4)
        if not ok2:
            print(f"[ERROR] {vid_id}: {reason2}")
            errors.append((vid_id, reason2))
            # 若生成了半成品，尽量删掉
            try:
                if out_mp4.exists():
                    out_mp4.unlink()
            except Exception:
                pass
            continue

        print(f"[OK] {vid_id} -> {out_mp4}")
        ok_count += 1

    # 写 error.csv
    if errors:
        with open(ERROR_CSV, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["id", "reason"])
            w.writerows(errors)
        print(f"\n写入错误列表: {ERROR_CSV}  (errors={len(errors)})")
    else:
        # 没错误也写一个空表头，方便你流程统一
        # with open(ERROR_CSV, "w", newline="", encoding="utf-8-sig") as f:
        #     w = csv.writer(f)
        #     w.writerow(["id", "reason"])
        print(f"\n无错误，已写空错误表: {ERROR_CSV}")

    print(f"\nDone. OK={ok_count}, SKIP_EXIST={skip_exist}, ERRORS={len(errors)}")


if __name__ == "__main__":
    main()