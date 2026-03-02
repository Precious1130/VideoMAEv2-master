# check_dataset_integrity.py
from pathlib import Path
import csv
import cv2
import numpy as np

# ====== 改这两个路径 ======
INPUT_ROOT = Path("../data")   # 大文件夹：里面是很多 id 子文件夹
OUTPUT_DIR = Path("./Check")         # 输出 ok.csv / error.csv 的目录
# ==========================

EXT = ".png"
FRAMES_EXPECTED = 125
OK_CSV = OUTPUT_DIR / "ok.csv"
ERROR_CSV = OUTPUT_DIR / "error.csv"

# “空白/无信息”判定阈值（可按你数据微调）
# 1) 全黑/全白/接近单色：标准差很小
STD_MIN = 2.0
# 2) 平均亮度极端（非常黑或非常白）也认为异常
MEAN_BLACK_MAX = 3.0
MEAN_WHITE_MIN = 252.0


def frame_path(folder: Path, idx: int) -> Path:
    return folder / f"{idx:03d}{EXT}"  # 000.png ... 124.png


def is_blank_or_invalid(img: np.ndarray) -> bool:
    """
    空白/几乎无信息：全黑、全白、或接近纯色
    """
    if img is None:
        return True
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    m = float(gray.mean())
    s = float(gray.std())

    # 极端黑/白
    if m <= MEAN_BLACK_MAX or m >= MEAN_WHITE_MIN:
        return True
    # 接近纯色（几乎没有纹理）
    if s < STD_MIN:
        return True

    return False


def check_one_id(id_dir: Path):
    """
    返回 (ok: bool, reason: str)
    """
    if not id_dir.is_dir():
        return False, "not_a_dir"

    # 1) 数量必须严格 125
    png_files = list(id_dir.glob(f"*{EXT}"))
    if len(png_files) != FRAMES_EXPECTED:
        return False, f"file_count_not_125(found={len(png_files)})"

    # 2) 必须存在 000~124
    missing = [i for i in range(FRAMES_EXPECTED) if not frame_path(id_dir, i).exists()]
    if missing:
        preview = ",".join(str(x) for x in missing[:10])
        more = "" if len(missing) <= 10 else f"...(+{len(missing)-10})"
        return False, f"missing_frames({preview}{more})"

    # 3) 逐帧读取检查（读失败/空白）
    bad_read = []
    blank = []
    for i in range(FRAMES_EXPECTED):
        p = frame_path(id_dir, i)
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img is None:
            bad_read.append(i)
            continue
        if is_blank_or_invalid(img):
            blank.append(i)

    if bad_read:
        preview = ",".join(f"{x:03d}" for x in bad_read[:10])
        more = "" if len(bad_read) <= 10 else f"...(+{len(bad_read)-10})"
        return False, f"read_failed(frames={preview}{more})"

    if blank:
        preview = ",".join(f"{x:03d}" for x in blank[:10])
        more = "" if len(blank) <= 10 else f"...(+{len(blank)-10})"
        return False, f"blank_frames(frames={preview}{more})"

    return True, "ok"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not INPUT_ROOT.exists():
        raise FileNotFoundError(f"INPUT_ROOT 不存在: {INPUT_ROOT}")

    id_dirs = [p for p in INPUT_ROOT.iterdir() if p.is_dir()]
    if not id_dirs:
        print(f"[ERR] {INPUT_ROOT} 下没有任何子文件夹")
        return

    ok_list = []
    err_list = []

    for id_dir in sorted(id_dirs, key=lambda x: x.name):
        vid_id = id_dir.name
        ok, reason = check_one_id(id_dir)
        if ok:
            ok_list.append((vid_id,))
            print(f"[OK]    {vid_id}")
        else:
            err_list.append((vid_id, reason))
            print(f"[ERROR] {vid_id}: {reason}")

    # 写 ok.csv（只有 id 一列）
    with open(OK_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id"])
        w.writerows(ok_list)

    # 写 error.csv（id + reason）
    with open(ERROR_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "reason"])
        w.writerows(err_list)

    print("\n====== Summary ======")
    print(f"Total IDs : {len(id_dirs)}")
    print(f"OK        : {len(ok_list)}")
    print(f"ERROR     : {len(err_list)}")
    print(f"OK CSV    : {OK_CSV}")
    print(f"ERROR CSV : {ERROR_CSV}")


if __name__ == "__main__":
    main()