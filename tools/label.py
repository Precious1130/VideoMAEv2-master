# build_videomaev2_pretrain_csv.py
from pathlib import Path
import csv
import os
from typing import Optional

CHECK_READABLE = False  # True 会尝试用 OpenCV 打开视频做基本检查
RECURSIVE = True        # True: 递归扫描子目录；False: 只扫描 data 根目录

# ======== 你只需要改这里 ========
MP4_ROOT = Path("../videodata")                 # 你的 data 目录（里面有 mp4）
OUT_CSV = Path("../label/train.csv")  # 输出预训练 list 文件
# =================================

BAD_CSV = OUT_CSV.parent / "pretrain_missing_or_bad.csv"


def is_bad_file(p: Path) -> Optional[str]:
    """返回 None 表示 ok；否则返回原因字符串"""
    try:
        if not p.exists():
            return "not_exist"
        if p.stat().st_size == 0:
            return "size_is_0"
    except Exception as e:
        return f"stat_error:{e}"

    if CHECK_READABLE:
        try:
            import cv2
            cap = cv2.VideoCapture(str(p))
            ok = cap.isOpened()
            ret, _ = cap.read()
            cap.release()
            if not ok or not ret:
                return "cannot_open_or_no_frame"
        except Exception as e:
            return f"opencv_error:{e}"

    return None


def main():
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)

    if not MP4_ROOT.exists():
        raise FileNotFoundError(f"MP4_ROOT 不存在: {MP4_ROOT}")

    mp4_list = list(MP4_ROOT.rglob("*.mp4")) if RECURSIVE else list(MP4_ROOT.glob("*.mp4"))
    mp4_list = sorted(mp4_list, key=lambda p: str(p).lower())

    if not mp4_list:
        print(f"[ERR] 在 {MP4_ROOT} 下没有找到任何 mp4")
        return

    ok_rows = []
    bad_rows = []

    for p in mp4_list:
        reason = is_bad_file(p)
        rel = p.relative_to(MP4_ROOT).as_posix()  # 写相对路径，配合 --data_root 使用
        if reason is None:
            # VideoMAEv2 预训练 list： video_path 0 -1
            ok_rows.append((rel, 0, -1))
        else:
            bad_rows.append((rel, reason))

    # 写 pretrain.csv（空格分隔，无表头）
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter=" ")
        for row in ok_rows:
            w.writerow(row)

    # 写坏文件列表（逗号分隔，有表头）
    with open(BAD_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["relative_path", "reason"])
        w.writerows(bad_rows)

    print("==== Done ====")
    print(f"扫描到 mp4 总数      : {len(mp4_list)}")
    print(f"写入可用预训练条目数  : {len(ok_rows)}")
    print(f"坏/不可用文件数       : {len(bad_rows)}")
    print(f"预训练 list 输出      : {OUT_CSV}")
    print(f"坏文件列表输出        : {BAD_CSV}")
    print("\n训练时参数建议：")
    print(f'  --data_root "{MP4_ROOT}"')
    print(f'  --data_path "{OUT_CSV}"  (注意：预训练脚本有的用 data_path 指向csv文件，有的指向目录；按你本地脚本为准)')


if __name__ == "__main__":
    main()