# build_videomaev2_train_list.py
from pathlib import Path
import pandas as pd

# ======== 你只需要改这三项 ========
SRC_CSV = Path(r"D:\data\source_labels.csv")      # 源csv：包含 id, is_positive
MP4_DIR = Path(r"D:\data\videos")                # 存放 id.mp4 的目录
OUT_TRAIN_CSV = Path(r"D:\data\lists\train.csv")  # 输出：VideoMAEv2 的 lists/train.csv
# ===================================

# 可选：输出缺失列表
OUT_MISSING_CSV = OUT_TRAIN_CSV.parent / "missing.csv"


def parse_is_positive(x) -> int:
    """把 is_positive 的 t/f/true/false/1/0 转成 1/0"""
    if pd.isna(x):
        return None
    s = str(x).strip().lower()
    if s in {"t", "true", "1", "yes", "y"}:
        return 1
    if s in {"f", "false", "0", "no", "n"}:
        return 0
    return None


def main():
    if not SRC_CSV.exists():
        raise FileNotFoundError(f"SRC_CSV 不存在: {SRC_CSV}")
    if not MP4_DIR.exists():
        raise FileNotFoundError(f"MP4_DIR 不存在: {MP4_DIR}")

    df = pd.read_csv(SRC_CSV, encoding="utf-8-sig")
    if "id" not in df.columns or "is_positive" not in df.columns:
        raise ValueError("源CSV必须包含列：id 和 is_positive")

    # 清洗 id
    df["id"] = df["id"].astype(str).str.strip()

    # 转 label
    df["label"] = df["is_positive"].apply(parse_is_positive)
    bad_label = df[df["label"].isna()]
    if len(bad_label) > 0:
        # 有无法解析的 is_positive
        sample = bad_label[["id", "is_positive"]].head(20)
        raise ValueError(
            "发现无法解析的 is_positive（应为 t/f/true/false/1/0 之一），示例前20行：\n"
            + sample.to_string(index=False)
        )

    # 去重：同一个 id 多行时保留第一条（如需严格报错也可以改）
    df = df.drop_duplicates(subset=["id"], keep="first").copy()

    # 逐行检查 mp4 是否存在
    records = []
    missing = []
    for _, row in df.iterrows():
        vid_id = row["id"]
        label = int(row["label"])
        mp4_path = MP4_DIR / f"{vid_id}.mp4"
        if mp4_path.exists():
            # VideoMAEv2 推荐：train.csv 里写相对路径（相对于 --data_root）
            records.append((f"{vid_id}.mp4", label))
        else:
            missing.append((vid_id, label, str(mp4_path)))

    # 输出 train.csv（空格分隔，无表头）
    OUT_TRAIN_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df = pd.DataFrame(records, columns=["path", "label"])
    out_df.to_csv(OUT_TRAIN_CSV, sep=" ", header=False, index=False, encoding="utf-8")

    # 输出 missing.csv（有表头，方便排查）
    if missing:
        miss_df = pd.DataFrame(missing, columns=["id", "label", "expected_mp4_path"])
        miss_df.to_csv(OUT_MISSING_CSV, index=False, encoding="utf-8-sig")

    print("==== Done ====")
    print(f"源CSV总行数(去重后): {len(df)}")
    print(f"写入 train.csv       : {OUT_TRAIN_CSV}  (条数={len(records)})")
    print(f"缺失 mp4 数量        : {len(missing)}")
    if missing:
        print(f"缺失列表已输出        : {OUT_MISSING_CSV}")


if __name__ == "__main__":
    main()