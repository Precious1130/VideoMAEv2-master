# merge_label_csvs.py
from pathlib import Path
import pandas as pd
import argparse

def parse_tf(x):
    """t/f -> 1/0，返回 None 表示无法解析"""
    if pd.isna(x):
        return None
    s = str(x).strip().lower()
    if s in {"t", "true", "1", "yes", "y"}:
        return 1
    if s in {"f", "false", "0", "no", "n"}:
        return 0
    return None

def expand_inputs(inputs):
    """支持传多个 csv 文件、目录、或通配符"""
    files = []
    for item in inputs:
        p = Path(item)
        if any(ch in item for ch in ["*", "?", "["]):  # 通配符
            files.extend([Path(x) for x in p.parent.glob(p.name)])
        elif p.is_dir():
            files.extend(sorted(p.glob("*.csv")))
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(f"找不到输入：{item}")
    # 去重
    files = sorted(list(dict.fromkeys([f.resolve() for f in files])))
    return files

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", required=True,
                    help="一个或多个 csv 路径/目录/通配符，例如 D:\\a.csv D:\\b.csv 或 D:\\folder 或 D:\\folder\\*.csv")
    ap.add_argument("--out", required=True, help="输出合并后的标签csv，例如 D:\\lists\\labels_merged.csv")
    args = ap.parse_args()

    input_files = expand_inputs(args.inputs)
    print("将合并以下文件：")
    for f in input_files:
        print(" -", f)

    all_rows = []
    invalid_rows = []

    for f in input_files:
        df = pd.read_csv(f, encoding="utf-8-sig")

        # 兼容大小写/空格
        cols = {c.strip().lower(): c for c in df.columns}
        if "detect_code" not in cols or "is_positive" not in cols:
            raise ValueError(f"{f} 缺少列：detect_code 或 is_positive（现有列：{list(df.columns)}）")

        id_col = cols["detect_code"]
        lab_col = cols["is_positive"]

        tmp = df[[id_col, lab_col]].copy()
        tmp.columns = ["id", "is_positive"]
        tmp["id"] = tmp["id"].astype(str).str.strip()
        tmp["label"] = tmp["is_positive"].apply(parse_tf)

        bad = tmp[tmp["label"].isna()].copy()
        if len(bad) > 0:
            bad["source_file"] = str(f)
            invalid_rows.append(bad[["id", "is_positive", "source_file"]])

        good = tmp.dropna(subset=["label"])[["id", "label"]].copy()
        good["label"] = good["label"].astype(int)
        good["source_file"] = str(f)
        all_rows.append(good)

    if not all_rows:
        raise RuntimeError("没有任何可用数据行（全部 is_positive 都无法解析？）")

    merged = pd.concat(all_rows, ignore_index=True)

    # 找冲突：同一个 id 对应多个不同 label
    conflict = merged.groupby("id")["label"].nunique()
    conflict_ids = conflict[conflict > 1].index.tolist()

    conflict_df = merged[merged["id"].isin(conflict_ids)].sort_values(["id", "source_file"])

    # 对不冲突的，按 id 去重（保留第一条即可）
    merged_noconf = merged[~merged["id"].isin(conflict_ids)].copy()
    merged_noconf = merged_noconf.sort_values(["id", "source_file"]).drop_duplicates(subset=["id"], keep="first")
    out_df = merged_noconf[["id", "label"]]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 输出主标签文件（逗号分隔，有表头）
    out_df.to_csv(out_path, index=False, encoding="utf-8-sig")

    # 输出冲突与无效
    if len(conflict_df) > 0:
        conflict_path = out_path.parent / "labels_conflict.csv"
        conflict_df.to_csv(conflict_path, index=False, encoding="utf-8-sig")
        print(f"发现标签冲突 id 数量：{len(conflict_ids)}，已输出：{conflict_path}")

    if invalid_rows:
        invalid_df = pd.concat(invalid_rows, ignore_index=True)
        invalid_path = out_path.parent / "labels_invalid.csv"
        invalid_df.to_csv(invalid_path, index=False, encoding="utf-8-sig")
        print(f"发现无法解析 is_positive 的行：{len(invalid_df)}，已输出：{invalid_path}")

    print("\n==== Done ====")
    print(f"合并输入行数（含重复）: {len(merged)}")
    print(f"输出可用标签数（去冲突后）: {len(out_df)}")
    print(f"主标签输出: {out_path}")

if __name__ == "__main__":
    main()