#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import sys
import csv
import json
import pickle
import shutil
import tempfile
import subprocess
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from mcp.server.fastmcp import FastMCP

# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------
MODEL_PATH = os.getenv("RF_MODEL_PATH", "A_model_TACC.dat")
JONG_INFO_PATH = os.getenv("JONG_INFO_PATH", "TACC_A_jong_info.csv")
ILEARN_SCRIPT_PATH = os.getenv("ILEARN_SCRIPT_PATH", "iLearn-nucleotide-acc.py")

# 학습 시 사용한 값과 동일해야 함
SEQ_TYPE = os.getenv("SEQ_TYPE", "DNA")  # DNA or RNA
TACC_LAG = os.getenv("TACC_LAG", "")     # 비워두면 미지정
TOP_K_DEFAULT = int(os.getenv("TOP_K_DEFAULT", "1"))

# 필요 시 iLearn 실행 환경이 별도면 python 경로 지정 가능
PYTHON_BIN = os.getenv("PYTHON_BIN", sys.executable)

# -----------------------------------------------------------------------------
# FastMCP
# -----------------------------------------------------------------------------
mcp = FastMCP("rf-tacc-species-mcp")

_MODEL = None
_CLASS_MAPPING = None


# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
def load_model(model_path: str):
    try:
        with open(model_path, "rb") as f:
            return pickle.load(f)
    except Exception:
        try:
            import joblib
            return joblib.load(model_path)
        except Exception as e:
            raise RuntimeError(f"모델 로딩 실패: {model_path}\n원인: {e}")


def get_model_expected_features(model) -> int:
    if hasattr(model, "n_features_in_"):
        return int(model.n_features_in_)
    if hasattr(model, "steps"):
        for _, step in reversed(model.steps):
            if hasattr(step, "n_features_in_"):
                return int(step.n_features_in_)
    raise AttributeError("모델에서 n_features_in_를 찾을 수 없습니다.")


def sanitize_sequence_text(sequence_text: str) -> str:
    """
    입력 텍스트에서 공백/개행 제거 후 핵산 문자만 남김.
    FASTA 헤더(>)가 들어와도 처리 가능.
    """
    if not sequence_text:
        raise ValueError("빈 서열입니다.")

    lines = sequence_text.splitlines()
    lines = [ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith(">")]
    s = "".join(lines).upper()
    s = re.sub(r"\s+", "", s)
    s = re.sub(r"[^ACGTUN]", "", s)

    if not s:
        raise ValueError("유효한 서열을 읽지 못했습니다. A/C/G/T/U/N 문자만 포함해야 합니다.")
    return s


def write_temp_fasta(seq: str, out_dir: str, name: str = "query") -> str:
    fasta_path = os.path.join(out_dir, "query.fasta")
    with open(fasta_path, "w", encoding="utf-8") as f:
        f.write(f">{name}\n")
        for i in range(0, len(seq), 60):
            f.write(seq[i:i+60] + "\n")
    return fasta_path


def run_ilearn_tacc(
    ilearn_acc_py: str,
    fasta_path: str,
    out_csv: str,
    seq_type: str = "DNA",
    lag: Optional[int] = None,
) -> None:
    if not os.path.exists(ilearn_acc_py):
        raise FileNotFoundError(f"iLearn script not found: {ilearn_acc_py}")

    cmd = [
        PYTHON_BIN,
        ilearn_acc_py,
        "--method", "TACC",
        "--file", fasta_path,
        "--format", "csv",
        "--out", out_csv,
        "--type", seq_type,
    ]
    if lag is not None:
        cmd += ["--lag", str(lag)]

    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
    )

    if proc.returncode != 0:
        raise RuntimeError(
            "iLearn 실행 실패\n"
            f"CMD: {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout}\n"
            f"STDERR:\n{proc.stderr}"
        )

    if not os.path.exists(out_csv):
        raise FileNotFoundError(f"iLearn 결과 파일이 생성되지 않았습니다: {out_csv}")


def load_ilearn_csv(out_csv: str) -> pd.DataFrame:
    if not os.path.exists(out_csv):
        raise FileNotFoundError(f"iLearn 결과 파일이 없습니다: {out_csv}")

    with open(out_csv, "r", encoding="utf-8", errors="ignore") as f:
        first = f.readline().strip()

    has_alpha = any(ch.isalpha() for ch in first)
    header = 0 if has_alpha else None

    df = pd.read_csv(out_csv, sep=None, engine="python", header=header)
    if df.shape[0] == 0:
        df = pd.read_csv(out_csv, sep=None, engine="python", header=None)

    return df


def to_feature_matrix(df: pd.DataFrame, n_expected: Optional[int] = None) -> np.ndarray:
    work = df.copy()

    # 이름/ID 계열 컬럼 제거
    drop_cols = []
    for c in work.columns:
        lc = str(c).lower()
        if any(tok in lc for tok in ["nam", "name", "id", "seq", "label"]):
            drop_cols.append(c)
    if drop_cols:
        work = work.drop(columns=list(dict.fromkeys(drop_cols)))

    # object 컬럼 제거
    obj_cols = [c for c in work.columns if work[c].dtype == "object"]
    if obj_cols:
        work = work.drop(columns=obj_cols)

    work = work.apply(pd.to_numeric, errors="coerce")
    work = work.dropna(axis=1, how="all")

    if work.shape[0] != 1:
        work = work.iloc[[0], :]

    # 컬럼이 하나 더 많은 경우 첫 컬럼 제거
    if n_expected is not None and work.shape[1] == n_expected + 1:
        work = work.iloc[:, 1:]

    X = work.to_numpy(dtype=float)
    return X


def parse_jong_info(csv_path: str) -> Dict[Any, Dict[str, Any]]:
    """
    TACC_A_jong_info.csv를 최대한 유연하게 읽음.

    반환 예시:
    {
      0: {
        "class_index": 0,
        "class_name": "Sebastes inermis",
        "scientific_name": "Sebastes inermis",
        "species_name": "Sebastes inermis"
      },
      ...
    }
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"클래스 매핑 CSV가 없습니다: {csv_path}")

    df = pd.read_csv(csv_path)

    # 흔한 경우: 첫 열 = class index, 둘째 열 = class/species 이름
    mapping: Dict[Any, Dict[str, Any]] = {}

    if df.shape[1] >= 2:
        key_col = df.columns[0]
        val_col = df.columns[1]

        for _, row in df.iterrows():
            raw_key = row[key_col]
            raw_val = row[val_col]

            try:
                key = int(float(raw_key))
            except Exception:
                key = str(raw_key).strip()

            class_name = str(raw_val).strip()

            mapping[key] = {
                "class_index": key,
                "class_name": class_name,
                "scientific_name": extract_scientific_name(class_name),
                "species_name": class_name,
            }

        return mapping

    # 컬럼이 1개뿐이면 index 기반
    for i, v in enumerate(df.iloc[:, 0].astype(str).tolist()):
        class_name = str(v).strip()
        mapping[i] = {
            "class_index": i,
            "class_name": class_name,
            "scientific_name": extract_scientific_name(class_name),
            "species_name": class_name,
        }
    return mapping


def extract_scientific_name(class_name: str) -> str:
    """
    class_name이 학명 단독이거나,
    '학명, 국명', '국명 (학명)' 같은 경우를 대비해 최대한 학명만 추출 시도.
    확실하지 않으면 원문 반환.
    """
    s = class_name.strip()

    # 예: "Sebastes inermis"
    if re.fullmatch(r"[A-Z][a-zA-Z\.-]+(?:\s+[a-z][a-zA-Z\.-]+){1,3}", s):
        return s

    # 괄호 속 학명
    m = re.search(r"\(([A-Z][a-zA-Z\.-]+(?:\s+[a-z][a-zA-Z\.-]+){1,3})\)", s)
    if m:
        return m.group(1).strip()

    # 앞부분이 학명
    m = re.match(r"^([A-Z][a-zA-Z\.-]+(?:\s+[a-z][a-zA-Z\.-]+){1,3})", s)
    if m:
        return m.group(1).strip()

    return s


def predict(model, X: np.ndarray) -> Tuple[Any, Optional[np.ndarray]]:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[0]
        pred = int(np.argmax(proba))
        return pred, proba

    pred = model.predict(X)[0]
    try:
        pred = int(pred)
    except Exception:
        pass
    return pred, None


def ensure_resources_loaded() -> None:
    global _MODEL, _CLASS_MAPPING

    if _MODEL is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Random Forest model not found: {MODEL_PATH}. "
                f"Put A_model_TACC.dat at repo root or set RF_MODEL_PATH."
            )
        _MODEL = load_model(MODEL_PATH)

    if _CLASS_MAPPING is None:
        _CLASS_MAPPING = parse_jong_info(JONG_INFO_PATH)


def build_result_from_prediction(pred: Any, proba: Optional[np.ndarray], top_k: int) -> Dict[str, Any]:
    mapping = _CLASS_MAPPING or {}

    if proba is not None:
        order = np.argsort(-proba)[:max(1, int(top_k))]
        ranked = []
        for rank, idx in enumerate(order, start=1):
            idx_int = int(idx)
            info = mapping.get(idx_int, {
                "class_index": idx_int,
                "class_name": str(idx_int),
                "scientific_name": str(idx_int),
                "species_name": str(idx_int),
            })
            ranked.append({
                "rank": rank,
                "class_index": idx_int,
                "class_name": info.get("class_name"),
                "scientific_name": info.get("scientific_name"),
                "species_name": info.get("species_name"),
                "probability": float(proba[idx_int]),
            })

        best = ranked[0] if ranked else None
    else:
        info = mapping.get(pred, {
            "class_index": pred,
            "class_name": str(pred),
            "scientific_name": str(pred),
            "species_name": str(pred),
        })
        best = {
            "rank": 1,
            "class_index": info.get("class_index"),
            "class_name": info.get("class_name"),
            "scientific_name": info.get("scientific_name"),
            "species_name": info.get("species_name"),
            "probability": 1.0,
        }
        ranked = [best]

    return {
        "ok": True,
        "model_path": MODEL_PATH,
        "feature_method": "TACC",
        "top_k": max(1, int(top_k)),
        "predictions": ranked,
        "best": best,
        "notes": "Returned strictly based on Random Forest prediction from TACC features (no LLM override)."
    }


# -----------------------------------------------------------------------------
# MCP Tools
# -----------------------------------------------------------------------------
@mcp.tool()
def classify_species_from_sequence(
    sequence_text: str,
    top_k: int = TOP_K_DEFAULT,
) -> Dict[str, Any]:
    """
    입력된 핵산 서열 텍스트를 FASTA로 변환하고,
    iLearn TACC feature -> Random Forest(A_model_TACC.dat) -> 클래스 매핑(TACC_A_jong_info.csv)
    순서로 종을 판별합니다.

    주의:
    - 결과는 ChatGPT가 추론하여 바꾸지 않음
    - 반드시 Random Forest 예측 결과만 반환
    - 반환에는 학명(scientific_name) 및 종명(species_name) 포함

    Args:
        sequence_text: 핵산 서열 문자열 (FASTA 헤더 유무 무관)
        top_k: 상위 예측 개수

    Returns:
        {
          "ok": bool,
          "model_path": str,
          "feature_method": "TACC",
          "top_k": int,
          "predictions": [
            {
              "rank": int,
              "class_index": int | str,
              "class_name": str,
              "scientific_name": str,
              "species_name": str,
              "probability": float
            }
          ],
          "best": {...},
          "notes": str
        }
    """
    try:
        ensure_resources_loaded()
    except Exception as e:
        return {
            "ok": False,
            "model_path": MODEL_PATH,
            "feature_method": "TACC",
            "top_k": top_k,
            "predictions": [],
            "best": None,
            "notes": f"Resource loading failed: {e}"
        }

    work_dir = tempfile.mkdtemp(prefix="rf_tacc_")
    try:
        seq = sanitize_sequence_text(sequence_text)
        fasta_path = write_temp_fasta(seq, work_dir, name="query")
        out_csv = os.path.join(work_dir, "result_TACC.csv")

        lag_value: Optional[int] = None
        if str(TACC_LAG).strip() != "":
            lag_value = int(TACC_LAG)

        run_ilearn_tacc(
            ilearn_acc_py=ILEARN_SCRIPT_PATH,
            fasta_path=fasta_path,
            out_csv=out_csv,
            seq_type=SEQ_TYPE,
            lag=lag_value,
        )

        df_feat = load_ilearn_csv(out_csv)
        n_expected = get_model_expected_features(_MODEL)
        X = to_feature_matrix(df_feat, n_expected=n_expected)

        if X.shape[1] != n_expected:
            return {
                "ok": False,
                "model_path": MODEL_PATH,
                "feature_method": "TACC",
                "top_k": top_k,
                "predictions": [],
                "best": None,
                "notes": (
                    f"Feature dimension mismatch: model expects {n_expected}, "
                    f"but parsed features are {X.shape[1]}. "
                    f"학습 시 사용한 iLearn 옵션(--lag, type 등)과 현재 설정이 같은지 확인하세요."
                )
            }

        pred, proba = predict(_MODEL, X)
        return build_result_from_prediction(pred, proba, top_k=top_k)

    except Exception as e:
        return {
            "ok": False,
            "model_path": MODEL_PATH,
            "feature_method": "TACC",
            "top_k": top_k,
            "predictions": [],
            "best": None,
            "notes": f"Inference failed: {e}"
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


@mcp.tool()
def classify_species_from_fasta(
    fasta_text: str,
    top_k: int = TOP_K_DEFAULT,
) -> Dict[str, Any]:
    """
    FASTA 형식 문자열을 직접 입력받아 분류합니다.
    내부적으로는 sequence만 추출하여 동일한 TACC + Random Forest 파이프라인을 사용합니다.
    """
    try:
        lines = fasta_text.splitlines()
        seq_only = "".join([ln.strip() for ln in lines if ln.strip() and not ln.startswith(">")])
        return classify_species_from_sequence(seq_only, top_k=top_k)
    except Exception as e:
        return {
            "ok": False,
            "model_path": MODEL_PATH,
            "feature_method": "TACC",
            "top_k": top_k,
            "predictions": [],
            "best": None,
            "notes": f"Failed to parse FASTA input: {e}"
        }


if __name__ == "__main__":
    mcp.run()