"""Pipeline Machine Learning prediksi risiko keterlambatan penerbangan (IS_DELAYED > 15 mnt).

Seluruh ekstraksi dan rekayasa fitur menggunakan Polars LazyFrame (`scan_parquet`) dan NumPy
`float32` (tanpa Pandas) agar tetap hemat memori pada dataset > 5,8 juta baris.

Desain metodologi:
    - Target       : `IS_DELAYED = 1` jika `ARRIVAL_DELAY > 15` menit (hanya penerbangan terlaksana).
    - Anti-leakage : hanya memakai fitur pra-keberangkatan (jadwal, rute, jarak, kepadatan hub,
                     dan laju delay historis dihitung ketat lewat 5-fold Out-of-Fold di split latih).
                     Kolom pasca-keberangkatan (`DEPARTURE_DELAY`, `TAXI_OUT`, dll.) dikecualikan.
    - Split waktu  : Latih = Jan–Okt 2015, Uji = Nov–Des 2015 (evaluasi masa depan tanpa bocoran).
    - Hemat memori : column projection Polars, downcasting `float32`, sampling latih terukur,
                     serta `HistGradientBoostingClassifier` berbasis histogram.

Pemakaian CLI:
    python -m src.model_delay
    python -m src.model_delay --max-train-rows 600000 --verbose
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.prepare_data import CLEAN_FLIGHTS_NAME, PROCESSED_DIR

LOG = logging.getLogger("model_delay")

MODEL_EVAL_JSON = "model_eval.json"
MODEL_CM_PARQUET = "model_confusion_matrix.parquet"
MODEL_FI_PARQUET = "model_feature_importance.parquet"
MODEL_JAM_PARQUET = "model_risiko_jam.parquet"
MODEL_MASKAPAI_PARQUET = "model_risiko_maskapai.parquet"

MODEL_ARTIFACTS = (
    MODEL_EVAL_JSON,
    MODEL_CM_PARQUET,
    MODEL_FI_PARQUET,
    MODEL_JAM_PARQUET,
    MODEL_MASKAPAI_PARQUET,
)

ENCODING_SPECS: tuple[tuple[list[str], str], ...] = (
    (["AIRLINE"], "AIRLINE_DELAY_RATE"),
    (["ORIGIN_AIRPORT"], "ORIGIN_DELAY_RATE"),
    (["DESTINATION_AIRPORT"], "DEST_DELAY_RATE"),
    (["ORIGIN_AIRPORT", "DESTINATION_AIRPORT"], "ROUTE_DELAY_RATE"),
    (["AIRLINE", "DEP_HOUR"], "AIRLINE_HOUR_DELAY_RATE"),
    (["ORIGIN_AIRPORT", "DEP_HOUR"], "ORIGIN_HOUR_DELAY_RATE"),
    (["DAY_OF_WEEK", "DEP_HOUR"], "DAY_HOUR_DELAY_RATE"),
)

FEATURE_COLS = (
    "DAY_OF_WEEK",
    "DEP_HOUR",
    "DISTANCE",
    "SCHEDULED_TIME",
    "SCHEDULED_SPEED",
    "AIRLINE_DELAY_RATE",
    "ORIGIN_DELAY_RATE",
    "DEST_DELAY_RATE",
    "ROUTE_DELAY_RATE",
    "AIRLINE_HOUR_DELAY_RATE",
    "ORIGIN_HOUR_DELAY_RATE",
    "DAY_HOUR_DELAY_RATE",
    "ORIGIN_VOLUME_LOG",
    "DEST_VOLUME_LOG",
)

FEATURE_LABELS = {
    "DAY_OF_WEEK": "Hari dalam Minggu",
    "DEP_HOUR": "Jam Keberangkatan Terjadwal",
    "DISTANCE": "Jarak Penerbangan (mil)",
    "SCHEDULED_TIME": "Durasi Jadwal (menit)",
    "SCHEDULED_SPEED": "Kecepatan Jadwal (mil/mnt)",
    "AIRLINE_DELAY_RATE": "Laju Delay Historis Maskapai",
    "ORIGIN_DELAY_RATE": "Laju Delay Historis Bandara Asal",
    "DEST_DELAY_RATE": "Laju Delay Historis Bandara Tujuan",
    "ROUTE_DELAY_RATE": "Laju Delay Historis Rute",
    "AIRLINE_HOUR_DELAY_RATE": "Laju Delay Maskapai x Jam",
    "ORIGIN_HOUR_DELAY_RATE": "Laju Delay Bandara Asal x Jam",
    "DAY_HOUR_DELAY_RATE": "Laju Delay Hari x Jam",
    "ORIGIN_VOLUME_LOG": "Kepadatan Bandara Asal (log volume)",
    "DEST_VOLUME_LOG": "Kepadatan Bandara Tujuan (log volume)",
}

SMOOTHING_M = 50.0


def _write_parquet_atomik(df: pl.DataFrame, dest: Path) -> None:
    """Menulis DataFrame Polars ke Parquet ZSTD secara atomik."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".parquet.part")
    df.write_parquet(tmp, compression="zstd")
    os.replace(tmp, dest)


def _write_json_atomik(payload: dict, dest: Path) -> None:
    """Menulis dictionary JSON secara atomik."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".json.part")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, dest)


def _muat_data_dasar(silver_path: Path) -> pl.DataFrame:
    """Memuat kolom fitur pra-keberangkatan + target secara hemat memori lewat Polars LazyFrame."""
    kolom_wajib = [
        "MONTH",
        "DAY_OF_WEEK",
        "DEP_HOUR",
        "AIRLINE",
        "ORIGIN_AIRPORT",
        "DESTINATION_AIRPORT",
        "DISTANCE",
        "SCHEDULED_TIME",
        "ARRIVAL_DELAY",
        "CANCELLED",
        "DIVERTED",
    ]
    lf = (
        pl.scan_parquet(silver_path)
        .select(kolom_wajib)
        .filter(
            (pl.col("CANCELLED") == 0)
            & (pl.col("DIVERTED") == 0)
            & pl.col("ARRIVAL_DELAY").is_not_null()
            & pl.col("DEP_HOUR").is_not_null()
            & pl.col("DISTANCE").is_not_null()
            & pl.col("SCHEDULED_TIME").is_not_null()
            & (pl.col("SCHEDULED_TIME") > 0)
        )
        .with_columns(
            (pl.col("ARRIVAL_DELAY") > 15).cast(pl.Int8).alias("IS_DELAYED"),
            (pl.col("DISTANCE").cast(pl.Float32) / pl.col("SCHEDULED_TIME").cast(pl.Float32)).alias("SCHEDULED_SPEED"),
        )
        .drop(["ARRIVAL_DELAY", "CANCELLED", "DIVERTED"])
    )
    return lf.collect()


def _terapkan_encoding_dari_sumber(
    target_df: pl.DataFrame,
    ref_df: pl.DataFrame,
    prior: float,
    smoothing_m: float = SMOOTHING_M,
) -> pl.DataFrame:
    """Menghitung target encoding m-estimate dari `ref_df` dan menggabungkannya ke `target_df`."""
    prior_f32 = np.float32(prior)
    out = target_df
    for keys, col_name in ENCODING_SPECS:
        tbl = ref_df.group_by(keys).agg(
            ((pl.col("IS_DELAYED").sum().cast(pl.Float64) + smoothing_m * prior) / (pl.len() + smoothing_m))
            .cast(pl.Float32)
            .alias(col_name)
        )
        out = out.join(tbl, on=keys, how="left").with_columns(pl.col(col_name).fill_null(prior_f32))
    return out


def _bangun_fitur_oof(
    train_sampled: pl.DataFrame,
    train_full_ref: pl.DataFrame,
    test_df: pl.DataFrame,
    prior: float,
    n_folds: int = 5,
    seed: int = 42,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Menyusun fitur historis secara bebas kebocoran (K-Fold OOF untuk latih, ref penuh untuk uji)."""
    rng = np.random.default_rng(seed)
    folds = rng.integers(0, n_folds, size=train_sampled.height)
    train_with_fold = train_sampled.with_columns(pl.Series("_fold", folds))

    bagian_oof: list[pl.DataFrame] = []
    for k in range(n_folds):
        ref_k = train_with_fold.filter(pl.col("_fold") != k)
        val_k = train_with_fold.filter(pl.col("_fold") == k).drop("_fold")
        if val_k.is_empty():
            continue
        prior_k = float(ref_k["IS_DELAYED"].mean()) if not ref_k.is_empty() else prior
        bagian_oof.append(_terapkan_encoding_dari_sumber(val_k, ref_k if not ref_k.is_empty() else val_k, prior_k))

    train_encoded = pl.concat(bagian_oof)
    test_encoded = _terapkan_encoding_dari_sumber(test_df, train_full_ref, prior)

    # Fitur struktural kepadatan bandara (dihitung dari split latih saja)
    vol_asal = train_full_ref.group_by("ORIGIN_AIRPORT").agg(
        pl.len().cast(pl.Float64).log1p().cast(pl.Float32).alias("ORIGIN_VOLUME_LOG")
    )
    vol_tujuan = train_full_ref.group_by("DESTINATION_AIRPORT").agg(
        pl.len().cast(pl.Float64).log1p().cast(pl.Float32).alias("DEST_VOLUME_LOG")
    )

    zero_f32 = np.float32(0.0)
    train_encoded = (
        train_encoded.join(vol_asal, on="ORIGIN_AIRPORT", how="left")
        .join(vol_tujuan, on="DESTINATION_AIRPORT", how="left")
        .with_columns(
            pl.col("ORIGIN_VOLUME_LOG").fill_null(zero_f32),
            pl.col("DEST_VOLUME_LOG").fill_null(zero_f32),
        )
    )
    test_encoded = (
        test_encoded.join(vol_asal, on="ORIGIN_AIRPORT", how="left")
        .join(vol_tujuan, on="DESTINATION_AIRPORT", how="left")
        .with_columns(
            pl.col("ORIGIN_VOLUME_LOG").fill_null(zero_f32),
            pl.col("DEST_VOLUME_LOG").fill_null(zero_f32),
        )
    )
    return train_encoded, test_encoded


def _ke_matriks_numpy(df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Mengonversi fitur dan target Polars langsung ke array NumPy float32 (hemat RAM, tanpa Pandas)."""
    x = df.select([pl.col(c).cast(pl.Float32) for c in FEATURE_COLS]).to_numpy().astype(np.float32, copy=False)
    y = df["IS_DELAYED"].to_numpy().astype(np.int8, copy=False)
    return x, y


def _cari_threshold_f1(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Memilih ambang probabilitas optimal untuk F1-score pada split validasi (tanpa menyentuh data uji)."""
    best_thr = 0.25
    best_f1 = -1.0
    for thr in np.linspace(0.12, 0.50, 39):
        pred = (y_prob >= thr).astype(np.int8)
        score = float(f1_score(y_true, pred, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)
    return round(best_thr, 3)


def _hitung_metrik(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> dict[str, float]:
    """Menghitung paket metrik klasifikasi standar (ROC-AUC, PR-AUC, F1, Precision, Recall, Accuracy)."""
    y_pred = (y_prob >= threshold).astype(np.int8)
    has_two_classes = len(np.unique(y_true)) == 2
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4) if has_two_classes else 0.5,
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4) if has_two_classes else 0.0,
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4) if has_two_classes else 0.5,
    }


def train_and_evaluate(
    processed_dir: Path = PROCESSED_DIR,
    max_train_rows: int = 600_000,
    perm_sample_rows: int = 25_000,
    seed: int = 42,
) -> dict:
    """Melatih model prediksi keterlambatan, mengevaluasi pada split masa depan, dan menyimpan artefak."""
    t0 = time.perf_counter()
    processed_dir = Path(processed_dir)
    silver_path = processed_dir / CLEAN_FLIGHTS_NAME
    if not silver_path.exists():
        raise FileNotFoundError(f"Lapisan Silver tidak ditemukan: {silver_path}")

    LOG.info("Memuat kolom fitur pra-keberangkatan dari %s ...", silver_path)
    df = _muat_data_dasar(silver_path)
    total_valid = df.height
    if total_valid < 10:
        raise ValueError(f"Jumlah baris valid terlalu sedikit untuk pemodelan ML: {total_valid}")

    # Split kronologis: Jan–Okt 2015 (Latih) vs Nov–Des 2015 (Uji); fallback 80/20 untuk fixture sintetis kecil
    ada_split_bulan = df.filter(pl.col("MONTH") <= 10).height >= 20 and df.filter(pl.col("MONTH") >= 11).height >= 10
    if ada_split_bulan:
        train_all = df.filter(pl.col("MONTH") <= 10)
        test_df = df.filter(pl.col("MONTH") >= 11)
        skema_split = "Kronologis: Latih Jan–Okt 2015 vs Uji Nov–Des 2015"
    else:
        cut = max(int(total_valid * 0.8), 6)
        train_all = df.slice(0, cut)
        test_df = df.slice(cut)
        skema_split = "Urutan baris 80% Latih vs 20% Uji (dataset uji kecil)"

    train_total_rows = train_all.height
    test_total_rows = test_df.height
    prior = float(train_all["IS_DELAYED"].mean() or 0.0)

    LOG.info(
        "Split data (%s): latih=%s baris (delay=%.2f%%), uji=%s baris",
        skema_split,
        f"{train_total_rows:,}",
        prior * 100.0,
        f"{test_total_rows:,}",
    )

    # Strategi hemat memori: sampling acak terukur pada split latih sebelum encoding OOF & matriks float32
    if train_all.height > max_train_rows:
        train_sampled = train_all.sample(n=max_train_rows, with_replacement=False, seed=seed)
        sampled_flag = True
    else:
        train_sampled = train_all
        sampled_flag = False

    n_folds = 5 if train_sampled.height >= 25 else 2
    train_encoded, test_encoded = _bangun_fitur_oof(
        train_sampled=train_sampled,
        train_full_ref=train_all,
        test_df=test_df,
        prior=prior,
        n_folds=n_folds,
        seed=seed,
    )

    x_train_full, y_train_full = _ke_matriks_numpy(train_encoded)
    x_test, y_test = _ke_matriks_numpy(test_encoded)

    # Pisahkan 15% dari split latih sebagai validasi internal pemilihan threshold (tanpa menyentuh data uji)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y_train_full))
    val_size = max(int(len(idx) * 0.15), 2)
    val_idx, fit_idx = idx[:val_size], idx[val_size:]
    x_fit, y_fit = x_train_full[fit_idx], y_train_full[fit_idx]
    x_val, y_val = x_train_full[val_idx], y_train_full[val_idx]

    LOG.info(
        "Melatih HistGradientBoostingClassifier pada %s baris x %d fitur (float32) ...",
        f"{len(y_fit):,}",
        x_fit.shape[1],
    )
    t_fit = time.perf_counter()
    model = HistGradientBoostingClassifier(
        max_iter=200,
        max_depth=6,
        learning_rate=0.06,
        min_samples_leaf=100 if len(y_fit) >= 1_000 else 2,
        l2_regularization=2.0,
        early_stopping=len(y_fit) >= 1_000,
        validation_fraction=0.1 if len(y_fit) >= 1_000 else None,
        random_state=seed,
    )
    model.fit(x_fit, y_fit)
    fit_seconds = round(time.perf_counter() - t_fit, 2)

    val_prob = model.predict_proba(x_val)[:, 1] if len(model.classes_) == 2 else np.full(len(y_val), prior)
    best_threshold = _cari_threshold_f1(y_val, val_prob)

    # Evaluasi pada data uji masa depan (Nov–Des 2015)
    test_prob = model.predict_proba(x_test)[:, 1] if len(model.classes_) == 2 else np.full(len(y_test), prior)
    metrik_model = _hitung_metrik(y_test, test_prob, threshold=best_threshold)

    # Pembanding baseline: DummyClassifier(strategy='stratified')
    dummy = DummyClassifier(strategy="stratified", random_state=seed)
    dummy.fit(x_fit, y_fit)
    dummy_prob = dummy.predict_proba(x_test)[:, 1] if len(dummy.classes_) == 2 else np.full(len(y_test), prior)
    metrik_baseline = _hitung_metrik(y_test, dummy_prob, threshold=0.5)

    # Confusion Matrix pada data uji
    y_test_pred = (test_prob >= best_threshold).astype(np.int8)
    cm = confusion_matrix(y_test, y_test_pred, labels=[0, 1])
    total_cm = max(int(cm.sum()), 1)
    cm_df = pl.DataFrame(
        {
            "aktual": ["Tepat Waktu (<=15 mnt)", "Tepat Waktu (<=15 mnt)", "Terlambat (>15 mnt)", "Terlambat (>15 mnt)"],
            "prediksi": ["Tepat Waktu", "Terlambat", "Tepat Waktu", "Terlambat"],
            "jumlah": [int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])],
            "persen_total": [
                round(int(cm[0, 0]) * 100.0 / total_cm, 2),
                round(int(cm[0, 1]) * 100.0 / total_cm, 2),
                round(int(cm[1, 0]) * 100.0 / total_cm, 2),
                round(int(cm[1, 1]) * 100.0 / total_cm, 2),
            ],
        }
    )

    # Permutation Feature Importance pada sampel acak data uji (hemat waktu & memori)
    n_perm = min(perm_sample_rows, len(y_test))
    perm_idx = rng.choice(len(y_test), size=n_perm, replace=False) if len(y_test) > n_perm else np.arange(len(y_test))
    has_two_perm = len(np.unique(y_test[perm_idx])) == 2
    perm_res = permutation_importance(
        model,
        x_test[perm_idx],
        y_test[perm_idx],
        scoring="roc_auc" if has_two_perm else "accuracy",
        n_repeats=5 if n_perm >= 100 else 2,
        random_state=seed,
        n_jobs=1,
    )
    fi_df = pl.DataFrame(
        {
            "fitur": list(FEATURE_COLS),
            "label_fitur": [FEATURE_LABELS[c] for c in FEATURE_COLS],
            "importance_mean": [round(float(v), 5) for v in perm_res.importances_mean],
            "importance_std": [round(float(v), 5) for v in perm_res.importances_std],
        }
    ).sort("importance_mean", descending=True)

    # Kalibrasi risiko prediksi vs aktual per jam keberangkatan (0-23) & per maskapai pada split uji
    test_eval_df = test_df.select(["DEP_HOUR", "AIRLINE", "IS_DELAYED"]).with_columns(
        pl.Series("prob_delay", test_prob.astype(np.float32))
    )
    risiko_jam_df = (
        test_eval_df.group_by("DEP_HOUR")
        .agg(
            pl.len().cast(pl.Int64).alias("jumlah_uji"),
            (pl.col("IS_DELAYED").mean() * 100.0).round(2).alias("tingkat_delay_aktual"),
            (pl.col("prob_delay").mean() * 100.0).round(2).alias("prob_delay_prediksi"),
        )
        .rename({"DEP_HOUR": "jam"})
        .sort("jam")
    )
    risiko_maskapai_df = (
        test_eval_df.group_by("AIRLINE")
        .agg(
            pl.len().cast(pl.Int64).alias("jumlah_uji"),
            (pl.col("IS_DELAYED").mean() * 100.0).round(2).alias("tingkat_delay_aktual"),
            (pl.col("prob_delay").mean() * 100.0).round(2).alias("prob_delay_prediksi"),
        )
        .rename({"AIRLINE": "kode_maskapai"})
        .sort("tingkat_delay_aktual", descending=True)
    )

    ringkasan = {
        "model": "HistGradientBoostingClassifier (scikit-learn)",
        "target": "IS_DELAYED (ARRIVAL_DELAY > 15 menit pada penerbangan terlaksana)",
        "skema_split": skema_split,
        "jumlah_baris_valid": total_valid,
        "jumlah_latih_penuh": train_total_rows,
        "jumlah_latih_fit": len(y_fit),
        "jumlah_validasi_threshold": len(y_val),
        "jumlah_uji": test_total_rows,
        "sampling_latih_aktif": sampled_flag,
        "jumlah_fitur": len(FEATURE_COLS),
        "threshold_optimal": best_threshold,
        "laju_delay_latih_persen": round(prior * 100.0, 2),
        "laju_delay_uji_persen": round(float(y_test.mean()) * 100.0, 2),
        "durasi_latih_detik": fit_seconds,
        "durasi_total_detik": round(time.perf_counter() - t0, 2),
        "strategi_hemat_memori": [
            "Column projection & filter out-of-core di Polars LazyFrame (hanya membaca 11 kolom relevan)",
            "Downcasting matriks fitur ke NumPy float32 (menghemat ~50% RAM vs float64, tanpa Pandas)",
            f"Sampling terukur maks {max_train_rows:,} baris latih + 5-fold OOF encoding + HistGradientBoosting berbasis histogram",
            "Dashboard hanya membaca artefak evaluasi ringkas (< 25 KB), tanpa melatih ulang model saat runtime",
        ],
        "metrik_uji": metrik_model,
        "metrik_baseline": metrik_baseline,
        "fitur_terpenting": fi_df.row(0, named=True)["label_fitur"],
    }

    _write_json_atomik(ringkasan, processed_dir / MODEL_EVAL_JSON)
    _write_parquet_atomik(cm_df, processed_dir / MODEL_CM_PARQUET)
    _write_parquet_atomik(fi_df, processed_dir / MODEL_FI_PARQUET)
    _write_parquet_atomik(risiko_jam_df, processed_dir / MODEL_JAM_PARQUET)
    _write_parquet_atomik(risiko_maskapai_df, processed_dir / MODEL_MASKAPAI_PARQUET)

    LOG.info(
        "Model selesai dalam %.2f dtk | ROC-AUC=%.4f (baseline=%.4f) | PR-AUC=%.4f | F1=%.4f (thr=%.3f)",
        ringkasan["durasi_total_detik"],
        metrik_model["roc_auc"],
        metrik_baseline["roc_auc"],
        metrik_model["pr_auc"],
        metrik_model["f1_score"],
        best_threshold,
    )
    return ringkasan


def main(argv: list[str] | None = None) -> int:
    """Entrypoint CLI untuk melatih dan mengevaluasi model prediksi keterlambatan."""
    parser = argparse.ArgumentParser(description="Pelatihan & evaluasi model ML prediksi delay US DOT 2015.")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR, help="Direktori data olahan")
    parser.add_argument("--max-train-rows", type=int, default=600_000, help="Batas baris sampel latih")
    parser.add_argument("--verbose", action="store_true", help="Tampilkan log DEBUG")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        stream=sys.stdout,
        force=True,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )

    try:
        train_and_evaluate(processed_dir=args.processed_dir, max_train_rows=args.max_train_rows)
    except (FileNotFoundError, ValueError, OSError) as exc:
        LOG.error("Gagal menjalankan pipeline ML: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
