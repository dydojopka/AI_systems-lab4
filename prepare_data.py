"""Подготовить локальный срез 10:00 из двух скачанных файлов Zenodo v3."""

import argparse
import hashlib
from pathlib import Path
from zipfile import ZipFile

import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
CSV = "DB_03_Live_Features_ANALYSIS_v3.csv"
PACKAGE = "Reproducibility_Experiment_211_Zenodo_v3.zip"
RESULTS = "Reproducibility_Experiment_211_v3/results/"
AUDIT = "r1_professional_match_verification.json"


def prepare(folder):
    # Контрольные суммы из карточки Zenodo. Проверяем версию до объединения.
    for name, md5 in [(CSV, "f1c2362395ab39d5510a0a008d1cbe26"),
                      (PACKAGE, "18ad19ff846fbeb903085ab4449792f3")]:
        with (folder / name).open("rb") as source:
            if hashlib.file_digest(source, "md5").hexdigest() != md5:
                raise ValueError(f"Контрольная сумма {name} не совпадает с Zenodo v3")

    parts = []
    scores = []
    total = 0
    for chunk in pd.read_csv(folder / CSV, chunksize=50000):
        total += len(chunk)
        parts.append(chunk.loc[chunk.minute.eq(10)].copy())
        # Отдельная таблица для аудита. Матч может пересекать границу частей.
        score = chunk[["match_id", "minute", "rad_kills", "dire_kills"]]
        scores.append(score.sort_values("minute").drop_duplicates("match_id", keep="last"))
    snapshot = pd.concat(parts, ignore_index=True)
    last = pd.concat(scores).sort_values(["minute", "match_id"]).drop_duplicates("match_id", keep="last")
    with ZipFile(folder / PACKAGE) as archive:
        with archive.open(RESULTS + "temporal_folds.csv") as dates:
            timeline = pd.read_csv(dates, dtype={"patch_label": str})
        audit = archive.read(RESULTS + AUDIT)

    # Сверяем источник и хронологию по идентификатору и победителю до удаления дубля поля.
    joined = snapshot.merge(timeline, on="match_id", how="outer", validate="one_to_one",
                            suffixes=("", "_check"))
    if not joined.radiant_win.eq(joined.radiant_win_check).all():
        raise ValueError("Различаются множества матчей или результаты игр")
    joined = joined.drop(columns=["radiant_win_check", "block", "patch"])
    joined = joined.sort_values(["start_time", "match_id"])
    print("Всего строк, срез 10:00, матчей в хронологии:", total, len(snapshot), len(timeline))
    DATA.mkdir(exist_ok=True)
    joined.to_csv(DATA / "pro_10min.zip", index=False,
                  compression={"method": "zip", "archive_name": "pro_10min.csv"})
    last.to_csv(DATA / "last_scores.zip", index=False,
                compression={"method": "zip", "archive_name": "last_scores.csv"})
    (DATA / AUDIT).write_bytes(audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Папка с исходными CSV и ZIP версии 3")
    prepare(parser.parse_args().folder)
