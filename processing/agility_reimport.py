from __future__ import annotations

import csv
import io

import pandas as pd

AGILITY_SOURCE_ROW_COLUMN = "_agility_source_row"
AGILITY_SENTIMENT_LABELS = {
    "POSITIVE": "POSITIVE",
    "NEUTRAL": "NEUTRAL",
    "NEGATIVE": "NEGATIVE",
    "NOT RELEVANT": "NOT AVAILABLE",
}


def _source_records(source: bytes):
    """Read CSV fields as text while skipping physical blank lines, as upload does."""
    source_text = source.decode("utf-8-sig")
    stream = io.StringIO(source_text, newline="")
    reader = csv.reader(stream, strict=True)
    start = 0
    for record in reader:
        end = stream.tell()
        if source_text[start:end].strip():
            yield record
        start = end


def agility_csv_matches_upload(source: bytes, parsed: pd.DataFrame) -> bool:
    """Allow source-row positions only for unambiguous, rectangular uploads."""
    try:
        records = _source_records(source)
        header = next(records, [])
        if (
            header.count("Sentiment") != 1
            or len(header) != len(parsed.columns)
            or AGILITY_SOURCE_ROW_COLUMN in parsed.columns
            or not parsed.index.equals(pd.RangeIndex(len(parsed)))
            or b"\x00" in source
        ):
            return False
        row_count = 0
        for record in records:
            if len(record) != len(header):
                return False
            row_count += 1
        return row_count == len(parsed)
    except (csv.Error, UnicodeError):
        return False


def agility_reimport_labels(session_state, *, rapid_eligible: bool) -> dict[str, dict[int, str]]:
    """Return the eligible row updates for each qualifying sentiment source."""
    from processing.analysis_context import apply_session_coverage_flag_policy
    from processing.download_exports import add_final_sentiment_columns
    from processing.rapid_resolution import HUMAN_SENTIMENT_SCALE_3_WAY, build_final_rapid_sentiment_frame

    retained = session_state.get("df_traditional")
    row_column = AGILITY_SOURCE_ROW_COLUMN
    identity_columns = [row_column, "Group ID"]
    if not isinstance(retained, pd.DataFrame) or not set(identity_columns).issubset(retained.columns):
        return {}

    retained = apply_session_coverage_flag_policy(retained, session_state, [])
    retained = retained.dropna(subset=identity_columns).drop_duplicates(subset=row_column, keep=False)
    retained_rows = pd.MultiIndex.from_frame(retained[identity_columns])
    sources = {}
    for title, prefix, is_three_way in (
        ("Sentiment", "sentiment", session_state.get("sentiment_type") == "3-way"),
        (
            "Rapid Labeling",
            "jev_sentiment",
            rapid_eligible and session_state.get("rapid_prepared_sentiment_scale") == HUMAN_SENTIMENT_SCALE_3_WAY,
        ),
    ):
        if not is_three_way:
            continue
        rows = session_state.get(f"df_{prefix}_rows")
        unique = session_state.get(f"df_{prefix}_unique")
        if (
            not isinstance(rows, pd.DataFrame) or not set(identity_columns).issubset(rows.columns)
            or not isinstance(unique, pd.DataFrame) or unique.empty or "Group ID" not in unique.columns
        ):
            continue
        if prefix == "sentiment":
            final = add_final_sentiment_columns(unique)["Final Sentiment"]
        else:
            final = build_final_rapid_sentiment_frame(unique)["Final Rapid Sentiment 3-Way"]
        labels_by_group = pd.Series(final.map(AGILITY_SENTIMENT_LABELS).array, index=unique["Group ID"])
        labels_by_group = labels_by_group[labels_by_group.index.notna() & ~labels_by_group.index.duplicated(keep=False)]
        eligible = rows.loc[pd.MultiIndex.from_frame(rows[identity_columns]).isin(retained_rows), identity_columns]
        eligible = eligible.dropna().drop_duplicates()
        labels = eligible.set_index(row_column)["Group ID"].map(labels_by_group).dropna()
        labels = labels[~labels.index.duplicated(keep=False)]
        if not labels.empty:
            sources[title] = labels.to_dict()
    return sources


def build_agility_reimport_csv(source: bytes, labels: dict[int, str]) -> bytes:
    """Copy eligible original records in source order, replacing only Sentiment."""
    records = _source_records(source)
    header = next(records)
    sentiment_column = header.index("Sentiment")
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(header)
    written = 0
    for row_id, record in enumerate(records):
        if row_id in labels:
            record[sentiment_column] = labels[row_id]
            writer.writerow(record)
            written += 1
    if written != len(labels):
        raise ValueError("Some sentiment results could not be linked to the original CSV.")
    encoding = "utf-8-sig" if source.startswith(b"\xef\xbb\xbf") else "utf-8"
    return output.getvalue().encode(encoding)
