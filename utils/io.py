# io.py
from __future__ import annotations

import re
from contextlib import ExitStack
import pandas as pd
import streamlit as st
from processing.standard_cleaning import (
    CANONICAL_MEDIA_TYPES,
    get_unrecognized_media_types,
    normalize_media_type_value,
)


def _normalize_numeric_upload_series(series: pd.Series, *, prefer_integer: bool = False) -> pd.Series:
    """
    Coerce uploaded numeric columns safely.

    If `prefer_integer` is True, keep nullable Int64 only when every non-null
    parsed value is effectively whole-numbered; otherwise preserve as float.
    """
    numeric = pd.to_numeric(series, errors="coerce")
    if not prefer_integer:
        return numeric.fillna(0)

    non_null = numeric.dropna()
    if non_null.empty:
        return numeric.fillna(0).astype("Int64")

    whole_number_mask = (non_null % 1).abs() < 1e-9
    if bool(whole_number_mask.all()):
        return numeric.fillna(0).astype("Int64")

    return numeric.fillna(0)

def detect_original_ave_col(df: pd.DataFrame) -> str | None:
    """
    Detect the original AVE column name from uploaded data, such as:
    AVE(USD), AVE(CAD), or AVE.
    """
    ave_candidates = [
        col for col in df.columns if re.match(r"^AVE\([A-Z]{2,3}\)$", str(col))
    ]
    if not ave_candidates and "AVE" in df.columns:
        ave_candidates = ["AVE"]
    return ave_candidates[0] if ave_candidates else None


AGILITY_SOURCE_ROW_COLUMN = "_agility_source_row"


def normalize_uploaded_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Normalize uploaded CSV/XLSX data into a consistent internal schema
    regardless of whether the file is raw, app-produced, or partially transformed.
    """
    # Drop near-empty rows early
    df = df.dropna(thresh=3).copy()

    # Some exports carry both columns. Match the upload quality report and treat
    # `Media Type` as the media type, keeping the other column for provenance.
    if "Media Type" in df.columns and "Type" in df.columns:
        df.rename(columns={"Type": "Source Type"}, inplace=True)

    # Standardize likely variant column names into one schema
    rename_map = {
        "Media Type": "Type",
        "Coverage Snippet": "Snippet",
        "Province/State": "Prov/State",
    }
    for col in df.columns:
        normalized_col = re.sub(r"[^a-z0-9]", "", str(col).lower())
        if normalized_col == "syndicationid" and col != "SyndicationId":
            rename_map[col] = "SyndicationId"
    df.rename(columns=rename_map, inplace=True)

    # Add Mentions if missing
    if "Mentions" not in df.columns:
        df["Mentions"] = 1

    # Normalize Impressions safely
    if "Impressions" in df.columns:
        df["Impressions"] = _normalize_numeric_upload_series(
            df["Impressions"],
            prefer_integer=True,
        )

    # Normalize AVE column variants to internal working name: AVE
    ave_candidates = [
        col for col in df.columns if re.match(r"^AVE\([A-Z]{2,3}\)$", str(col))
    ]
    if not ave_candidates and "AVE" in df.columns:
        ave_candidates = ["AVE"]

    if ave_candidates:
        original_ave_col = ave_candidates[0]
        df.rename(columns={original_ave_col: "AVE"}, inplace=True)
        df["AVE"] = pd.to_numeric(df["AVE"], errors="coerce").fillna(0)

    # Build unified Date column if needed
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    elif "Published Date" in df.columns and "Published Time" in df.columns:
        published_date = pd.to_datetime(df["Published Date"], errors="coerce")
        published_time = df["Published Time"].fillna("").astype(str).str.strip()

        df["Date"] = pd.to_datetime(
            published_date.dt.strftime("%Y-%m-%d").fillna("") + " " + published_time,
            errors="coerce"
        )
    elif "Published Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Published Date"], errors="coerce")

    # Drop raw date columns once Date exists
    if "Date" in df.columns:
        df.drop(["Published Date", "Published Time"], axis=1, inplace=True, errors="ignore")

    # Normalize text-like columns safely
    text_columns = [
        "Headline", "Snippet", "Outlet", "Author", "URL", "Type",
        "Sentiment", "Continent", "Country", "Prov/State", "City", "Language", "SyndicationId"
    ]
    for col in text_columns:
        if col in df.columns:
            df[col] = df[col].fillna("").astype(str)

    if "Type" in df.columns:
        df["Type"] = df["Type"].map(lambda value: normalize_media_type_value(value, merge_online=False))

    # Drop columns not needed for app processing
    df.drop(
        [
            "Timezone",
            "Word Count",
            "Duration",
            "Folders",
            "Notes",
            "County",
            "Saved Date",
            "Edited Date",
        ],
        axis=1,
        inplace=True,
        errors="ignore"
    )

    # Move Date to front
    if "Date" in df.columns:
        date_col = df.pop("Date")
        df.insert(0, "Date", date_col)

    return df


def build_upload_quality_report(df_raw: pd.DataFrame, df_normalized: pd.DataFrame) -> dict:
    """
    Build a lightweight upload-quality report for issues that were recoverable
    during normalization but may affect downstream workflows.
    """
    report = {
        "warnings": [],
        "date_issue_examples": pd.DataFrame(),
        "date_issue_indices": [],
        "date_issue_row_numbers": [],
        "media_type_issue_examples": pd.DataFrame(),
        "media_type_issue_indices": [],
        "media_type_issue_row_numbers": [],
        "unrecognized_media_type_examples": pd.DataFrame(),
        "unrecognized_media_type_values": [],
        "podcast_row_count": 0,
    }

    if df_raw is None or df_raw.empty:
        return report

    # These inputs are inspected only; copying whole uploads adds no isolation.
    raw = df_raw
    normalized = df_normalized if isinstance(df_normalized, pd.DataFrame) else pd.DataFrame()

    def _non_blank_text(series: pd.Series) -> pd.Series:
        return series.fillna("").astype(str).str.strip()

    date_source_mask = pd.Series(False, index=raw.index)
    date_source_description = None

    if "Published Date" in raw.columns and "Published Time" in raw.columns:
        published_date_text = _non_blank_text(raw["Published Date"])
        published_time_text = _non_blank_text(raw["Published Time"])
        date_source_mask = (published_date_text != "") | (published_time_text != "")
        date_source_description = "Published Date / Published Time"
        date_example_df = pd.DataFrame(
            {
                "Published Date": published_date_text,
                "Published Time": published_time_text,
            },
            index=raw.index,
        )
    elif "Published Date" in raw.columns:
        published_date_text = _non_blank_text(raw["Published Date"])
        date_source_mask = published_date_text != ""
        date_source_description = "Published Date"
        date_example_df = pd.DataFrame({"Published Date": published_date_text}, index=raw.index)
    elif "Date" in raw.columns:
        raw_date_text = _non_blank_text(raw["Date"])
        date_source_mask = raw_date_text != ""
        date_source_description = "Date"
        date_example_df = pd.DataFrame({"Date": raw_date_text}, index=raw.index)
    else:
        date_example_df = pd.DataFrame(index=raw.index)

    if "Date" in normalized.columns and bool(date_source_mask.any()):
        normalized_dates = pd.to_datetime(normalized["Date"], errors="coerce")
        invalid_mask = date_source_mask & normalized_dates.isna()
        invalid_row_numbers = (raw.index[invalid_mask] + 2).tolist()
        invalid_indices = raw.index[invalid_mask].tolist()

        if invalid_row_numbers:
            report["date_issue_indices"] = invalid_indices
            report["date_issue_row_numbers"] = invalid_row_numbers
            example_numbers = invalid_row_numbers[:5]
            example_text = ", ".join(str(num) for num in example_numbers)
            if len(invalid_row_numbers) > 5:
                example_text += ", ..."

            report["warnings"].append(
                {
                    "title": "Some date values could not be parsed",
                    "message": (
                        f"{len(invalid_row_numbers)} uploaded row(s) had values in {date_source_description} "
                        f"that could not be converted into `Date`. Example row numbers: {example_text}."
                    ),
                }
            )

            examples = date_example_df.loc[invalid_mask].copy().head(5)
            examples.insert(0, "Source Row", (examples.index + 2).astype(int))
            report["date_issue_examples"] = examples.reset_index(drop=True)

    media_type_source_col = None
    if "Media Type" in raw.columns:
        media_type_source_col = "Media Type"
    elif "Type" in raw.columns:
        media_type_source_col = "Type"

    if media_type_source_col and "Type" in normalized.columns:
        raw_media_type = _non_blank_text(raw[media_type_source_col])
        normalized_media_type = _non_blank_text(normalized["Type"])
        missing_media_type_mask = normalized_media_type == ""
        missing_media_type_row_numbers = (raw.index[missing_media_type_mask] + 2).tolist()
        missing_media_type_indices = raw.index[missing_media_type_mask].tolist()

        if missing_media_type_row_numbers:
            report["media_type_issue_indices"] = missing_media_type_indices
            report["media_type_issue_row_numbers"] = missing_media_type_row_numbers
            example_numbers = missing_media_type_row_numbers[:5]
            example_text = ", ".join(str(num) for num in example_numbers)
            if len(missing_media_type_row_numbers) > 5:
                example_text += ", ..."

            report["warnings"].append(
                {
                    "title": "Some rows are missing media type",
                    "message": (
                        f"{len(missing_media_type_row_numbers)} uploaded row(s) have no media type value. "
                        f"Example row numbers: {example_text}."
                    ),
                }
            )

            examples = pd.DataFrame(
                {
                    "Source Row": (raw.index[missing_media_type_mask] + 2).astype(int),
                    media_type_source_col: raw_media_type.loc[missing_media_type_mask],
                }
            ).head(5)
            report["media_type_issue_examples"] = examples.reset_index(drop=True)

        podcast_mask = normalized_media_type.str.upper().eq("PODCAST")
        podcast_count = int(podcast_mask.sum())
        report["podcast_row_count"] = podcast_count
        if podcast_count:
            report["warnings"].append(
                {
                    "title": "Podcast coverage has no Effective Reach model",
                    "message": (
                        f"{podcast_count} podcast row(s) will be included in cleaning, grouping, and analysis. "
                        "Effective Reach is not currently calculated for podcast coverage."
                    ),
                }
            )

        recognized_media_types = CANONICAL_MEDIA_TYPES
        unrecognized_media_types = get_unrecognized_media_types(normalized["Type"], merge_online=False)
        if unrecognized_media_types:
            unrecognized_mask = (
                normalized_media_type != ""
            ) & ~normalized_media_type.isin(recognized_media_types)
            unrecognized_row_numbers = (raw.index[unrecognized_mask] + 2).tolist()
            type_examples = ", ".join(unrecognized_media_types[:5])
            if len(unrecognized_media_types) > 5:
                type_examples += ", ..."

            example_row_text = ""
            if unrecognized_row_numbers:
                example_numbers = ", ".join(str(num) for num in unrecognized_row_numbers[:5])
                if len(unrecognized_row_numbers) > 5:
                    example_numbers += ", ..."
                example_row_text = f" Example row numbers: {example_numbers}."

            report["unrecognized_media_type_values"] = unrecognized_media_types
            report["warnings"].append(
                {
                    "title": "Some media types are unrecognized",
                    "message": (
                        f"The app does not currently normalize these media type value(s): {type_examples}."
                        f"{example_row_text}"
                    ),
                }
            )

            examples = pd.DataFrame(
                {
                    "Source Row": (raw.index[unrecognized_mask] + 2).astype(int),
                    media_type_source_col: raw_media_type.loc[unrecognized_mask],
                    "Normalized Type": normalized_media_type.loc[unrecognized_mask],
                }
            ).head(5)
            report["unrecognized_media_type_examples"] = examples.reset_index(drop=True)

    return report


def read_uploaded_file(uploaded_file, *, session_state=None) -> pd.DataFrame:
    """
    Read CSV/XLSX with the existing parser, reusing the current upload on reruns.

    Cache only file/sheet metadata; df_untouched remains the single raw dataframe.
    File IDs come from Streamlit, so replacing even a same-named file reloads it.
    """
    if uploaded_file is None:
        return pd.DataFrame()

    file_name = uploaded_file.name.lower()
    file_id = getattr(uploaded_file, "file_id", None)
    can_reuse = session_state is not None and file_id is not None

    with ExitStack() as stack:
        excel_file = None
        sheet = None
        if file_name.endswith(".xlsx"):
            metadata = session_state.get("_upload_sheet_metadata", {}) if can_reuse else {}
            if metadata.get("file_id") == file_id and "sheet_names" in metadata:
                sheet_names = metadata["sheet_names"]
            else:
                uploaded_file.seek(0)
                excel_file = stack.enter_context(pd.ExcelFile(uploaded_file))
                sheet_names = excel_file.sheet_names
                if can_reuse:
                    session_state["_upload_sheet_metadata"] = {
                        "file_id": file_id,
                        "sheet_names": sheet_names,
                    }
            sheet = st.selectbox("Select a sheet:", sheet_names) if len(sheet_names) > 1 else sheet_names[0]
        elif not file_name.endswith(".csv"):
            return pd.DataFrame()

        upload_key = (file_id, file_name, sheet)
        if can_reuse and session_state.get("_parsed_upload_key") == upload_key:
            existing = session_state.get("df_untouched")
            if isinstance(existing, pd.DataFrame):
                return existing

        if file_name.endswith(".xlsx"):
            if excel_file is None:
                uploaded_file.seek(0)
                excel_file = stack.enter_context(pd.ExcelFile(uploaded_file))
            parsed = pd.read_excel(excel_file, sheet_name=sheet)
        else:
            uploaded_file.seek(0)
            # Preserve per-chunk type inference, including mixed-type columns.
            with pd.read_csv(uploaded_file, chunksize=5000) as reader:
                parsed = pd.concat(list(reader), ignore_index=True)

        if can_reuse:
            session_state["_parsed_upload_key"] = upload_key
            session_state.pop("_basic_cleaning_source_summary", None)
        return parsed
