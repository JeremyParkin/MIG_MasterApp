import csv
import io
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from processing.agility_reimport import (
    AGILITY_SOURCE_ROW_COLUMN,
    agility_csv_matches_upload,
    agility_reimport_labels,
    build_agility_reimport_csv,
)
from processing.basic_cleaning_pipeline import run_basic_cleaning_pipeline
from utils.io import normalize_uploaded_dataframe


def test_reimport_preserves_original_csv_fields_and_order():
    source = (
        '\ufeffHeadline,Snippet,Outlet,Published Time,ID,Sentiment,Extra\r\n'
        '"  UPPER CASE  ","Line 1\r\nLine 2, ""quoted""",Outlet,01:02:03,00017,NEGATIVE,NA\r\n'
        '\r\n'
        'Duplicate,Snippet,Outlet,01:02:03,00018,NEUTRAL,\r\n'
        'Another,Snippet,Outlet,01:02:04,00019,POSITIVE,NULL\r\n'
    ).encode()
    assert agility_csv_matches_upload(source, pd.read_csv(io.BytesIO(source)))
    output = build_agility_reimport_csv(source, {2: "NOT AVAILABLE", 0: "POSITIVE"})
    assert output.startswith(b"\xef\xbb\xbf")
    rows = list(csv.reader(io.StringIO(output.decode("utf-8-sig"), newline="")))
    assert rows == [
        ["Headline", "Snippet", "Outlet", "Published Time", "ID", "Sentiment", "Extra"],
        ["  UPPER CASE  ", 'Line 1\r\nLine 2, "quoted"', "Outlet", "01:02:03", "00017", "POSITIVE", "NA"],
        ["Another", "Snippet", "Outlet", "01:02:04", "00019", "NOT AVAILABLE", "NULL"],
    ]


def test_reimport_requires_unambiguous_source_rows():
    source = b"Headline,Sentiment\nTitle,NEUTRAL,extra\n"
    assert not agility_csv_matches_upload(source, pd.read_csv(io.BytesIO(source)))
    source = b"Headline,Sentiment,Sentiment\nTitle,NEUTRAL,POSITIVE\n"
    assert not agility_csv_matches_upload(source, pd.read_csv(io.BytesIO(source)))


def test_reimport_uses_retained_sample_membership_and_keeps_sources_separate():
    def rows(ids, groups):
        return pd.DataFrame({AGILITY_SOURCE_ROW_COLUMN: ids, "Group ID": groups})

    state = {
        "df_traditional": rows([4, 2, 0, 5, 6], [2, 1, 1, 3, 1]),
        "sentiment_type": "3-way",
        "rapid_prepared_sentiment_scale": "3-way",
        "df_sentiment_rows": rows([0, 1, 2, 4, 5], [1, 1, 1, 2, 3]),
        "df_sentiment_unique": pd.DataFrame({
            "Group ID": [1, 2, 3],
            "AI Sentiment": ["POSITIVE", "NOT RELEVANT", None],
            "Assigned Sentiment": ["NEGATIVE", None, None],
        }),
        "df_jev_sentiment_rows": rows([0, 4, 6], [1, 2, 9]),
        "df_jev_sentiment_unique": pd.DataFrame({
            "Group ID": [1, 2, 9],
            "Jev Sentiment": ["NEUTRAL", "POSITIVE", "POSITIVE"],
            "Jev 5-Way Sentiment": ["NEUTRAL", "VERY POSITIVE", "VERY POSITIVE"],
        }),
    }
    assert agility_reimport_labels(state, rapid_eligible=True) == {
        "Sentiment": {0: "NEGATIVE", 2: "NEGATIVE", 4: "NOT AVAILABLE"},
        "Rapid Labeling": {0: "NEUTRAL", 4: "POSITIVE"},
    }
    assert list(agility_reimport_labels(state, rapid_eligible=False)) == ["Sentiment"]
    state["sentiment_type"] = "4-way"
    assert list(agility_reimport_labels(state, rapid_eligible=True)) == ["Rapid Labeling"]
    state["rapid_prepared_sentiment_scale"] = "5-way"
    assert agility_reimport_labels(state, rapid_eligible=True) == {}


def test_source_ids_follow_the_real_cleaning_pipeline():
    fixture = Path(__file__).parent / "fixtures" / "agility" / "agility_golden_corpus.csv"
    upload = pd.read_csv(fixture)
    assert agility_csv_matches_upload(fixture.read_bytes(), upload)
    normalized = normalize_uploaded_dataframe(upload)
    normalized[AGILITY_SOURCE_ROW_COLUMN] = normalized.index
    result = run_basic_cleaning_pipeline(normalized)
    retained = result["df_ai_grouped"][AGILITY_SOURCE_ROW_COLUMN]
    removed = result["df_dupes"][AGILITY_SOURCE_ROW_COLUMN]
    assert retained.is_unique
    assert not set(retained).intersection(removed)
    assert set(retained).union(removed, result["df_social"][AGILITY_SOURCE_ROW_COLUMN]) == set(normalized.index)


def test_download_page_requires_a_choice_only_when_both_sources_qualify(monkeypatch):
    monkeypatch.setenv("MIG_ENABLE_RAPID_LABELING", "1")
    rows = pd.DataFrame({AGILITY_SOURCE_ROW_COLUMN: [0], "Group ID": [1]})
    app = AppTest.from_file(str(Path(__file__).parents[1] / "pages" / "11-Download.py"))
    state = {
        "standard_step": True,
        "client_name": "Example",
        "export_name": "Example",
        "agility_original_csv": b"Headline,Sentiment\nStory,NEUTRAL\n",
        "df_traditional": rows,
        "sentiment_type": "3-way",
        "rapid_prepared_sentiment_scale": "3-way",
        "df_sentiment_rows": rows,
        "df_sentiment_unique": rows.assign(**{"AI Sentiment": "POSITIVE"}),
        "df_jev_sentiment_rows": rows,
        "df_jev_sentiment_unique": rows.assign(**{"Jev Sentiment": "NEGATIVE", "Jev 5-Way Sentiment": "VERY NEGATIVE"}),
    }
    for key, value in state.items():
        app.session_state[key] = value

    app.run()
    assert not app.exception
    picker = app.selectbox(key="_agility_reimport_source")
    assert picker.value is None
    assert picker.options == ["Sentiment (1 rows)", "Rapid Labeling (1 rows)"]
    assert not app.get("download_button")

    picker.select("Rapid Labeling").run()
    assert not app.exception
    assert [button.label for button in app.get("download_button")] == ["Download Agility re-import CSV"]

    app.session_state["rapid_prepared_sentiment_scale"] = "5-way"
    app.run()
    assert not app.exception
    assert not app.selectbox
    assert [button.label for button in app.get("download_button")] == ["Download Agility re-import CSV"]
