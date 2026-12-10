from __future__ import annotations

import html
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from streamlit_tags import st_tags
from ui.insight_blocks import build_linked_example_blocks_html

from processing.analysis_context import (
    apply_session_coverage_flag_policy,
    build_analysis_context_required_message,
    build_sentiment_analysis_context_text,
    build_analysis_context_caption,
    format_qualitative_exclusion_caption,
    get_qualitative_coverage_flag_exclusions,
    get_analysis_context_payload,
    has_saved_analysis_context,
    init_analysis_context_state,
)
from processing.sentiment_config import (
    init_sentiment_config_state,
    calculate_representative_sample_size,
    prepare_sentiment_datasets,
    build_sentiment_configuration,
    get_sentiment_source_rows,
    DEFAULT_MAX_FULL_ROWS,
    SENTIMENT_SCHEME_OPTIONS,
    get_sentiment_labels,
    normalize_sentiment_type,
)
from processing.ai_sentiment import (
    init_ai_sentiment_state,
    ensure_ai_sentiment_columns,
    get_remaining_sentiment_rows,
    analyze_sentiment_worker,
    apply_sentiment_result_to_unique_df,
    cascade_sentiment_to_grouped_rows,
    reset_ai_sentiment_results,
    reset_sentiment_processing_state,
    DEFAULT_SENTIMENT_BATCH_SIZE,
    DEFAULT_SENTIMENT_MAX_WORKERS,
    DEFAULT_SENTIMENT_MODEL,
    DEFAULT_SENTIMENT_OBSERVATION_MODEL,
    build_sentiment_distribution,
    summarize_effective_sentiment_sources,
    generate_sentiment_observations,
)
from utils.api_meter import (
    init_api_meter,
    apply_usage_to_session,
    estimate_cost_usd,
    get_api_cost_usd,
)
from processing.report_observation_freshness import sentiment_observation_fingerprint
from utils.ai_checkpoints import record_checkpoint_progress, render_checkpoint_save_reminder, reset_workflow_checkpoints
from processing.agility_reimport import AGILITY_SOURCE_ROW_COLUMN
from ui.page_help import set_page_help_context

warnings.filterwarnings("ignore")

st.markdown('<div id="sentiment-top-anchor"></div>', unsafe_allow_html=True)
st.title("Sentiment")
st.session_state.setdefault("sentiment_section", "Setup")

if st.session_state.pop("sentiment_scroll_to_top", False):
    components.html(
        """
        <script>
        const anchor = window.parent.document.getElementById("sentiment-top-anchor");
        if (anchor) {
          anchor.scrollIntoView({behavior: "instant", block: "start"});
        } else {
          window.parent.scrollTo({top: 0, behavior: "instant"});
        }
        </script>
        """,
        height=0,
    )

if not st.session_state.get("standard_step", False):
    st.error("Please complete Basic Cleaning before trying this step.")
    st.stop()

if not has_saved_analysis_context(st.session_state):
    st.warning(build_analysis_context_required_message("Sentiment"))
    st.stop()

from ui.spot_checks_view import render_spot_checks_page

init_sentiment_config_state(st.session_state)
init_analysis_context_state(st.session_state)
init_ai_sentiment_state(st.session_state)
init_api_meter()
st.session_state.setdefault("sentiment_observation_output", {})
st.session_state.setdefault("sentiment_observation_include_nr", True)

sentiment_reset_toast_message = st.session_state.pop("sentiment_reset_toast_message", None)
if sentiment_reset_toast_message:
    st.toast(sentiment_reset_toast_message, icon="✅")

_last = st.session_state.get("__last_sentiment_batch_summary__")
if _last and st.session_state.get("sentiment_section") == "Run":
    st.success(f"Completed AI sentiment for {_last['done']} grouped storie(s) in {_last['elapsed']:.1f}s.")
    if _last["errors"]:
        with st.expander(f"Completed with {len(_last['errors'])} error(s)", expanded=False):
            for err in _last["errors"]:
                st.write(err)

source_rows = get_sentiment_source_rows(st.session_state.df_traditional)
population_size = len(source_rows)


def _get_sentiment_entity_terms() -> list[str]:
    payload = get_analysis_context_payload(st.session_state)
    terms: list[str] = []
    primary_name = str(payload.get("primary_name", "") or "").strip()
    if primary_name:
        terms.append(primary_name)
    terms.extend(payload.get("alternate_names", []))
    terms.extend(payload.get("spokespeople", []))
    terms.extend(payload.get("products", []))
    seen: set[str] = set()
    cleaned: list[str] = []
    for value in terms:
        text = str(value or "").strip()
        if not text:
            continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(text)
    return cleaned


def _get_sentiment_order(sentiment_type: str) -> list[str]:
    return get_sentiment_labels(sentiment_type)


def _get_sentiment_color_mapping() -> dict[str, str]:
    return {
        "POSITIVE": "#2ecc71",
        "BALANCED": "#38bdf8",
        "NEUTRAL": "#f1c40f",
        "NEGATIVE": "#e74c3c",
        "VERY POSITIVE": "#0f9d58",
        "SOMEWHAT POSITIVE": "#72cc4a",
        "SOMEWHAT NEGATIVE": "#e67e22",
        "VERY NEGATIVE": "#8e1f1f",
        "NOT RELEVANT": "#6b7280",
    }


def _build_distribution_view(sentiment_dist: pd.DataFrame, sentiment_type: str, include_not_relevant: bool) -> tuple[pd.DataFrame, alt.Chart]:
    order = _get_sentiment_order(sentiment_type)
    working = sentiment_dist.copy()

    if "Count" not in working.columns:
        working["Count"] = 0
    if "Grouped Stories" not in working.columns:
        working["Grouped Stories"] = 0

    if not include_not_relevant:
        working = working[working["Sentiment"] != "NOT RELEVANT"].copy()
        order = [item for item in order if item != "NOT RELEVANT"]

    total = int(working["Count"].sum())
    working["Share"] = working["Count"] / total if total > 0 else 0.0
    working["Sentiment"] = pd.Categorical(working["Sentiment"], categories=order, ordered=True)
    working = working.sort_values("Sentiment").reset_index(drop=True)
    working["Share Label"] = (working["Share"] * 100).map(lambda x: f"{x:.1f}%")

    color_mapping = _get_sentiment_color_mapping()
    color_scale = alt.Scale(
        domain=order,
        range=[color_mapping.get(sentiment, "#9ca3af") for sentiment in order],
    )

    base = alt.Chart(working).encode(
        y=alt.Y(
            "Sentiment:N",
            sort=order,
            axis=alt.Axis(title=None, labelLimit=220, labelPadding=10),
        )
    )

    bars = base.mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("Count:Q", axis=alt.Axis(title=None, grid=True, tickMinStep=1)),
        color=alt.Color("Sentiment:N", scale=color_scale, legend=None),
        tooltip=[
            "Sentiment",
            alt.Tooltip("Count:Q", format=",", title="Underlying stories"),
            alt.Tooltip("Grouped Stories:Q", format=",", title="Grouped stories"),
            alt.Tooltip("Share:Q", format=".1%", title="Share"),
        ],
    )

    text = base.mark_text(
        align="left",
        baseline="middle",
        dx=6,
        color="#F8FAFC",
        fontWeight=600,
    ).encode(
        x="Count:Q",
        text="Share Label:N",
    )

    chart = (
        (bars + text)
        .properties(height=max(180, 48 * len(working)))
        .configure_view(strokeWidth=0)
        .configure_axis(
            gridColor="rgba(148, 163, 184, 0.18)",
            domain=False,
            tickColor="rgba(148, 163, 184, 0.35)",
            labelColor="#E5E7EB",
            titleColor="#E5E7EB",
        )
    )

    return working, chart


def _build_sentiment_display_table(sentiment_table: pd.DataFrame) -> pd.DataFrame:
    working = sentiment_table.copy()
    if "Count" not in working.columns:
        working["Count"] = 0
    if "Grouped Stories" not in working.columns:
        working["Grouped Stories"] = 0
    if "Share Label" not in working.columns:
        share_series = pd.to_numeric(working.get("Share", pd.Series(index=working.index, dtype="float")), errors="coerce").fillna(0.0)
        working["Share Label"] = (share_series * 100).map(lambda x: f"{x:.1f}%")

    display_table = working.reindex(columns=["Sentiment", "Count", "Grouped Stories", "Share Label"]).rename(
        columns={
            "Count": "Underlying stories",
            "Grouped Stories": "Grouped stories",
            "Share Label": "Share",
        }
    )
    return display_table


def _format_effective_source_summary(source_summary: dict[str, int]) -> str:
    return (
        "Current labels in use: "
        f"Human {source_summary.get('human_input', 0):,} | "
        f"AI second opinion {source_summary.get('ai_second_opinion', 0):,} | "
        f"AI first pass {source_summary.get('ai_first_pass', 0):,} | "
        f"Unlabeled {source_summary.get('unlabeled', 0):,}"
    )


def _format_sample_mode(mode: str) -> str:
    return {
        "reuse_other_sample": "Reused tagging sample",
        "full": "Full eligible dataset",
        "representative": "Representative sample",
        "custom": "Custom sample",
    }.get(mode, str(mode))


st.markdown(
    """
    <style>
    .sentiment-step-note {
        margin: 0.15rem 0 1rem 0;
        color: rgba(250, 250, 250, 0.72);
        font-size: 0.95rem;
    }
    div[data-testid="stButton"] button {
        min-height: 2.8rem;
        font-weight: 600;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    div[data-testid="stButton"] button p {
        white-space: nowrap;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

step1, step2, step3, step4, step5 = st.columns(5, gap="small")
with step1:
    if st.button(
        "1. Setup",
        key="sentiment_nav_setup",
        use_container_width=True,
        type="primary" if st.session_state.sentiment_section == "Setup" else "secondary",
    ):
        st.session_state.sentiment_section = "Setup"
        st.session_state.sentiment_scroll_to_top = True
        st.rerun()
with step2:
    if st.button(
        "2. AI First Pass",
        key="sentiment_nav_run",
        use_container_width=True,
        type="primary" if st.session_state.sentiment_section == "Run" else "secondary",
    ):
        st.session_state.sentiment_section = "Run"
        st.session_state.sentiment_scroll_to_top = True
        st.rerun()
with step3:
    if st.button(
        "3. AI Second Opinion",
        key="sentiment_nav_pre_review",
        use_container_width=True,
        type="primary" if st.session_state.sentiment_section == "AI Pre-Review" else "secondary",
    ):
        st.session_state.sentiment_section = "AI Pre-Review"
        st.session_state.sentiment_scroll_to_top = True
        st.rerun()
with step4:
    if st.button(
        "4. Spot Checks",
        key="sentiment_nav_review",
        use_container_width=True,
        type="primary" if st.session_state.sentiment_section == "Spot Checks" else "secondary",
    ):
        st.session_state.sentiment_section = "Spot Checks"
        st.session_state.sentiment_scroll_to_top = True
        st.rerun()
with step5:
    if st.button(
        "5. Insights",
        key="sentiment_nav_distribution",
        use_container_width=True,
        type="primary" if st.session_state.sentiment_section == "Distribution" else "secondary",
    ):
        st.session_state.sentiment_section = "Distribution"
        st.session_state.sentiment_scroll_to_top = True
        st.rerun()


help_step = st.session_state.get("sentiment_section", "Setup")
if help_step == "Distribution":
    help_step = "Insights"
set_page_help_context(st.session_state, "Sentiment", help_step)


if st.session_state.sentiment_section == "Setup":
    st.session_state.sentiment_review_embedded = False
    st.subheader("Step 1: Prepare Sentiment Dataset & Configuration")
    st.caption("Sampling happens at the row level first, then the sampled rows are regrouped into unique stories.")

    reusable_tagging_sample = st.session_state.get("df_tagging_rows", None)
    has_reusable = isinstance(reusable_tagging_sample, pd.DataFrame) and not reusable_tagging_sample.empty

    options = [
        "Use full eligible dataset",
        "Use representative sample",
        "Set custom sample size",
    ]
    if has_reusable:
        options.insert(0, "Reuse tagging sample")

    default_index = 1 if population_size > DEFAULT_MAX_FULL_ROWS else 0
    if has_reusable:
        default_index = 0

    mode_label = st.radio(
        "Sentiment dataset mode",
        options=options,
        index=default_index,
    )

    if mode_label == "Reuse tagging sample":
        sample_mode = "reuse_other_sample"
    elif mode_label == "Use full eligible dataset":
        sample_mode = "full"
    elif mode_label == "Use representative sample":
        sample_mode = "representative"
    else:
        sample_mode = "custom"

    excluded_flags = get_qualitative_coverage_flag_exclusions(st.session_state)
    working_source_rows = source_rows
    if sample_mode != "reuse_other_sample":
        working_source_rows = apply_session_coverage_flag_policy(source_rows, st.session_state, excluded_flags)
        if excluded_flags:
            st.caption(format_qualitative_exclusion_caption(excluded_flags))

    population_size = len(working_source_rows)
    recommended_sample = calculate_representative_sample_size(population_size) if population_size > 0 else 0

    custom_sample_size = None
    if sample_mode == "custom":
        custom_sample_size = st.number_input(
            "Custom sample size",
            min_value=1,
            max_value=max(1, population_size),
            value=min(400, max(1, population_size)),
            step=1,
        )

    full_override = False
    if sample_mode == "full" and population_size > DEFAULT_MAX_FULL_ROWS:
        st.warning(
            f"Full sentiment analysis is limited to {DEFAULT_MAX_FULL_ROWS:,} row-level mentions by default for cost and stability reasons."
        )
        full_override = st.checkbox(
            f"I understand the risk and want to allow full sentiment analysis over {DEFAULT_MAX_FULL_ROWS:,} mentions",
            value=False,
        )

    if sample_mode == "reuse_other_sample":
        preview_rows = len(reusable_tagging_sample) if has_reusable else 0
    elif sample_mode == "full":
        preview_rows = population_size if (population_size <= DEFAULT_MAX_FULL_ROWS or full_override) else DEFAULT_MAX_FULL_ROWS
    elif sample_mode == "representative":
        preview_rows = recommended_sample
    else:
        preview_rows = int(custom_sample_size or 0)

    stat1, stat2 = st.columns(2)
    with stat1:
        st.metric("Eligible mentions", f"{population_size:,}")
    with stat2:
        st.metric("Estimated mentions used", f"{preview_rows:,}")

    if sample_mode == "representative":
        st.caption(f"Representative sample size estimate: {recommended_sample:,}")
    if sample_mode == "reuse_other_sample" and has_reusable:
        st.caption(f"Using existing tagging sample: {len(reusable_tagging_sample):,} rows")

    st.divider()
    st.write("**Sentiment configuration**")

    col1, col2 = st.columns([2, 1])
    analysis_payload = get_analysis_context_payload(st.session_state)
    with col1:
        st.write("**Shared analysis context**")
        analysis_caption = build_analysis_context_caption(st.session_state)
        if analysis_caption:
            st.caption(analysis_caption)
        else:
            st.caption("No shared analysis context saved yet. Add it on the Analysis Context page.")
    with col2:
        current_sentiment_type = normalize_sentiment_type(st.session_state.ui_sentiment_type)
        sentiment_type = st.selectbox(
            "Sentiment Type",
            SENTIMENT_SCHEME_OPTIONS,
            index=SENTIMENT_SCHEME_OPTIONS.index(current_sentiment_type),
        )

    model = DEFAULT_SENTIMENT_MODEL
    primary_names = [analysis_payload["primary_name"].strip()] if analysis_payload["primary_name"].strip() else []

    st.divider()
    if analysis_payload.get("general_guidance"):
        st.caption(f"Shared guidance: {analysis_payload['general_guidance']}")
    if analysis_payload.get("sentiment_guidance"):
        st.caption(f"Sentiment-specific guidance: {analysis_payload['sentiment_guidance']}")

    prep_clicked = st.button("Prepare Sentiment Dataset", type="primary")

    if prep_clicked:
        if not primary_names or not str(primary_names[0]).strip():
            st.warning("Add at least one **Primary name** before preparing the sentiment dataset.")
            st.stop()

        start = time.time()
        reused_rows = reusable_tagging_sample if sample_mode == "reuse_other_sample" else None

        results = prepare_sentiment_datasets(
            df_traditional=st.session_state.df_traditional,
            sample_mode=sample_mode,
            excluded_flags=excluded_flags if sample_mode != "reuse_other_sample" else [],
            custom_sample_size=custom_sample_size,
            max_full_rows=DEFAULT_MAX_FULL_ROWS,
            full_override=full_override,
            reused_rows=reused_rows,
        )

        st.session_state.df_sentiment_rows = results["df_sentiment_rows"]
        st.session_state.df_sentiment_grouped_rows = results["df_sentiment_grouped_rows"]
        st.session_state.df_sentiment_unique = results["df_sentiment_unique"]
        st.session_state.sentiment_sample_mode = sample_mode
        st.session_state.sentiment_sample_size = results["sample_size_used"]
        st.session_state.sentiment_full_override = full_override
        st.session_state.sentiment_excluded_flags = excluded_flags if sample_mode != "reuse_other_sample" else []
        st.session_state.sentiment_config_step = True
        st.session_state.sentiment_elapsed_time = time.time() - start
        st.session_state.sentiment_observation_output = {}
        st.session_state.sentiment_observation_include_nr = True
        st.session_state.pop("sentiment_second_opinion_target_batch", None)
        st.session_state.pop("sentiment_second_opinion_target_source_count", None)
        st.session_state.pop("spotcheck_auto_review_n", None)

        grouped, unique = ensure_ai_sentiment_columns(
            st.session_state.df_sentiment_grouped_rows,
            st.session_state.df_sentiment_unique,
        )
        st.session_state.df_sentiment_grouped_rows = grouped
        st.session_state.df_sentiment_unique = unique

        build_sentiment_configuration(
            session_state=st.session_state,
            primary_names=primary_names,
            alternate_names=analysis_payload["alternate_names"],
            spokespeople=analysis_payload["spokespeople"],
            products=analysis_payload["products"],
            highlight_keywords=analysis_payload.get("highlight_keywords", []),
            shared_guidance=analysis_payload.get("general_guidance", analysis_payload["guidance"]),
            sentiment_guidance=analysis_payload.get("sentiment_guidance", ""),
            sentiment_type=sentiment_type,
            model=model,
        )
        st.session_state.sentiment_section = "Run"
        st.session_state.sentiment_scroll_to_top = True
        reset_workflow_checkpoints(st.session_state, "sentiment")
        st.rerun()

    if st.session_state.sentiment_config_step:
        st.info("A sentiment dataset is already prepared. You can adjust the setup and prepare again, or move to AI First Pass.")
    st.stop()


if not st.session_state.sentiment_config_step:
    if st.session_state.sentiment_section in {"Run", "Review"}:
        st.info("Prepare the sentiment dataset in Setup before running or reviewing AI sentiment.")
    st.stop()


remaining_df = get_remaining_sentiment_rows(
    st.session_state.df_sentiment_unique,
    st.session_state.df_sentiment_grouped_rows,
)
remaining_count = len(remaining_df)

if st.session_state.sentiment_section == "Run":
    st.session_state.sentiment_review_embedded = False
    st.subheader("Step 2: AI First Pass")
    processed_count = len(st.session_state.df_sentiment_unique) - remaining_count

    top_col1, top_col2, top_col3, top_col4, top_col5 = st.columns(5)
    with top_col1:
        st.metric("Eligible mentions", f"{population_size:,}")
    with top_col2:
        st.metric("Sample used", f"{len(st.session_state.df_sentiment_rows):,}")
    with top_col3:
        st.metric("Grouped stories", f"{len(st.session_state.df_sentiment_unique):,}")
    with top_col4:
        st.metric("Processed stories", f"{processed_count:,}")
    with top_col5:
        st.metric("Remaining stories", f"{remaining_count:,}")

    render_checkpoint_save_reminder(
        st.session_state,
        workflow="sentiment",
        stage="first",
        dataset_group_count=len(st.session_state.df_sentiment_unique),
        interval=1000,
    )

    config_col1, config_col2, config_col3 = st.columns(3)
    with config_col1:
        st.caption(f"Dataset mode: {_format_sample_mode(st.session_state.get('sentiment_sample_mode', 'representative'))}")
    with config_col2:
        st.caption(f"Sentiment type: {st.session_state.get('sentiment_type', '3-way')}")
    with config_col3:
        st.caption(f"Model: {st.session_state.get('model_choice', DEFAULT_SENTIMENT_MODEL)}")

    st.info("Run the first AI sentiment pass in batches on grouped stories from the prepared sentiment dataset.")

    if remaining_count == 0:
        batch_size = 0
        st.info("No grouped stories remain for AI sentiment.")
    else:
        default_batch_value = st.session_state.get("sentiment_batch_size", DEFAULT_SENTIMENT_BATCH_SIZE)
        default_batch_value = min(default_batch_value, remaining_count)

        batch_size = st.number_input(
            "Batch size (0 for all remaining rows)",
            min_value=0,
            max_value=remaining_count,
            value=default_batch_value,
            step=1,
            key="sentiment_batch_size",
        )

    if batch_size > 0:
        batch_df = remaining_df.iloc[:batch_size].copy()
    else:
        batch_df = remaining_df.copy()

    st.write(f"Selected grouped stories for analysis: {len(batch_df):,}")

    run_clicked = st.button("Run AI first pass", type="primary", disabled=(len(batch_df) == 0))
    reset_ai_clicked = st.button("Reset Processed Rows")

    if reset_ai_clicked:
        unique, grouped = reset_ai_sentiment_results(
            st.session_state.df_sentiment_unique,
            st.session_state.df_sentiment_grouped_rows,
        )
        st.session_state.df_sentiment_unique = unique
        st.session_state.df_sentiment_grouped_rows = grouped
        st.session_state.df_sentiment_rows = grouped.copy()
        reset_sentiment_processing_state(st.session_state)
        reset_workflow_checkpoints(st.session_state, "sentiment")
        st.session_state.sentiment_reset_toast_message = "Reset AI sentiment results for the prepared dataset."
        st.rerun()

    if run_clicked:
        st.session_state.pop("__last_sentiment_batch_summary__", None)
        st.session_state.sentiment_observation_output = {}
        st.session_state.sentiment_observation_include_nr = True
        sentiment_entity_terms = _get_sentiment_entity_terms()
        model_choice = st.session_state.get("model_choice", DEFAULT_SENTIMENT_MODEL)

        progress_bar = st.progress(0.0)
        progress_text = st.empty()
        total_in = 0
        total_out = 0
        errors = []
        completed = 0
        total = len(batch_df)
        start_time = time.time()
        progress_text.caption(f"Running sentiment: 0/{total} | Model: {model_choice}")

        rows_for_workers = [(idx, row.to_dict()) for idx, row in batch_df.iterrows()]

        with ThreadPoolExecutor(max_workers=DEFAULT_SENTIMENT_MAX_WORKERS) as executor:
            future_map = {
                executor.submit(
                    analyze_sentiment_worker,
                    row_tuple,
                    st.session_state.get("pre_prompt", ""),
                    st.session_state.get("sentiment_instruction", ""),
                    st.session_state.get("post_prompt", ""),
                    st.session_state.get("functions", []),
                    model_choice,
                    st.session_state.get("sentiment_type", "3-way"),
                    st.secrets["key"],
                    sentiment_entity_terms,
                ): row_tuple[0]
                for row_tuple in rows_for_workers
            }

            for future in as_completed(future_map):
                completed += 1
                try:
                    idx, result, error_message, in_tok, out_tok = future.result()
                    total_in += int(in_tok or 0)
                    total_out += int(out_tok or 0)
                    original_index = batch_df.loc[idx, "index"]
                    if error_message:
                        errors.append(f"Story {original_index + 1}: {error_message}")
                    else:
                        st.session_state.df_sentiment_unique = apply_sentiment_result_to_unique_df(
                            st.session_state.df_sentiment_unique,
                            original_index=original_index,
                            result=result,
                        )
                except Exception as e:
                    errors.append(str(e))

                progress_bar.progress(completed / max(1, total))
                progress_text.caption(f"Running sentiment: {completed}/{total} | Model: {model_choice}")

        st.session_state.df_sentiment_grouped_rows = cascade_sentiment_to_grouped_rows(
            st.session_state.df_sentiment_grouped_rows,
            st.session_state.df_sentiment_unique,
        )
        st.session_state.df_sentiment_rows = st.session_state.df_sentiment_grouped_rows.copy()
        st.session_state.pop("sentiment_second_opinion_target_batch", None)
        st.session_state.pop("sentiment_second_opinion_target_source_count", None)
        st.session_state.pop("spotcheck_auto_review_n", None)

        apply_usage_to_session(total_in, total_out, model_choice)
        batch_cost = estimate_cost_usd(total_in, total_out, model_choice)
        session_cost = get_api_cost_usd()

        st.session_state["__last_sentiment_batch_summary__"] = {
            "done": total,
            "elapsed": time.time() - start_time,
            "in_tok": total_in,
            "out_tok": total_out,
            "batch_cost": batch_cost,
            "session_cost": session_cost,
            "errors": errors,
        }
        record_checkpoint_progress(
            st.session_state,
            workflow="sentiment",
            stage="first",
            successful_results=total - len(errors),
            interval=1000,
        )
        st.session_state.sentiment_section = "Run"
        st.rerun()

    with st.expander("Prompt configuration preview", expanded=False):
        if st.session_state.get("last_saved"):
            st.caption(f"Last saved: {st.session_state.last_saved}")
        if "pre_prompt" in st.session_state:
            st.write("**Pre-prompt:**")
            st.code(st.session_state.pre_prompt)
        if "post_prompt" in st.session_state:
            st.write("**Labeling Clarifications:**")
            st.code(st.session_state.post_prompt)
        if "sentiment_instruction" in st.session_state:
            st.write("**Labeling Instruction:**")
            st.code(st.session_state.sentiment_instruction)
        st.write("**Highlight keywords:**")
        st.write(st.session_state.get("highlight_keyword", []))
    with st.expander("Grouped sentiment dataset preview", expanded=False):
        st.dataframe(
            st.session_state.df_sentiment_unique.head(200).drop(columns=[AGILITY_SOURCE_ROW_COLUMN], errors="ignore"),
            use_container_width=True,
            hide_index=True,
        )
    with st.expander("Current sentiment distribution", expanded=False):
        sentiment_type = st.session_state.get("sentiment_type")
        sentiment_dist = build_sentiment_distribution(st.session_state.df_sentiment_unique, sentiment_type)
        source_summary = summarize_effective_sentiment_sources(st.session_state.df_sentiment_unique)
        st.caption(_format_effective_source_summary(source_summary))
        include_not_relevant_preview = st.toggle(
            "Include Not Relevant in percentages",
            value=False,
            key="sentiment_distribution_include_nr_preview",
        )
        sentiment_table, sentiment_chart = _build_distribution_view(
            sentiment_dist=sentiment_dist,
            sentiment_type=sentiment_type,
            include_not_relevant=include_not_relevant_preview,
        )
        preview_col1, preview_col2 = st.columns([1.35, 1], gap="large")
        with preview_col1:
            st.altair_chart(sentiment_chart, use_container_width=True)
        with preview_col2:
            display_table = _build_sentiment_display_table(sentiment_table)
            st.dataframe(display_table, hide_index=True, use_container_width=True)

    st.stop()

if st.session_state.sentiment_section == "AI Pre-Review":
    if not st.session_state.get("sentiment_config_step", False):
        st.info("Complete Step 1: Setup before using AI Second Opinion.")
        st.stop()
    sentiment_unique_df = st.session_state.get("df_sentiment_unique")
    if not isinstance(sentiment_unique_df, pd.DataFrame) or sentiment_unique_df.empty:
        st.info("Prepare the sentiment dataset in Step 1 before using AI Second Opinion.")
        st.stop()
    if sentiment_unique_df.get("AI Sentiment", pd.Series(index=sentiment_unique_df.index, dtype="object")).fillna("").astype(str).str.strip().eq("").all():
        st.info("Run Step 2: AI First Pass before using AI Second Opinion.")
        st.stop()
    render_spot_checks_page(embedded_review=True, spot_checks_mode="pre_review")
    st.stop()

if st.session_state.sentiment_section == "Spot Checks":
    if not st.session_state.get("sentiment_config_step", False):
        st.info("Complete Step 1: Setup before using Spot Checks.")
        st.stop()
    sentiment_unique_df = st.session_state.get("df_sentiment_unique")
    if not isinstance(sentiment_unique_df, pd.DataFrame) or sentiment_unique_df.empty:
        st.info("Prepare the sentiment dataset in Step 1 before using Spot Checks.")
        st.stop()
    if sentiment_unique_df.get("AI Sentiment", pd.Series(index=sentiment_unique_df.index, dtype="object")).fillna("").astype(str).str.strip().eq("").all():
        st.info("Run Step 2: AI First Pass before using Spot Checks.")
        st.stop()
    render_spot_checks_page(embedded_review=True, spot_checks_mode="spot_checks")
    st.stop()

st.session_state.sentiment_review_embedded = False
st.session_state.spot_checks_mode = "distribution"
if not st.session_state.get("sentiment_config_step", False):
    st.info("Complete Step 1: Setup before using Insights.")
    st.stop()
sentiment_unique_df = st.session_state.get("df_sentiment_unique")
if not isinstance(sentiment_unique_df, pd.DataFrame) or sentiment_unique_df.empty:
    st.info("Prepare the sentiment dataset in Step 1 before using Insights.")
    st.stop()
if sentiment_unique_df.get("AI Sentiment", pd.Series(index=sentiment_unique_df.index, dtype="object")).fillna("").astype(str).str.strip().eq("").all():
    st.info("Run Step 2: AI First Pass before using Insights.")
    st.stop()
st.subheader("Step 5: Sentiment Insights")
st.caption("Review the current effective sentiment mix and generated narrative insights after human review, AI second opinion, and AI first pass.")

sentiment_type = st.session_state.get("sentiment_type")
include_not_relevant_final = st.toggle(
    "Include Not Relevant in percentages",
    value=False,
    key="sentiment_distribution_include_nr_final",
)

sentiment_dist = build_sentiment_distribution(st.session_state.df_sentiment_unique, sentiment_type)
source_summary = summarize_effective_sentiment_sources(st.session_state.df_sentiment_unique)

sentiment_table, sentiment_chart = _build_distribution_view(
    sentiment_dist=sentiment_dist,
    sentiment_type=sentiment_type,
    include_not_relevant=include_not_relevant_final,
)

dist_col1, dist_col2, dist_col3, dist_col4 = st.columns(4)
with dist_col1:
    st.metric("Grouped stories", f"{len(st.session_state.df_sentiment_unique):,}")
with dist_col2:
    st.metric("Underlying stories shown", f"{int(sentiment_table['Count'].sum()):,}")
with dist_col3:
    remaining_now = get_remaining_sentiment_rows(
        st.session_state.df_sentiment_unique,
        st.session_state.df_sentiment_grouped_rows,
    )
    st.metric("Remaining unlabeled", f"{len(remaining_now):,}")
with dist_col4:
    st.metric("Labeled groups", f"{source_summary.get('labeled', 0):,}")

st.caption(_format_effective_source_summary(source_summary))

dist_view1, dist_view2 = st.columns([1.35, 1], gap="large")
with dist_view1:
    st.altair_chart(sentiment_chart, use_container_width=True)
with dist_view2:
    display_table = _build_sentiment_display_table(sentiment_table)
    st.dataframe(display_table, hide_index=True, use_container_width=True)

st.divider()
obs_header_col, obs_button_col = st.columns([2.6, 1.4], gap="medium")
with obs_header_col:
    st.subheader("Sentiment Observations")
with obs_button_col:
    if st.button("Generate sentiment observations", type="primary", key="generate_sentiment_observations", use_container_width=True):
        with st.spinner("Generating sentiment observations..."):
            try:
                fingerprint = sentiment_observation_fingerprint(st.session_state, include_not_relevant=include_not_relevant_final)
                obs_output, _, _ = generate_sentiment_observations(
                    df_unique=st.session_state.df_sentiment_unique,
                    df_grouped_rows=st.session_state.get("df_sentiment_grouped_rows"),
                    client_name=str(st.session_state.get("client_name", "")).strip(),
                    sentiment_type=sentiment_type,
                    include_not_relevant=include_not_relevant_final,
                    api_key=st.secrets["key"],
                    model=DEFAULT_SENTIMENT_OBSERVATION_MODEL,
                    analysis_context=build_sentiment_analysis_context_text(st.session_state),
                    selected_prominence_column=get_analysis_context_payload(st.session_state).get("selected_prominence_column", ""),
                )
                st.session_state.sentiment_observation_output = obs_output
                st.session_state.sentiment_observation_include_nr = include_not_relevant_final
                st.session_state.sentiment_observation_fingerprint = fingerprint
            except Exception as e:
                st.error(f"Could not generate sentiment observations: {e}")

observation_output = st.session_state.get("sentiment_observation_output", {})
if observation_output:
    if st.session_state.get("sentiment_observation_include_nr", True) != include_not_relevant_final:
        st.info("The current observations were generated with a different Not Relevant setting. Regenerate if you want them aligned to the current distribution view.")

    field_options = ["Outlet", "Date", "Media type", "Mentions", "Impressions", "Effective reach", "Examples"]
    if "sentiment_obs_selected_fields" not in st.session_state:
        st.session_state.sentiment_obs_selected_fields = field_options.copy()
    if "sentiment_obs_previous_fields" not in st.session_state:
        st.session_state.sentiment_obs_previous_fields = field_options.copy()

    child_fields = {"Outlet", "Date", "Media type", "Mentions", "Impressions", "Effective reach"}

    def _normalize_sentiment_obs_fields() -> None:
        current_fields = st.session_state.get("sentiment_obs_selected_fields", []) or []
        previous_fields = st.session_state.get("sentiment_obs_previous_fields", []) or []
        current_set = set(current_fields)
        previous_set = set(previous_fields)

        if "Examples" not in current_set and current_set & child_fields:
            if "Examples" in previous_set:
                current_set -= child_fields
            else:
                current_set.add("Examples")

        normalized_fields = [field for field in field_options if field in current_set]
        st.session_state.sentiment_obs_selected_fields = normalized_fields
        st.session_state.sentiment_obs_previous_fields = normalized_fields.copy()

    preset_col, fields_col = st.columns([0.18, 0.82], gap="small")
    with preset_col:
        bulk_col1, bulk_col2 = st.columns(2, gap="small")
        with bulk_col1:
            if st.button("All", key="sentiment_obs_select_all", use_container_width=True):
                st.session_state.sentiment_obs_selected_fields = field_options.copy()
                st.session_state.sentiment_obs_previous_fields = field_options.copy()
                st.rerun()
        with bulk_col2:
            if st.button("None", key="sentiment_obs_select_none", use_container_width=True):
                st.session_state.sentiment_obs_selected_fields = []
                st.session_state.sentiment_obs_previous_fields = []
                st.rerun()

    with fields_col:
        st.pills(
            "Fields",
            options=field_options,
            selection_mode="multi",
            default=st.session_state.get("sentiment_obs_selected_fields", field_options),
            key="sentiment_obs_selected_fields",
            on_change=_normalize_sentiment_obs_fields,
            label_visibility="collapsed",
        )

    selected_fields = st.session_state.get("sentiment_obs_selected_fields", []) or []
    st.session_state.sentiment_obs_previous_fields = list(selected_fields)
    selected_field_set = set(selected_fields)
    show_example_outlet = "Outlet" in selected_field_set
    show_example_date = "Date" in selected_field_set
    show_example_type = "Media type" in selected_field_set
    show_example_mentions = "Mentions" in selected_field_set
    show_example_impressions = "Impressions" in selected_field_set
    show_example_effective_reach = "Effective reach" in selected_field_set
    show_examples = "Examples" in selected_field_set

    overall_observation = str(observation_output.get("overall_observation", "") or "").strip()
    if overall_observation:
        st.markdown("### Overall Observations")
        st.write(overall_observation)

    sections = observation_output.get("sentiment_sections", [])
    examples_by_sentiment = observation_output.get("_examples_by_sentiment", {})
    if sections:
        for section in sections:
            sentiment_label = str(section.get("sentiment", "") or "").strip()
            observation_text = str(section.get("observation", "") or "").strip()

            if not sentiment_label:
                continue

            st.markdown(f"### {html.escape(sentiment_label.title())}", unsafe_allow_html=True)
            if observation_text:
                st.write(observation_text)

            sentiment_examples = examples_by_sentiment.get(sentiment_label, [])
            if sentiment_examples and show_examples:
                example_blocks = build_linked_example_blocks_html(
                    sentiment_examples[:5],
                    show_outlet=show_example_outlet,
                    show_date=show_example_date,
                    show_media_type=show_example_type,
                    show_mentions=show_example_mentions,
                    show_impressions=show_example_impressions,
                    show_effective_reach=show_example_effective_reach,
                )
                if example_blocks:
                    st.markdown(example_blocks, unsafe_allow_html=True)
