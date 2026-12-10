# 8-Tagging.py
from __future__ import annotations

import html
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import altair as alt
import pandas as pd
import streamlit as st
from ui.insight_blocks import build_linked_example_blocks_html

from processing.analysis_context import (
    apply_session_coverage_flag_policy,
    build_analysis_context_required_message,
    build_analysis_context_text,
    format_qualitative_exclusion_caption,
    get_analysis_context_payload,
    get_qualitative_coverage_flag_exclusions,
    has_saved_analysis_context,
)
from processing.tagging_config import (
    init_tagging_config_state,
    calculate_representative_sample_size,
    prepare_tagging_datasets,
    get_tagging_source_rows,
    apply_coverage_flag_exclusions,
    DEFAULT_MAX_FULL_ROWS,
)
from processing.ai_tagging import (
    init_ai_tagging_state,
    build_default_tags_text,
    parse_tag_definitions,
    ensure_canonical_tag_definitions,
    commit_tagging_mode_from_widget,
    get_configured_tagging_mode,
    get_remaining_tagging_rows,
    get_effective_tag_series,
    prepare_tagging_mode_widget_state,
    normalize_tag_list,
    analyze_story_worker,
    apply_tagging_result_to_unique_df,
    cascade_tags_to_rows,
    reset_ai_tagging_results,
    generate_tag_observations,
    summarize_effective_tag_sources,
    DEFAULT_TAGGING_BATCH_SIZE,
    DEFAULT_TAGGING_MAX_WORKERS,
    TAGGING_MODES,
)
from utils.api_meter import (
    apply_usage_to_session,
    estimate_cost_usd,
    get_api_cost_usd,
    init_api_meter,
)
from processing.report_observation_freshness import tagging_observation_fingerprint
from utils.ai_checkpoints import record_checkpoint_progress, render_checkpoint_save_reminder, reset_workflow_checkpoints
from processing.agility_reimport import AGILITY_SOURCE_ROW_COLUMN
from ui.page_help import set_page_help_context
from ui.tagging_review_view import render_tagging_review_page

warnings.filterwarnings("ignore")

DEFAULT_TAGGING_MODEL = "gpt-6-luna"

st.title("AI Tagging")
st.session_state.setdefault("tagging_section", "Setup")
if st.session_state.get("tagging_section") == "Review":
    st.session_state.tagging_section = "Insights"

if not st.session_state.get("standard_step", False):
    st.error("Please complete Basic Cleaning before trying this step.")
    st.stop()

if not has_saved_analysis_context(st.session_state):
    st.warning(build_analysis_context_required_message("Tagging"))
    st.stop()

init_tagging_config_state(st.session_state)
init_ai_tagging_state(st.session_state)
init_api_meter()

tagging_reset_toast_message = st.session_state.pop("tagging_reset_toast_message", None)
if tagging_reset_toast_message:
    st.toast(tagging_reset_toast_message, icon="✅")

client_name = st.session_state.get("client_name", "")
if not st.session_state.tags_text.strip():
    st.session_state.tags_text = build_default_tags_text(client_name)

_last = st.session_state.get("__last_tagging_batch_summary__")
if _last and st.session_state.get("tagging_section") == "Run":
    successful = int(_last.get("successful", _last["done"] - len(_last["errors"])))
    if _last["errors"]:
        st.warning(
            f"AI tagging batch finished with {successful:,} successful result(s) and "
            f"{len(_last['errors']):,} error(s) out of {_last['done']:,} stories."
        )
    if _last["errors"]:
        with st.expander(f"View {len(_last['errors'])} tagging error(s)", expanded=True):
            for err in _last["errors"]:
                st.write(err)
    else:
        st.success(f"Completed AI tagging for {_last['done']} grouped storie(s) in {_last['elapsed']:.1f}s.")

source_rows = get_tagging_source_rows(st.session_state.df_traditional)
population_size = len(source_rows)


def _format_sample_mode(mode: str) -> str:
    return {
        "reuse_other_sample": "Reused sentiment sample",
        "full": "Full eligible dataset",
        "representative": "Representative sample",
        "custom": "Custom sample",
    }.get(mode, str(mode))


def build_tag_distribution(df_tagging_unique: pd.DataFrame) -> pd.DataFrame:
    effective_tags = get_effective_tag_series(df_tagging_unique)
    if effective_tags.empty:
        return pd.DataFrame(columns=["Tag", "Count", "Share"])

    working = df_tagging_unique.copy()
    working["_effective_tag_list"] = effective_tags.apply(normalize_tag_list)
    working = working[working["_effective_tag_list"].map(bool)].copy()

    if working.empty:
        return pd.DataFrame(columns=["Tag", "Count", "Share"])

    for col in ["Group Count"]:
        if col not in working.columns:
            working[col] = 1
        working[col] = pd.to_numeric(working[col], errors="coerce").fillna(1)

    tag_counter: dict[str, int] = {}
    grouped_story_counter: dict[str, int] = {}
    for _, row in working.iterrows():
        tags = row["_effective_tag_list"]
        group_count = int(row.get("Group Count", 1) or 1)
        for tag in tags:
            tag_counter[tag] = tag_counter.get(tag, 0) + group_count
            grouped_story_counter[tag] = grouped_story_counter.get(tag, 0) + 1

    out = (
        pd.Series(tag_counter)
        .rename_axis("Tag")
        .reset_index(name="Count")
        .sort_values(["Count", "Tag"], ascending=[False, True])
        .reset_index(drop=True)
    )
    out["Grouped Stories"] = out["Tag"].map(grouped_story_counter).fillna(0).astype(int)
    total_stories = int(out["Count"].sum())
    out["Share"] = out["Count"] / total_stories if total_stories > 0 else 0.0
    return out


def build_tag_distribution_chart(tag_dist: pd.DataFrame) -> alt.Chart:
    working = tag_dist.copy()
    working["Share Label"] = (working["Share"] * 100).map(lambda x: f"{x:.1f}%")

    base = alt.Chart(working).encode(
        y=alt.Y(
            "Tag:N",
            sort="-x",
            axis=alt.Axis(title=None, labelLimit=240, labelPadding=10),
        )
    )

    bars = base.mark_bar(cornerRadiusEnd=3, color="#636E95").encode(
        x=alt.X("Count:Q", axis=alt.Axis(title=None, grid=True, tickMinStep=1)),
        tooltip=[
            "Tag",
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

    return (
        (bars + text)
        .properties(height=max(220, 38 * len(working)))
        .configure_view(strokeWidth=0)
        .configure_axis(
            gridColor="rgba(148, 163, 184, 0.18)",
            domain=False,
            tickColor="rgba(148, 163, 184, 0.35)",
            labelColor="#E5E7EB",
            titleColor="#E5E7EB",
        )
    )


def _format_effective_tag_source_summary(source_summary: dict[str, int]) -> str:
    return (
        "Current labels in use: "
        f"Human {source_summary.get('human_input', 0):,} | "
        f"AI second opinion {source_summary.get('ai_second_opinion', 0):,} | "
        f"AI first pass {source_summary.get('ai_first_pass', 0):,} | "
        f"Unlabeled {source_summary.get('unlabeled', 0):,}"
    )


st.markdown(
    """
    <style>
    .tagging-step-note {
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
        key="tagging_nav_setup",
        use_container_width=True,
        type="primary" if st.session_state.tagging_section == "Setup" else "secondary",
    ):
        st.session_state.tagging_section = "Setup"
        st.rerun()
with step2:
    if st.button(
        "2. AI First Pass",
        key="tagging_nav_run",
        use_container_width=True,
        type="primary" if st.session_state.tagging_section == "Run" else "secondary",
    ):
        st.session_state.tagging_section = "Run"
        st.rerun()
with step3:
    if st.button(
        "3. AI Second Opinion",
        key="tagging_nav_pre_review",
        use_container_width=True,
        type="primary" if st.session_state.tagging_section == "AI Pre-Review" else "secondary",
    ):
        st.session_state.tagging_section = "AI Pre-Review"
        st.rerun()
with step4:
    if st.button(
        "4. Spot Checks",
        key="tagging_nav_spot_checks",
        use_container_width=True,
        type="primary" if st.session_state.tagging_section == "Spot Checks" else "secondary",
    ):
        st.session_state.tagging_section = "Spot Checks"
        st.rerun()
with step5:
    if st.button(
        "5. Insights",
        key="tagging_nav_insights",
        use_container_width=True,
        type="primary" if st.session_state.tagging_section == "Insights" else "secondary",
    ):
        st.session_state.tagging_section = "Insights"
        st.rerun()


set_page_help_context(st.session_state, "Tagging", st.session_state.get("tagging_section", "Setup"))


# =========================
# STEP 1: DATASET PREP + CONFIG
# =========================
if st.session_state.tagging_section == "Setup":
    st.subheader("Step 1: Prepare Tagging Dataset & Configuration")
    st.caption("Sampling happens at the row level first, then the sampled rows are regrouped into unique stories.")

    reusable_sentiment_sample = st.session_state.get("df_sentiment_rows", None)
    has_reusable = isinstance(reusable_sentiment_sample, pd.DataFrame) and not reusable_sentiment_sample.empty

    options = [
        "Use full eligible dataset",
        "Use representative sample",
        "Set custom sample size",
    ]
    if has_reusable:
        options.insert(0, "Reuse sentiment sample")

    default_index = 1 if population_size > DEFAULT_MAX_FULL_ROWS else 0
    if has_reusable:
        default_index = 0

    mode_label = st.radio(
        "Tagging dataset mode",
        options=options,
        index=default_index,
    )

    if mode_label == "Reuse sentiment sample":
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
            value=min(400, max(1, population_size)),
            step=1,
        )

    full_override = False
    if sample_mode == "full" and population_size > DEFAULT_MAX_FULL_ROWS:
        st.warning(
            f"Full tagging is limited to {DEFAULT_MAX_FULL_ROWS:,} row-level mentions by default for cost and stability reasons."
        )
        full_override = st.checkbox(
            f"I understand the risk and want to allow full tagging over {DEFAULT_MAX_FULL_ROWS:,} mentions",
            value=False,
        )

    preview_rows = 0
    if sample_mode == "reuse_other_sample":
        preview_rows = len(reusable_sentiment_sample) if has_reusable else 0
    elif sample_mode == "full":
        preview_rows = population_size if (population_size <= DEFAULT_MAX_FULL_ROWS or full_override) else DEFAULT_MAX_FULL_ROWS
    elif sample_mode == "representative":
        preview_rows = recommended_sample
    else:
        preview_rows = int(custom_sample_size or 0)

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Eligible mentions", f"{population_size:,}")
    with col2:
        st.metric("Estimated mentions used", f"{preview_rows:,}")

    if sample_mode == "representative":
        st.caption(f"Representative sample size estimate: {recommended_sample:,}")

    if sample_mode == "reuse_other_sample" and has_reusable:
        st.caption(f"Using existing sentiment sample: {len(reusable_sentiment_sample):,} rows")

    st.divider()
    st.write("**Tagging configuration**")

    tags_text = st.text_area(
        "Define tags and criteria",
        height=200,
        key="tags_text",
        help="One per line, in the format: TagName: Criteria",
    )

    prepare_tagging_mode_widget_state(st.session_state)
    tagging_mode = st.radio(
        "Tagging mode",
        list(TAGGING_MODES),
        key="tagging_mode_input",
    )

    prep_clicked = st.button("Prepare Tagging Dataset", type="primary")

    if prep_clicked:
        if sample_mode == "custom":
            if custom_sample_size is None:
                st.error("Please enter a custom sample size.")
                st.stop()
            if int(custom_sample_size) > population_size:
                st.error(f"Custom sample size cannot exceed the eligible dataset size of {population_size:,}.")
                st.stop()

        try:
            tag_definitions = parse_tag_definitions(tags_text)
        except ValueError as exc:
            st.error(str(exc))
            st.stop()
        if len(tag_definitions) <= 1:
            st.error("Please define at least one valid tag and its criteria before preparing the dataset.")
            st.stop()

        start = time.time()

        reused_rows = reusable_sentiment_sample if sample_mode == "reuse_other_sample" else None

        results = prepare_tagging_datasets(
            df_traditional=st.session_state.df_traditional,
            sample_mode=sample_mode,
            excluded_flags=excluded_flags if sample_mode != "reuse_other_sample" else [],
            custom_sample_size=custom_sample_size,
            max_full_rows=DEFAULT_MAX_FULL_ROWS,
            full_override=full_override,
            reused_rows=reused_rows,
        )

        st.session_state.df_tagging_rows = results["df_tagging_rows"]
        st.session_state.df_tagging_unique = results["df_tagging_unique"]
        st.session_state.tagging_sample_mode = sample_mode
        st.session_state.tagging_sample_size = results["sample_size_used"]
        st.session_state.tagging_full_override = full_override
        st.session_state.tagging_excluded_flags = excluded_flags if sample_mode != "reuse_other_sample" else []
        st.session_state.tagging_config_step = True
        st.session_state.tagging_elapsed_time = time.time() - start

        # Lock config here
        st.session_state.tag_definitions = tag_definitions
        st.session_state.tagging_mode = commit_tagging_mode_from_widget(st.session_state)
        st.session_state.tagging_model = DEFAULT_TAGGING_MODEL
        st.session_state.tagging_observation_output = None
        st.session_state.pop("tagging_review_idx", None)
        st.session_state.pop("tagging_review_mode", None)
        st.session_state.pop("tagging_pre_review_message", None)
        st.session_state.pop("__last_tagging_pre_review_summary__", None)
        st.session_state.pop("tagging_second_opinion_target_batch", None)
        st.session_state.pop("tagging_second_opinion_target_source_count", None)
        st.session_state.pop("tagging_pre_review_n", None)
        st.session_state.tagging_section = "Run"
        reset_workflow_checkpoints(st.session_state, "tagging")

        st.rerun()

    if st.session_state.tagging_config_step:
        st.info("A tagging dataset is already prepared. You can adjust the setup and prepare again, or move to AI First Pass.")
    st.stop()

# =========================
# STEP 2: RUN AI TAGGING
# =========================
if not st.session_state.tagging_config_step:
    if st.session_state.tagging_section in {"Run", "AI Pre-Review", "Spot Checks", "Insights"}:
        st.info("Prepare the tagging dataset in Setup before running or reviewing AI tagging.")
    st.stop()

remaining_df = get_remaining_tagging_rows(st.session_state.df_tagging_unique)
remaining_count = len(remaining_df)

if st.session_state.tagging_section == "Run":
    st.subheader("Step 2: AI First Pass")
    processed_count = len(st.session_state.df_tagging_unique) - remaining_count

    top_col1, top_col2, top_col3, top_col4, top_col5 = st.columns(5)
    with top_col1:
        st.metric("Eligible mentions", f"{population_size:,}")
    with top_col2:
        st.metric("Sample used", f"{len(st.session_state.df_tagging_rows):,}")
    with top_col3:
        st.metric("Grouped stories", f"{len(st.session_state.df_tagging_unique):,}")
    with top_col4:
        st.metric("Processed stories", f"{processed_count:,}")
    with top_col5:
        st.metric("Remaining stories", f"{remaining_count:,}")

    render_checkpoint_save_reminder(
        st.session_state,
        workflow="tagging",
        stage="first",
        dataset_group_count=len(st.session_state.df_tagging_unique),
        interval=1000,
    )

    config_col1, config_col2 = st.columns(2)
    with config_col1:
        st.caption(f"Dataset mode: {_format_sample_mode(st.session_state.get('tagging_sample_mode', 'representative'))}")
    with config_col2:
        st.caption(f"Tagging mode: {get_configured_tagging_mode(st.session_state)}")

    if remaining_count == 0:
        row_limit = 0
        st.info("No grouped stories remain to tag.")
    else:
        default_batch_value = st.session_state.get("tagging_batch_size", DEFAULT_TAGGING_BATCH_SIZE)
        default_batch_value = min(default_batch_value, remaining_count)

        row_limit = st.number_input(
            "Batch size (0 for all remaining rows)",
            min_value=0,
            max_value=remaining_count,
            value=default_batch_value,
            step=1,
            key="tagging_batch_size",
        )

    if row_limit > 0:
        batch_df = remaining_df.iloc[:row_limit].copy()
    else:
        batch_df = remaining_df.copy()

    st.write(f"Selected grouped stories for analysis: {len(batch_df):,}")

    apply_clicked = st.button("Run AI first pass", type="primary", disabled=(len(batch_df) == 0))
    reset_results_clicked = st.button("Reset Processed Rows")

    if reset_results_clicked:
        unique, rows = reset_ai_tagging_results(
            st.session_state.df_tagging_unique,
            st.session_state.df_tagging_rows,
        )
        st.session_state.df_tagging_unique = unique
        st.session_state.df_tagging_rows = rows
        st.session_state.tagging_observation_output = None
        st.session_state.pop("tagging_review_idx", None)
        st.session_state.pop("tagging_review_mode", None)
        st.session_state.pop("tagging_pre_review_message", None)
        st.session_state.pop("__last_tagging_pre_review_summary__", None)
        st.session_state.pop("tagging_second_opinion_target_batch", None)
        st.session_state.pop("tagging_second_opinion_target_source_count", None)
        reset_workflow_checkpoints(st.session_state, "tagging")
        st.session_state.tagging_reset_toast_message = "Reset AI tagging results."
        st.rerun()

    if apply_clicked:
        tag_definitions = ensure_canonical_tag_definitions(st.session_state.get("tag_definitions", {}))
        st.session_state.tag_definitions = tag_definitions
        tagging_mode = get_configured_tagging_mode(st.session_state)
        model = st.session_state.get("tagging_model", DEFAULT_TAGGING_MODEL)

        if len(tag_definitions) <= 1:
            st.error("No tag definitions are saved. Please reset and prepare the tagging dataset again.")
            st.stop()

        progress_bar = st.progress(0)
        progress_text = st.empty()
        total_in = 0
        total_out = 0
        errors = []
        completed = 0
        total = len(batch_df)
        start_time = time.time()
        progress_text.caption(f"Running tagging: 0/{total} | Model: {model}")

        rows_for_workers = [(idx, row.to_dict()) for idx, row in batch_df.iterrows()]

        with ThreadPoolExecutor(max_workers=DEFAULT_TAGGING_MAX_WORKERS) as executor:
            future_map = {
                executor.submit(
                    analyze_story_worker,
                    row_tuple,
                    tag_definitions,
                    tagging_mode,
                    model,
                    st.secrets["key"],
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
                        st.session_state.df_tagging_unique = apply_tagging_result_to_unique_df(
                            st.session_state.df_tagging_unique,
                            original_index=original_index,
                            result=result,
                            tagging_mode=tagging_mode,
                            tag_definitions=tag_definitions,
                        )

                except Exception as e:
                    errors.append(str(e))

                progress_bar.progress(completed / max(1, total))
                progress_text.caption(f"Running tagging: {completed}/{total} | Model: {model}")

        st.session_state.df_tagging_rows = cascade_tags_to_rows(
            st.session_state.df_tagging_rows,
            st.session_state.df_tagging_unique,
        )
        st.session_state.tagging_observation_output = None
        st.session_state.pop("tagging_pre_review_message", None)
        st.session_state.pop("__last_tagging_pre_review_summary__", None)
        st.session_state.pop("tagging_second_opinion_target_batch", None)
        st.session_state.pop("tagging_second_opinion_target_source_count", None)
        st.session_state.pop("tagging_pre_review_n", None)

        apply_usage_to_session(total_in, total_out, model)

        batch_cost = estimate_cost_usd(total_in, total_out, model)
        session_cost = get_api_cost_usd()

        st.session_state["__last_tagging_batch_summary__"] = {
            "done": total,
            "successful": total - len(errors),
            "elapsed": time.time() - start_time,
            "in_tok": total_in,
            "out_tok": total_out,
            "batch_cost": batch_cost,
            "session_cost": session_cost,
            "errors": errors,
        }
        record_checkpoint_progress(
            st.session_state,
            workflow="tagging",
            stage="first",
            successful_results=total - len(errors),
            interval=1000,
        )
        st.session_state.tagging_section = "Run"
        st.rerun()

    with st.expander("Current tag distribution", expanded=False):
        source_summary = summarize_effective_tag_sources(st.session_state.df_tagging_unique)
        st.caption(_format_effective_tag_source_summary(source_summary))
        include_other_preview = st.toggle(
            "Include Other in percentages",
            value=False,
            key="tagging_distribution_include_other_preview",
        )
        tag_dist = build_tag_distribution(st.session_state.df_tagging_unique)
        if include_other_preview:
            filtered_dist = tag_dist.copy()
        else:
            filtered_dist = tag_dist[
                tag_dist["Tag"].fillna("").astype(str).str.strip().str.lower() != "other"
            ].copy()

        if tag_dist.empty:
            st.info("No tags are currently available for distribution yet.")
        else:
            preview_col1, preview_col2 = st.columns([1.35, 1], gap="large")
            with preview_col1:
                st.altair_chart(build_tag_distribution_chart(filtered_dist), use_container_width=True)
            with preview_col2:
                tag_table = filtered_dist.copy()
                tag_table["Share"] = (tag_table["Share"] * 100).map(lambda x: f"{x:.1f}%")
                tag_table = tag_table.rename(columns={"Count": "Underlying stories", "Grouped Stories": "Grouped stories"})
                st.dataframe(tag_table, use_container_width=True, hide_index=True)

    st.stop()

# =========================
# STEP 3: AI PRE-REVIEW
# =========================
if st.session_state.tagging_section == "AI Pre-Review":
    tagging_unique_df = st.session_state.get("df_tagging_unique")
    if not isinstance(tagging_unique_df, pd.DataFrame) or tagging_unique_df.empty:
        st.info("Complete Step 1: Setup before using AI Second Opinion.")
        st.stop()
    if tagging_unique_df.get("AI Tag", pd.Series(index=tagging_unique_df.index, dtype="object")).fillna("").astype(str).str.strip().eq("").all():
        st.info("Run Step 2: AI First Pass before using AI Second Opinion.")
        st.stop()
    render_tagging_review_page(review_stage="pre_review")
    st.stop()

# =========================
# STEP 4: SPOT CHECKS
# =========================
if st.session_state.tagging_section == "Spot Checks":
    tagging_unique_df = st.session_state.get("df_tagging_unique")
    if not isinstance(tagging_unique_df, pd.DataFrame) or tagging_unique_df.empty:
        st.info("Complete Step 1: Setup before using Spot Checks.")
        st.stop()
    if tagging_unique_df.get("AI Tag", pd.Series(index=tagging_unique_df.index, dtype="object")).fillna("").astype(str).str.strip().eq("").all():
        st.info("Run Step 2: AI First Pass before using Spot Checks.")
        st.stop()
    render_tagging_review_page(review_stage="spot_checks")
    st.stop()

# =========================
# STEP 5: REVIEW OUTPUTS
# =========================
tagging_unique_df = st.session_state.get("df_tagging_unique")
if not isinstance(tagging_unique_df, pd.DataFrame) or tagging_unique_df.empty:
    st.info("Complete Step 1: Setup before using Insights.")
    st.stop()
if tagging_unique_df.get("AI Tag", pd.Series(index=tagging_unique_df.index, dtype="object")).fillna("").astype(str).str.strip().eq("").all():
    st.info("Run Step 2: AI First Pass before using Insights.")
    st.stop()
st.subheader("Step 5: Tagging Insights")
st.caption("Review the current effective tag distribution, generate report-ready tag observations, and inspect the grouped dataset when needed.")

include_other = st.toggle(
    "Include Other in percentages",
    value=False,
    key="tagging_distribution_include_other",
)

tag_dist = build_tag_distribution(st.session_state.df_tagging_unique)
source_summary = summarize_effective_tag_sources(st.session_state.df_tagging_unique)
if include_other:
    filtered_dist = tag_dist.copy()
else:
    filtered_dist = tag_dist[
        tag_dist["Tag"].fillna("").astype(str).str.strip().str.lower() != "other"
    ].copy()

review_col1, review_col2, review_col3, review_col4 = st.columns(4)
with review_col1:
    st.metric("Grouped stories", f"{len(st.session_state.df_tagging_unique):,}")
with review_col2:
    st.metric("Underlying stories shown", f"{int(filtered_dist['Count'].sum()) if not filtered_dist.empty else 0:,}")
with review_col3:
    tagged_df = get_remaining_tagging_rows(st.session_state.df_tagging_unique)
    processed_count = len(st.session_state.df_tagging_unique) - len(tagged_df)
    st.metric("With 1st opinion", f"{processed_count:,}")
with review_col4:
    st.metric("Labeled groups", f"{source_summary.get('labeled', 0):,}")

st.caption(_format_effective_tag_source_summary(source_summary))

st.subheader("Distribution")
if tag_dist.empty:
    st.caption("No AI tags have been assigned yet.")
else:
    dist_col1, dist_col2 = st.columns([1.35, 1], gap="large")
    with dist_col1:
        st.altair_chart(build_tag_distribution_chart(filtered_dist), use_container_width=True)
    with dist_col2:
        tag_table = filtered_dist.copy()
        tag_table["Share"] = (tag_table["Share"] * 100).map(lambda x: f"{x:.1f}%")
        tag_table = tag_table.rename(columns={"Count": "Underlying stories", "Grouped Stories": "Grouped stories"})
        st.dataframe(tag_table, use_container_width=True, hide_index=True)

st.divider()
obs_header_col, obs_button_col = st.columns([2.6, 1.4], gap="medium")
with obs_header_col:
    st.subheader("Tag Observations")
with obs_button_col:
    if st.button("Generate tag observations", type="primary", key="generate_tag_observations", use_container_width=True):
        try:
            fingerprint = tagging_observation_fingerprint(st.session_state, include_other=include_other)
            observation_output, _, _ = generate_tag_observations(
                df_tagging_unique=st.session_state.df_tagging_unique,
                client_name=client_name,
                include_other=include_other,
                api_key=st.secrets["key"],
                analysis_context=build_analysis_context_text(st.session_state),
                selected_prominence_column=get_analysis_context_payload(st.session_state).get("selected_prominence_column", ""),
            )
            st.session_state.tagging_observation_output = observation_output
            st.session_state.tagging_observation_include_other = include_other
            st.session_state.tagging_observation_fingerprint = fingerprint
        except Exception as e:
            st.session_state.tagging_observation_output = {"_error": str(e)}
        st.rerun()

observation_output = st.session_state.get("tagging_observation_output")
if observation_output and observation_output.get("_error"):
    st.error(f"Could not generate tag observations: {observation_output['_error']}")
elif observation_output:
    field_options = ["Outlet", "Date", "Media type", "Mentions", "Impressions", "Effective reach", "Examples"]
    if "tagging_obs_selected_fields" not in st.session_state:
        st.session_state.tagging_obs_selected_fields = field_options.copy()
    if "tagging_obs_previous_fields" not in st.session_state:
        st.session_state.tagging_obs_previous_fields = field_options.copy()

    child_fields = {"Outlet", "Date", "Media type", "Mentions", "Impressions", "Effective reach"}

    def _normalize_tagging_obs_fields() -> None:
        current_fields = st.session_state.get("tagging_obs_selected_fields", []) or []
        previous_fields = st.session_state.get("tagging_obs_previous_fields", []) or []
        current_set = set(current_fields)
        previous_set = set(previous_fields)

        if "Examples" not in current_set and current_set & child_fields:
            if "Examples" in previous_set:
                current_set -= child_fields
            else:
                current_set.add("Examples")

        normalized_fields = [field for field in field_options if field in current_set]
        st.session_state.tagging_obs_selected_fields = normalized_fields
        st.session_state.tagging_obs_previous_fields = normalized_fields.copy()

    preset_col, fields_col = st.columns([0.18, 0.82], gap="small")
    with preset_col:
        bulk_col1, bulk_col2 = st.columns(2, gap="small")
        with bulk_col1:
            if st.button("All", key="tagging_obs_select_all", use_container_width=True):
                st.session_state.tagging_obs_selected_fields = field_options.copy()
                st.session_state.tagging_obs_previous_fields = field_options.copy()
                st.rerun()
        with bulk_col2:
            if st.button("None", key="tagging_obs_select_none", use_container_width=True):
                st.session_state.tagging_obs_selected_fields = []
                st.session_state.tagging_obs_previous_fields = []
                st.rerun()

    with fields_col:
        st.pills(
            "Fields",
            options=field_options,
            selection_mode="multi",
            default=st.session_state.get("tagging_obs_selected_fields", field_options),
            key="tagging_obs_selected_fields",
            on_change=_normalize_tagging_obs_fields,
            label_visibility="collapsed",
        )

    selected_fields = st.session_state.get("tagging_obs_selected_fields", []) or []
    st.session_state.tagging_obs_previous_fields = list(selected_fields)
    selected_field_set = set(selected_fields)
    show_example_outlet = "Outlet" in selected_field_set
    show_example_date = "Date" in selected_field_set
    show_example_type = "Media type" in selected_field_set
    show_example_mentions = "Mentions" in selected_field_set
    show_example_impressions = "Impressions" in selected_field_set
    show_example_effective_reach = "Effective reach" in selected_field_set
    show_examples = "Examples" in selected_field_set

    if st.session_state.get("tagging_observation_include_other", True) != include_other:
        st.info("The current observations were generated with a different Include Other setting. Regenerate if you want them aligned to the current distribution view.")

    overall_observation = str(observation_output.get("overall_observation", "") or "").strip()
    if overall_observation:
        st.markdown("### Overall Observations")
        st.write(overall_observation)

    sections = observation_output.get("tag_sections", [])
    examples_by_tag = observation_output.get("_examples_by_tag", {})
    for section in sections:
        tag_label = str(section.get("tag", "") or "").strip()
        observation_text = str(section.get("observation", "") or "").strip()
        if not tag_label:
            continue
        st.markdown(f"### {html.escape(tag_label)}", unsafe_allow_html=True)
        if observation_text:
            st.write(observation_text)

        tag_examples = examples_by_tag.get(tag_label, [])
        if tag_examples and show_examples:
            example_blocks = build_linked_example_blocks_html(
                tag_examples[:5],
                show_outlet=show_example_outlet,
                show_date=show_example_date,
                show_media_type=show_example_type,
                show_mentions=show_example_mentions,
                show_impressions=show_example_impressions,
                show_effective_reach=show_example_effective_reach,
            )
            if example_blocks:
                st.markdown(example_blocks, unsafe_allow_html=True)

with st.expander("Grouped tagging dataset preview", expanded=False):
    st.dataframe(
        st.session_state.df_tagging_unique.head(200).drop(columns=[AGILITY_SOURCE_ROW_COLUMN], errors="ignore"),
        use_container_width=True,
        hide_index=True,
    )

with st.expander("Tag guide", expanded=False):
    st.text(st.session_state.get("tags_text", ""))
