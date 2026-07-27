"""
Airflow DAG: orchestrates the real-data scenario pipeline as independent,
retryable tasks - load -> quality checks -> tagging -> publish.

NOTE: this DAG file is written to standard Airflow syntax to demonstrate
how the pipeline in src/pipeline.py would be scheduled and monitored in
production (with retries, SLAs, and task-level observability). It is not
executed as part of this take-home/portfolio project - the equivalent
logic is run directly via src/pipeline.py for local development, the same
way you'd unit-test each task before wiring it into a live DAG.

In a real Wayve-style deployment "load" would be triggered by new data
landing in the corpus (sensor-based trigger) rather than a fixed schedule,
would stream/batch far more than 2-10 scenes, and "publish" would write to
a versioned data lake / feature store rather than a local Parquet file.
"""
from datetime import datetime, timedelta

from airflow import DAG
from airflow.operators.python import PythonOperator

import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from load_nuscenes import load_all
from data_quality import run_quality_checks
from scenario_tagging import run_tagging
from pipeline import build_coverage_report

PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
OUTPUTS_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
MAX_SCENES = 2  # sample-scoped for this project; None runs the full mini split

default_args = {
    "owner": "data-engineering",
    "retries": 2,
    "retry_delay": timedelta(minutes=5),
    "email_on_failure": True,
}

with DAG(
    dag_id="av_scenario_ingestion_pipeline",
    description="Load, validate, tag, and publish AV scenario data for ML training/eval",
    schedule_interval="@hourly",  # in production: event-driven on new corpus data
    start_date=datetime(2026, 1, 1),
    default_args=default_args,
    catchup=False,
    tags=["data-engineering", "ml-support", "autonomous-driving"],
) as dag:

    def _load(**context):
        os.makedirs(PROCESSED_DIR, exist_ok=True)
        ego_motion, ego_pose_kf, camera, meta = load_all(max_scenes=MAX_SCENES)
        # Small enough at this scale to pass via local Parquet + XCom path refs;
        # at production scale this would hand off object-store paths instead.
        ego_motion.to_parquet(os.path.join(PROCESSED_DIR, "_stage_ego_motion.parquet"), index=False)
        ego_pose_kf.to_parquet(os.path.join(PROCESSED_DIR, "_stage_ego_pose_kf.parquet"), index=False)
        camera.to_parquet(os.path.join(PROCESSED_DIR, "_stage_camera.parquet"), index=False)
        meta.to_parquet(os.path.join(PROCESSED_DIR, "_stage_meta.parquet"), index=False)

    def _run_quality_checks(**context):
        import pandas as pd
        ego_motion = pd.read_parquet(os.path.join(PROCESSED_DIR, "_stage_ego_motion.parquet"))
        ego_pose_kf = pd.read_parquet(os.path.join(PROCESSED_DIR, "_stage_ego_pose_kf.parquet"))
        camera = pd.read_parquet(os.path.join(PROCESSED_DIR, "_stage_camera.parquet"))

        result = run_quality_checks(ego_motion, ego_pose_kf, camera)
        os.makedirs(OUTPUTS_DIR, exist_ok=True)
        import json
        with open(os.path.join(OUTPUTS_DIR, "quality_report.json"), "w") as f:
            json.dump(result, f, indent=2)
        context["ti"].xcom_push(key="flagged_scene_ids", value=result["summary"]["flagged_scene_ids"])

    def _run_tagging(**context):
        import pandas as pd
        ego_motion = pd.read_parquet(os.path.join(PROCESSED_DIR, "_stage_ego_motion.parquet"))
        meta = pd.read_parquet(os.path.join(PROCESSED_DIR, "_stage_meta.parquet"))

        tagged_df = run_tagging(ego_motion, meta)
        tagged_df.to_parquet(os.path.join(PROCESSED_DIR, "tagged_scenes_raw.parquet"), index=False)

    def _publish(**context):
        import pandas as pd
        import json

        tagged_df = pd.read_parquet(os.path.join(PROCESSED_DIR, "tagged_scenes_raw.parquet"))
        flagged_ids = context["ti"].xcom_pull(key="flagged_scene_ids", task_ids="quality_checks")
        tagged_df["quality_flagged"] = tagged_df.scene_id.isin(flagged_ids or [])
        tagged_df.to_parquet(os.path.join(PROCESSED_DIR, "tagged_scenes.parquet"), index=False)

        with open(os.path.join(OUTPUTS_DIR, "quality_report.json")) as f:
            quality_result = json.load(f)
        coverage = build_coverage_report(tagged_df, quality_result["summary"])
        with open(os.path.join(OUTPUTS_DIR, "coverage_report.json"), "w") as f:
            json.dump(coverage, f, indent=2)

    load = PythonOperator(
        task_id="load_nuscenes_scenes",
        python_callable=_load,
    )

    quality_checks = PythonOperator(
        task_id="quality_checks",
        python_callable=_run_quality_checks,
    )

    tagging = PythonOperator(
        task_id="scenario_tagging",
        python_callable=_run_tagging,
    )

    publish = PythonOperator(
        task_id="publish_model_ready_dataset",
        python_callable=_publish,
    )

    load >> quality_checks >> tagging >> publish
