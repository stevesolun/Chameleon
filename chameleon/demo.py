"""Create a project from bundled sample data and run the standard analysis."""

import json
import shutil
from importlib.resources import files
from pathlib import Path
from typing import Union

import pandas as pd

from chameleon.core.project import Project
from chameleon.core.schemas import BackendType, DistortionEngineConfig, DistortionEngineType, Modality

DEMO_SOURCE = "synthetic_demo"
DEMO_MODEL = "Synthetic demo model"
DEMO_DESCRIPTION = (
    "Synthetic demo with hand-written questions and paraphrases and scripted responses. "
    "The results illustrate the report using synthetic data."
)


def run_demo(project_name: str = "demo", projects_dir: Union[str, Path] = "Projects") -> Path:
    """Build an offline demo and return its executive report path."""
    fixture = files("chameleon").joinpath("data").joinpath("demo_questions.json")
    questions = json.loads(fixture.read_text(encoding="utf-8"))
    miu_values = sorted({variant["miu"] for question in questions for variant in question["variants"]})
    project = Project.create(
        name=project_name,
        modality=Modality.TEXT,
        model_name=DEMO_MODEL,
        backend_type=BackendType.DUMMY,
        base_dir=Path(projects_dir),
        description=DEMO_DESCRIPTION,
        distortion_levels=miu_values,
        distortions_per_question=1,
        distortion_engine=DistortionEngineConfig(
            engine_type=DistortionEngineType.LOCAL,
            vendor="bundled",
            model_name="Hand-written paraphrases",
            use_gpu=False,
        ),
    )

    try:
        from chameleon.analysis import run_analysis

        original_rows = []
        distorted_rows = []
        results_rows = []
        for question in questions:
            question_id = question["question_id"]
            subject = question["subject"]
            correct_answer = question["answer"]
            options_json = json.dumps(question["options"], ensure_ascii=False)
            variants = question["variants"]
            baseline = next(variant["question"] for variant in variants if variant["miu"] == 0)
            original_rows.append({
                "question_id": question_id,
                "subject": subject,
                "question": baseline,
                "answer_options": options_json,
                "correct_answer": correct_answer,
            })

            for variant in variants:
                miu = variant["miu"]
                distortion_id = 0 if miu == 0 else 1
                distorted_row = {
                    "composite_key": f"{question_id}__d{distortion_id}__m{miu}",
                    "question_id": question_id,
                    "distortion_id": distortion_id,
                    "subject": subject,
                    "miu": miu,
                    "question_text": baseline,
                    "distorted_question": variant["question"],
                    "answer": correct_answer,
                    "options_json": options_json,
                    "data_source": DEMO_SOURCE,
                }
                distorted_rows.append(distorted_row)
                synthetic_answer = variant["synthetic_answer"]
                results_rows.append({
                    **distorted_row,
                    "target_model_name": DEMO_MODEL,
                    "target_model_answer": synthetic_answer,
                    "is_correct": synthetic_answer == correct_answer,
                })

        pd.DataFrame(original_rows).to_csv(project.original_data_dir / "demo_questions.csv", index=False)
        pd.DataFrame(distorted_rows).to_csv(
            project.distorted_data_dir / "distortions_complete.csv", index=False
        )
        pd.DataFrame(results_rows).to_csv(project.results_dir / "results.csv", index=False)
        (project.project_dir / Project.README_FILE).write_text(
            f"# {project_name}\n\n{DEMO_DESCRIPTION}\n\n"
            "[Open the executive report](results/analysis/EXECUTIVE_REPORT.md).\n",
            encoding="utf-8",
        )

        analysis = run_analysis(project_name, str(project.project_dir.parent))
        if analysis["status"] != "complete":
            raise RuntimeError(analysis["message"])
        return Path(analysis["output_dir"]) / "EXECUTIVE_REPORT.md"
    except BaseException:
        shutil.rmtree(project.project_dir)
        raise
