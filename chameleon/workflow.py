"""
Chameleon Workflow Orchestrator

Complete end-to-end workflow for:
1. Data preparation (create preliminary CSV)
2. Distortion generation (with validation)
3. Model evaluation (batch API)
4. Analysis and reporting

This is the main entry point for running the complete Chameleon pipeline.
"""

import os
import sys
import time
import yaml
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, List
from dataclasses import dataclass
from datetime import datetime
from dotenv import dotenv_values

from chameleon.distortion.constants import DEFAULT_MIU_VALUES, DEFAULT_DISTORTIONS_PER_QUESTION
from chameleon.distortion.runner import DistortionRunner, DistortionConfig
from chameleon.distortion.validator import validate_distortion
from chameleon.core.datasets import load_original_files


@dataclass
class WorkflowConfig:
    """Configuration for the complete workflow."""
    project_name: str
    project_dir: Path
    miu_values: List[float]
    distortions_per_question: int
    distortion_model: str
    distortion_api_key: str
    target_model: str
    target_api_key: Optional[str]
    skip_distortion: bool = False
    skip_evaluation: bool = False
    skip_analysis: bool = False
    target_mode: str = "batch"
    target_base_url: Optional[str] = None
    target_api_key_env: Optional[str] = None
    target_provider: str = "openai"
    distortion_vendor: str = "mistral"
    distortion_engine_type: str = "api"
    distortion_provider: Optional[str] = None
    distortion_base_url: Optional[str] = None
    distortion_api_key_env: Optional[str] = None
    allow_unreviewed: bool = False
    
    @classmethod
    def from_project(cls, project_name: str, projects_dir: str = "Projects") -> "WorkflowConfig":
        """Load configuration from a project."""
        from chameleon.models.providers import PROVIDER_SPECS, normalize_provider

        project_dir = Path(projects_dir) / project_name
        config_path = project_dir / "config.yaml"
        env_path = project_dir / ".env"
        
        if not config_path.exists():
            raise FileNotFoundError(f"Project config not found: {config_path}")
        
        with open(config_path, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f)
        if not isinstance(cfg, dict):
            raise ValueError('config.yaml must contain a configuration mapping.')
        
        local_env = dotenv_values(env_path) if env_path.exists() else {}
        
        # Distortion config
        dist_cfg = cfg.get("distortion", {})
        engine_cfg = dist_cfg.get("engine", {})
        dist_vendor = engine_cfg.get("vendor", "mistral")
        dist_provider = engine_cfg.get("provider", dist_vendor)
        dist_base_url = engine_cfg.get("base_url", engine_cfg.get("api_base_url"))
        dist_key_env = engine_cfg.get("api_key_env", engine_cfg.get("api_key_env_var"))
        if dist_provider == "mistral":
            dist_key_env = dist_key_env or "MISTRAL_API_KEY"
        else:
            dist_provider = normalize_provider(dist_provider, dist_base_url)
            dist_key_env = dist_key_env or PROVIDER_SPECS[dist_provider]["api_key_env"]
        
        # Target model config
        target_cfg = cfg.get("target_model", {})
        target_vendor = target_cfg.get("vendor", "openai")
        target_mode = target_cfg.get("mode", "batch")
        target_base_url = target_cfg.get("base_url")
        target_provider = normalize_provider(target_cfg.get("provider", target_vendor), target_base_url)
        target_key_env = target_cfg.get("api_key_env")
        if not target_key_env:
            target_key_env = PROVIDER_SPECS[target_provider]["api_key_env"]

        def credential(name):
            return os.getenv(name) or local_env.get(name) if name else None
        
        return cls(
            project_name=project_name,
            project_dir=project_dir,
            miu_values=dist_cfg.get("miu_values", DEFAULT_MIU_VALUES),
            distortions_per_question=dist_cfg.get("distortions_per_question", DEFAULT_DISTORTIONS_PER_QUESTION),
            distortion_model=engine_cfg.get("model_name", "mistral-large-latest" if dist_provider == "mistral" else ""),
            distortion_api_key=credential(dist_key_env) or "",
            target_model=target_cfg.get("name", "gpt-5.1"),
            target_api_key=credential(target_key_env),
            target_mode=target_mode,
            target_base_url=target_base_url,
            target_api_key_env=target_key_env,
            target_provider=target_provider,
            distortion_vendor=dist_vendor,
            distortion_engine_type=engine_cfg.get("engine_type", "api"),
            distortion_provider=dist_provider,
            distortion_base_url=dist_base_url,
            distortion_api_key_env=dist_key_env,
        )


class ChameleonWorkflow:
    """
    Orchestrates the complete Chameleon evaluation workflow.
    
    Stages:
    1. PREPARE: Create preliminary CSV with question-miu pairs
    2. DISTORT: Generate distorted versions using LLM
    3. VALIDATE: Check distortion quality and repair failures
    4. EVALUATE: Send to target model for answers
    5. ANALYZE: Calculate metrics and generate reports
    """
    
    def __init__(self, config: WorkflowConfig):
        self.config = config
        self.original_data_dir = config.project_dir / "original_data"
        self.distorted_data_dir = config.project_dir / "distorted_data"
        self.results_dir = config.project_dir / "results"
        self.analysis_dir = self.results_dir / "analysis"
        
        # Ensure directories exist
        for d in [self.distorted_data_dir, self.results_dir, self.analysis_dir]:
            d.mkdir(parents=True, exist_ok=True)
    
    def run(self) -> Dict[str, Any]:
        """
        Run the complete workflow.
        
        Returns:
            Summary dict with results from each stage
        """
        start_time = time.time()
        results = {
            "project": self.config.project_name,
            "start_time": datetime.now().isoformat(),
            "stages": {}
        }
        
        print("=" * 70)
        print("🦎 CHAMELEON WORKFLOW")
        print("=" * 70)
        print(f"Project: {self.config.project_name}")
        print(f"Target Model: {self.config.target_model}")
        print(f"Distortion Model: {self.config.distortion_model}")
        print(f"Miu Values: {self.config.miu_values}")
        print(f"Distortions/Question: {self.config.distortions_per_question}")
        print("=" * 70)
        
        try:
            # Stage 1: Prepare
            print("\n" + "=" * 70)
            print("📋 STAGE 1: DATA PREPARATION")
            print("=" * 70)
            if self.config.skip_distortion and self.config.skip_evaluation:
                results["stages"]["prepare"] = {"skipped": True}
            else:
                results["stages"]["prepare"] = self._stage_prepare()
            
            # Stage 2: Distort
            if not self.config.skip_distortion:
                print("\n" + "=" * 70)
                print("🔄 STAGE 2: DISTORTION GENERATION")
                print("=" * 70)
                results["stages"]["distort"] = self._stage_distort()
                self._require_complete(results["stages"]["distort"], "Distortion")
                if results["stages"]["distort"].get("incomplete", 0):
                    raise ValueError("Distortion generation is incomplete. Resume distort before evaluation.")
            else:
                print("\n⏭️ Skipping distortion stage")
                results["stages"]["distort"] = {"skipped": True}
            
            # Stage 3: Validate
            print("\n" + "=" * 70)
            print("✅ STAGE 3: VALIDATION")
            print("=" * 70)
            if self.config.skip_distortion and self.config.skip_evaluation:
                results["stages"]["validate"] = {"skipped": True}
            else:
                results["stages"]["validate"] = self._stage_validate()
                if results["stages"]["validate"].get("invalid", 0):
                    raise ValueError("Some distortions are missing or invalid. Repair them before evaluation.")
            
            # Stage 4: Evaluate
            if not self.config.skip_evaluation:
                print("\n" + "=" * 70)
                print("🎯 STAGE 4: MODEL EVALUATION")
                print("=" * 70)
                results["stages"]["evaluate"] = self._stage_evaluate()
                self._require_complete(results["stages"]["evaluate"], "Evaluation")
            else:
                print("\n⏭️ Skipping evaluation stage")
                results["stages"]["evaluate"] = {"skipped": True}
            
            # Stage 5: Analyze
            if not self.config.skip_analysis:
                print("\n" + "=" * 70)
                print("📊 STAGE 5: ANALYSIS")
                print("=" * 70)
                results["stages"]["analyze"] = self._stage_analyze()
                self._require_complete(results["stages"]["analyze"], "Analysis")
            else:
                print("\n⏭️ Skipping analysis stage")
                results["stages"]["analyze"] = {"skipped": True}
            
            results["status"] = "success"
            
        except Exception as e:
            print(f"\n❌ Workflow failed: {e}")
            results["status"] = "failed"
            results["error"] = str(e)
        
        elapsed = time.time() - start_time
        results["elapsed_seconds"] = elapsed
        results["end_time"] = datetime.now().isoformat()
        
        print("\n" + "=" * 70)
        print("🏁 WORKFLOW COMPLETE")
        print("=" * 70)
        print(f"Status: {results['status']}")
        print(f"Time: {elapsed/60:.1f} minutes")
        print("=" * 70)
        
        return results
    
    @staticmethod
    def _require_complete(result: Dict[str, Any], stage: str) -> None:
        if result.get("status") != "complete" or result.get("skipped"):
            reason = result.get("message") or result.get("reason") or result.get("status", "unknown status")
            raise RuntimeError(f"{stage} did not complete: {reason}")

    def _distortion_file(self) -> Path:
        for name in ["distortions_complete.csv", "preliminary_distortions.csv", "distortions_in_progress.csv"]:
            path = self.distorted_data_dir / name
            if path.is_file():
                return path
        raise FileNotFoundError("No distortion data found. Run chameleon distort first.")

    def _stage_prepare(self) -> Dict[str, Any]:
        """
        Stage 1: Prepare preliminary CSV.
        
        Creates a CSV with all question-miu pairs ready for distortion.
        """
        if self.config.target_mode == "direct" and (self.config.project_dir / "project_config.yaml").is_file():
            from chameleon.kernel import BenchmarkKernel
            kernel = BenchmarkKernel(self.config.project_dir.parent)
            project = kernel.load_project(self.config.project_name)
            project = kernel.configure(project, levels=self.config.miu_values, variants=self.config.distortions_per_question)
            from chameleon.cli.onboarding import _project_input_files
            files = _project_input_files(project.project_dir)
            if project.config.modality == "text":
                originals = load_original_files(files)
            else:
                from chameleon.media.assets import load_media_original_files
                originals = load_media_original_files(files, asset_root=project.project_dir)
            frame = kernel.validate_input(originals, project.config.modality)
            return {"status": "validated", "questions": len(frame)}
        if self.config.target_mode == "batch":
            from types import SimpleNamespace
            from chameleon.core.datasets import load_project_questions
            from chameleon.cli.onboarding import _validate_batch_answers
            _validate_batch_answers(load_project_questions(SimpleNamespace(original_data_dir=self.original_data_dir)))
        complete_csv = self.distorted_data_dir / "distortions_complete.csv"
        preliminary_csv = self.distorted_data_dir / "preliminary_distortions.csv"
        if complete_csv.is_file():
            return {"status": "exists", "rows": len(pd.read_csv(complete_csv))}
        
        # Check if already exists
        if preliminary_csv.exists():
            df = pd.read_csv(preliminary_csv, encoding='utf-8')
            print(f"✓ Preliminary CSV already exists: {len(df)} rows")
            return {"status": "exists", "rows": len(df)}
        
        # Load original data
        print("Loading original data...")
        original_files = list(self.original_data_dir.glob("*.csv"))
        
        if not original_files:
            raise FileNotFoundError(f"No CSV files found in {self.original_data_dir}")
        
        combined = load_original_files(sorted(original_files)).rename(
            columns={"question": "question_text", "correct_answer": "answer"}
        )
        print(f"Total: {len(combined)} questions")

        # Create preliminary data
        print("\nCreating preliminary CSV...")
        preliminary_data = []
        
        N = self.config.distortions_per_question
        miu_values = sorted(self.config.miu_values)
        
        for _, row in combined.iterrows():
            q_id = row['question_id']
            q_text = row.get('question_text', '')
            answer = row.get('answer', '')
            options = row.get('answer_options', '{}')
            subject = row.get('subject', '')
            
            for miu in miu_values:
                if miu == 0.0:
                    # For miu=0, just one row with original question
                    # composite_key = unique identifier for exact row matching
                    composite_key = f"{q_id}__d0__m0.0"
                    preliminary_data.append({
                        'composite_key': composite_key,
                        'question_id': q_id,
                        'distortion_id': 0,
                        'subject': subject,
                        'miu': miu,
                        'question_text': q_text,
                        'distorted_question': q_text,  # Same as original
                        'answer': answer,
                        'options_json': options,
                        'target_model_name': '',
                        'target_model_answer': '',
                        'is_correct': None,
                    })
                else:
                    # For miu>0, N rows to be filled by distortion
                    for i in range(N):
                        d_id = i + 1  # 1-indexed distortion ID
                        composite_key = f"{q_id}__d{d_id}__m{miu}"
                        preliminary_data.append({
                            'composite_key': composite_key,
                            'question_id': q_id,
                            'distortion_id': d_id,
                            'subject': subject,
                            'miu': miu,
                            'question_text': q_text,
                            'distorted_question': '',  # To be filled
                            'answer': answer,
                            'options_json': options,
                            'target_model_name': '',
                            'target_model_answer': '',
                            'is_correct': None,
                        })
        
        preliminary_df = pd.DataFrame(preliminary_data)
        preliminary_df.to_csv(preliminary_csv, index=False, encoding='utf-8')
        
        print(f"✓ Created preliminary CSV: {len(preliminary_df)} rows")
        return {"status": "created", "rows": len(preliminary_df)}
    
    def _stage_distort(self) -> Dict[str, Any]:
        """
        Stage 2: Generate distortions.
        """
        provider = self.config.distortion_provider or self.config.distortion_vendor
        if self.config.target_mode == "direct" and (self.config.project_dir / "project_config.yaml").is_file():
            from chameleon.kernel import BenchmarkKernel
            kernel = BenchmarkKernel(self.config.project_dir.parent)
            project = kernel.load_project(self.config.project_name)
            return kernel.generate_variants(
                project, model=self.config.distortion_model, provider=provider,
                api_key=self.config.distortion_api_key or None, base_url=self.config.distortion_base_url,
            )
        if provider != "mistral":
            from chameleon.core.project import Project
            from chameleon.core.schemas import BackendType, Modality, ProjectConfig
            from chameleon.core.schemas import DistortionConfig as ProjectDistortionConfig
            from chameleon.kernel import BenchmarkKernel
            from chameleon.models.providers import normalize_provider

            provider = normalize_provider(provider, self.config.distortion_base_url)
            if provider == "python":
                raise ValueError("Use the Python generation API to supply a callable generator.")
            if (self.config.project_dir / Project.CONFIG_FILE).is_file():
                project = Project.load(self.config.project_dir)
            else:
                # Preserve explicit programmatic WorkflowConfig use without
                # requiring a pre-existing interactive project metadata file.
                project = Project(ProjectConfig(
                    project_name=self.config.project_name,
                    modality=Modality.TEXT,
                    model_name=self.config.target_model,
                    backend_type=BackendType.OPENAI,
                    project_dir=str(self.config.project_dir),
                    original_data_dir=str(self.original_data_dir),
                    distorted_data_dir=str(self.distorted_data_dir),
                    results_dir=str(self.results_dir),
                    analysis_dir=str(self.analysis_dir),
                ))
            # The caller's effective workflow settings take precedence over
            # older persisted metadata, without changing original input rows.
            project.config.distortion_config = ProjectDistortionConfig(
                miu_values=self.config.miu_values,
                distortions_per_question=self.config.distortions_per_question,
                engine=project.config.distortion_config.engine,
            )
            kernel = BenchmarkKernel(self.config.project_dir.parent)
            result = kernel.generate_variants(
                project, model=self.config.distortion_model,
                api_key=self.config.distortion_api_key or None,
                provider=provider, base_url=self.config.distortion_base_url,
            )
            project.update_user_config({"distortion": {
                "miu_values": self.config.miu_values,
                "distortions_per_question": self.config.distortions_per_question,
            }})
            return result
        if self.config.distortion_base_url or self.config.distortion_engine_type != "api":
            raise ValueError("Use provider='openai-compatible' with a base URL for an existing local model server.")
        if not self.config.distortion_api_key:
            raise ValueError("Distortion API key not configured; set MISTRAL_API_KEY.")
        
        runner = DistortionRunner(DistortionConfig(
            project_dir=self.config.project_dir,
            miu_values=self.config.miu_values,
            distortions_per_question=self.config.distortions_per_question,
            model=self.config.distortion_model,
            api_key=self.config.distortion_api_key,
        ))
        
        return runner.run(display_progress=True)
    
    def _stage_validate(self) -> Dict[str, Any]:
        """
        Stage 3: Validate distortions and identify failures.
        """
        if self.config.target_mode == "direct" and (self.config.project_dir / "project_config.yaml").is_file():
            from chameleon.kernel import BenchmarkKernel
            kernel = BenchmarkKernel(self.config.project_dir.parent)
            project = kernel.load_project(self.config.project_name)
            frame = kernel.validate_variants(project, kernel.load_variants(project))
            return {"total": len(frame), "valid": len(frame), "invalid": 0, "valid_rate": 1.0}
        csv_path = self._distortion_file()
        df = pd.read_csv(csv_path, encoding="utf-8", keep_default_na=False)
        required = {"question_id", "question_text", "distorted_question", "miu"}
        missing = required - set(df.columns)
        if missing or df.empty:
            raise ValueError(f"Invalid distortion data: missing columns {sorted(missing)} or no rows.")
        df["miu"] = pd.to_numeric(df["miu"], errors="raise")
        
        print("Validating distortions...")
        
        validation_results = []
        invalid_count = 0
        
        for idx, row in df.iterrows():
            if row['miu'] == 0.0:
                continue  # Skip miu=0 (original questions)
            
            original = str(row.get('question_text', ''))
            distorted = str(row.get('distorted_question', ''))
            miu = row['miu']
            
            if pd.isna(row.get('distorted_question')) or distorted == '':
                invalid_count += 1
                continue
            
            result = validate_distortion(original, distorted, miu)
            if not result.is_valid:
                invalid_count += 1
                validation_results.append({
                    'index': idx,
                    'question_id': row['question_id'],
                    'miu': miu,
                    'failures': [f.value for f in result.failures]
                })
        
        valid_count = len(df[df['miu'] > 0]) - invalid_count
        total = len(df[df['miu'] > 0])
        
        print(f"✓ Valid: {valid_count}/{total} ({valid_count*100/total if total else 100.0:.1f}%)")
        print(f"✗ Invalid: {invalid_count}/{total}")
        
        if validation_results:
            # Count failure types
            failure_counts = {}
            for r in validation_results:
                for f in r['failures']:
                    failure_counts[f] = failure_counts.get(f, 0) + 1
            
            print("\nFailure breakdown:")
            for f_type, count in sorted(failure_counts.items(), key=lambda x: -x[1]):
                print(f"  • {f_type}: {count}")
        
        return {
            "total": total,
            "valid": valid_count,
            "invalid": invalid_count,
            "valid_rate": valid_count / total if total > 0 else 0,
        }
    
    def _stage_evaluate(self) -> Dict[str, Any]:
        """Evaluate through the same canonical path as the CLI."""
        if self.config.target_mode == "direct":
            from chameleon.evaluation.direct import run_direct_project
            import json

            paths = run_direct_project(
                self.config.project_dir,
                self.config.target_model,
                base_url=self.config.target_base_url,
                api_key=self.config.target_api_key,
                provider=self.config.target_provider,
                require_review=not self.config.allow_unreviewed,
            )
            self._direct_paths = paths
            summary = json.loads(Path(paths["score"]).read_text(encoding="utf-8"))
            return {
                "status": "complete" if summary.get("chameleon_score") is not None else "error",
                "message": "Direct results saved; inspect failed requests if the score is unavailable.",
                "artifacts": {key: str(value) for key, value in paths.items()},
            }
        if self.config.target_mode != "batch":
            raise ValueError("target_model.mode must be 'direct' or 'batch'.")
        config_path = self.config.project_dir / "project_config.yaml"
        if config_path.is_file():
            from chameleon.core.project import Project
            if Project.load(self.config.project_dir).config.modality != "text":
                raise ValueError("Media modules require direct evaluation; batch mode supports text only.")
        if self.config.target_base_url or self.config.target_provider != "openai":
            raise ValueError("This provider requires direct mode; set target_model.mode to direct or use chameleon evaluate --mode direct.")
        if not self.config.target_api_key:
            raise ValueError("Target model API key is missing. Set OPENAI_API_KEY or skip evaluation explicitly.")

        from chameleon.evaluation.batch_processor import EvaluationConfig, run_evaluation

        return run_evaluation(
            self.config.project_name,
            str(self.config.project_dir.parent),
            skip_confirmation=True,
            config=EvaluationConfig(
                project_dir=self.config.project_dir,
                model=self.config.target_model,
                api_key=self.config.target_api_key,
            ),
        )

    def _stage_analyze(self) -> Dict[str, Any]:
        """Generate a real saved report, failing when evaluated data are unavailable."""
        if self.config.target_mode == "direct":
            from chameleon.benchmark import write_benchmark_report

            saved_paths = getattr(self, "_direct_paths", {})
            candidates = sorted((self.results_dir / "direct").glob("*/results.csv"), reverse=True)
            csv_path = Path(saved_paths["results"]) if "results" in saved_paths else (
                candidates[0] if candidates else self.results_dir / "direct" / "results.csv"
            )
            if not csv_path.is_file():
                raise ValueError("No direct evaluation results found. Run chameleon evaluate --mode direct first.")
            df = pd.read_csv(csv_path, keep_default_na=False, dtype={key: str for key in (
                "question_id", "distortion_id", "answer", "raw_model_answer", "target_model_answer", "options_json", "question_type")})
            paths = write_benchmark_report(df, csv_path.parent)
            report_path = Path(paths["report"])
            if not report_path.is_file():
                raise RuntimeError("Analysis did not produce a report.")
            import json
            summary = json.loads(Path(paths["score"]).read_text(encoding="utf-8"))
            return {
                "status": "complete" if summary.get("chameleon_score") is not None else "error",
                "message": "Inspect direct report for missing requests or rejected paraphrases.",
                "report": str(report_path),
            }

        from chameleon.analysis import run_analysis

        csv_path = self.results_dir / "results.csv"
        if not csv_path.is_file():
            csv_path = self._distortion_file()
        df = pd.read_csv(csv_path, keep_default_na=False)
        required = {"target_model_answer", "target_model_name", "is_correct"}
        if not required <= set(df.columns):
            raise ValueError("No evaluation results found. Run chameleon evaluate first.")
        scored = df["is_correct"].astype(str).str.lower().isin(["true", "false", "1", "0", "1.0", "0.0"])
        if not scored.any():
            raise ValueError("No scored evaluation results found. Run chameleon evaluate first.")
        result = run_analysis(self.config.project_name, str(self.config.project_dir.parent))
        self._require_complete(result, "Analysis")
        report_path = Path(result["output_dir"]) / "EXECUTIVE_REPORT.md"
        if not report_path.is_file():
            raise RuntimeError("Analysis did not produce EXECUTIVE_REPORT.md.")
        return result


def run_workflow(project_name: str, projects_dir: str = "Projects", **kwargs) -> Dict[str, Any]:
    """
    Convenience function to run the complete workflow.
    
    Args:
        project_name: Name of the project
        projects_dir: Base directory for projects
        **kwargs: Additional options (skip_distortion, skip_evaluation, skip_analysis)
    
    Returns:
        Workflow results
    """
    config = WorkflowConfig.from_project(project_name, projects_dir)
    
    # Apply kwargs
    for key, value in kwargs.items():
        if hasattr(config, key):
            setattr(config, key, value)
    
    workflow = ChameleonWorkflow(config)
    return workflow.run()


# CLI entry point
if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Run Chameleon workflow")
    parser.add_argument("project", help="Project name")
    parser.add_argument("--projects-dir", default="Projects", help="Projects directory")
    parser.add_argument("--skip-distortion", action="store_true", help="Skip distortion stage")
    parser.add_argument("--skip-evaluation", action="store_true", help="Skip evaluation stage")
    parser.add_argument("--skip-analysis", action="store_true", help="Skip analysis stage")
    parser.add_argument("--allow-unreviewed", action="store_true", help="Explicit exploratory direct evaluation; otherwise human review is required")
    
    args = parser.parse_args()
    
    result = run_workflow(
        args.project,
        args.projects_dir,
        skip_distortion=args.skip_distortion,
        skip_evaluation=args.skip_evaluation,
        skip_analysis=args.skip_analysis,
        allow_unreviewed=args.allow_unreviewed,
    )
    
    sys.exit(0 if result.get("status") == "success" else 1)

