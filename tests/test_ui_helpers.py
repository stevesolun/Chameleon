"""Validate single-question and full-project review without a browser or provider."""

import tempfile
import unittest
import io
import zipfile
from pathlib import Path

import pandas as pd

from chameleon.ui import create_benchmark_project, validate_reviewed_variants


class TestUIInputs(unittest.TestCase):
    def test_uploaded_manifests_route_to_selected_modality_before_staging(self):
        from chameleon.kernel import BenchmarkKernel
        from chameleon.ui import _read_questions_csv

        kernel = BenchmarkKernel()
        text = io.StringIO("question_id,question,correct_answer\n001,Identifier?,0001\n")
        self.assertEqual(_read_questions_csv(kernel, text, "text").correct_answer[0], "0001")
        media = io.StringIO("question_id,question,correct_answer,asset_path,invariants\n"
                            "001,Identifier?,0001,records/item,Keep the identifier.\n")
        for modality in ("image", "audio", "video", "time_series", "sensor"):
            row = _read_questions_csv(kernel, media, modality).iloc[0]
            self.assertEqual((row.question_id, row.correct_answer, row.asset_path),
                             ("001", "0001", "records/item"))
        with self.assertRaisesRegex(ValueError, "asset_path"):
            _read_questions_csv(kernel, media, "text")

    def test_shared_transform_names_keep_separate_parameters_and_restore_old_drafts(self):
        from unittest.mock import MagicMock, Mock
        from chameleon.ui import _experiment_controls, _initialize_draft

        st = MagicMock(session_state={})
        store = Mock()
        store.load.return_value = {"state": {"new_modality": "image", "new_transform": "blur",
                                             "new_parameters_blur": '{"max_radius": 3}'}}
        _initialize_draft(st, store)
        st.selectbox.side_effect = lambda label, *a, **kw: "media" if label == "What changes?" else "blur"
        st.text_area.side_effect = lambda label, default, key, **kw: st.session_state.setdefault(key, default)
        st.number_input.return_value = 42
        self.assertEqual(_experiment_controls(st, "image", "new")["parameters"], {"max_radius": 3.0})
        self.assertEqual(_experiment_controls(st, "video", "new")["parameters"], {"max_sigma": 1.5})
        st.text_area.side_effect = None
        st.text_area.return_value = '{"max_sigma": 1000}'
        with self.assertRaisesRegex(ValueError, "max_sigma"):
            _experiment_controls(st, "video", "new")

    def test_numeric_preview_keeps_index_labels_and_decimal_precision(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from chameleon.ui import _preview_asset

        with tempfile.TemporaryDirectory() as root:
            project = SimpleNamespace(project_dir=Path(root))
            table = Path(root) / "measurements.csv"
            table.write_text("timestamp,x\n001,9007199254740993.0\nNA,2.00\nNULL,1e3\n" +
                             "".join(f"{i},4\n" for i in range(3, 205)), encoding="utf-8")
            for modality in ("time_series", "sensor"):
                st = Mock()
                _preview_asset(st, project, table.name, modality, "Original asset")
                frame = st.dataframe.call_args.args[0]
                self.assertEqual(len(frame), 200)
                self.assertEqual(frame.timestamp[:3].tolist(), ["001", "NA", "NULL"])
                self.assertEqual(frame.x[:3].tolist(), ["9007199254740993.0", "2.00", "1e3"])

    def test_review_uses_the_original_video_container_and_offers_the_file(self):
        from types import SimpleNamespace
        from unittest.mock import Mock
        from chameleon.ui import _preview_asset

        with tempfile.TemporaryDirectory() as root:
            project = SimpleNamespace(project_dir=Path(root))
            for name, mime in (("a.MOV", "video/quicktime"), ("b.webm", "video/webm"), ("c.mp4", "video/mp4")):
                st = Mock()
                (Path(root) / name).write_bytes(b"fixture")
                _preview_asset(st, project, name, "video", "Presented asset")
                st.video.assert_called_once_with(b"fixture", format=mime)
                self.assertEqual(st.download_button.call_args.kwargs["file_name"], name)
                self.assertEqual(st.download_button.call_args.kwargs["mime"], mime)

    def test_launch_table_preserves_literal_references_and_asset_paths(self):
        from chameleon.ui import _launch_questions
        from chameleon.core.datasets import questions_document
        frame = pd.DataFrame([
            {"question_id": "001", "question": "Which value?", "answer_options": {"A": "NA", "B": "1e3"},
             "correct_answer": "A", "asset_path": "figures/a.png", "invariants": "Preserve the scale."},
            {"question_id": "002", "question": "What identifier?", "answer_options": {},
             "correct_answer": "0001", "asset_path": "figures/b.png", "invariants": "Preserve the digits."},
        ])
        rows = _launch_questions(questions_document(frame))
        self.assertEqual(list(rows["Question ID"]), ["001", "002"])
        self.assertEqual(list(rows["Correct answer"]), ["A. NA", "0001"])
        self.assertEqual(list(rows["Asset"]), ["figures/a.png", "figures/b.png"])
        self.assertEqual(list(rows["Answer choices"]), ["A. NA  |  B. 1e3", ""])
        self.assertEqual(list(rows["Must preserve"]), ["Preserve the scale.", "Preserve the digits."])

    def upload(self, name, value):
        stream = io.BytesIO(value)
        stream.name = name
        return stream

    def test_builder_draft_fields_preserve_literal_answers_and_reject_invalid_types(self):
        from chameleon.ui import _draft_field, _validate_draft_values
        rows = [{"question_id": "q1", "question": "Give the identifier.", "question_type": "reference_answer",
                 "answer_options": {}, "correct_answer": "001"}]
        values = {"setup_input_method": "Build questions manually", "setup_builder_questions": rows,
                  "builder_type": "reference_answer", "builder_reference": "001", "builder_choice_count": 8}
        self.assertTrue(all(_draft_field(key) for key in values))
        _validate_draft_values(values)
        self.assertEqual(rows[0]["correct_answer"], "001")
        for key in ("setup_session_key_target_scope", "setup_receipt_target", "setup_launch_consent_binding", "operation_key_id"):
            self.assertFalse(_draft_field(key))
        with self.assertRaises(ValueError):
            _validate_draft_values({"builder_choice_count": 9})
        with self.assertRaises(ValueError):
            _validate_draft_values({"builder_type": "ungraded"})

    def test_launch_secret_reset_rotates_widgets_and_revokes_checks_and_consents(self):
        from types import SimpleNamespace
        from chameleon.ui import _clear_launch_credentials
        state = {"setup_session_key_target_a_0": "secret", "operation_key_run_a_0": "secret",
                 "setup_receipt_target": {"status": "connected"}, "setup_launch_consent_a": True,
                 "operation_consent_a": True, "setup_builder_questions": [{"question_id": "q"}]}
        _clear_launch_credentials(SimpleNamespace(session_state=state))
        self.assertEqual(state["_launch_credentials_epoch"], 1)
        self.assertEqual(state["setup_session_key_target_a_0"], "")
        self.assertEqual(state["operation_key_run_a_0"], "")
        self.assertFalse(state["setup_launch_consent_a"])
        self.assertFalse(state["operation_consent_a"])
        self.assertNotIn("setup_receipt_target", state)
        self.assertEqual(state["setup_builder_questions"], [{"question_id": "q"}])

    def test_wizard_generator_save_failure_rolls_back_only_new_project(self):
        from unittest.mock import patch
        frame = pd.DataFrame([{"question_id": "q1", "question": "What is 2 plus 2?",
            "answer_options": '{"A":"3","B":"4"}', "correct_answer": "B"}])
        generator = {"provider": "anthropic", "model": "rewriter"}
        with tempfile.TemporaryDirectory() as directory:
            with patch("chameleon.kernel.BenchmarkKernel.configure", side_effect=OSError("fixture settings failure")):
                with self.assertRaisesRegex(OSError, "fixture settings failure"):
                    create_benchmark_project(frame, "new", "target", directory, [0, 1], 1, generator=generator)
            self.assertFalse((Path(directory) / "new").exists())
            created = create_benchmark_project(frame, "new", "target", directory, [0, 1], 1, generator=generator)
            self.assertTrue(created.project_dir.is_dir())
            with self.assertRaises((ValueError, FileExistsError)):
                create_benchmark_project(frame, "new", "target", directory, [0, 1], 1, generator=generator)
            self.assertTrue(created.project_dir.is_dir())

    def test_mu_editor_uses_shared_parser_and_adds_baseline(self):
        from chameleon.ui import parse_mu_grid
        self.assertEqual(parse_mu_grid("0-1:0.25"), [0, .25, .5, .75, 1])
        self.assertEqual(parse_mu_grid("0.25,1"), [0, .25, 1])

    def test_stage_uploaded_assets_resolves_only_uploaded_references(self):
        from chameleon.ui import stage_uploaded_assets
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as bundle:
            bundle.writestr("images/cats.png", b"image-content")
        frame = pd.DataFrame({"asset_path": ["images/cats.png"]})
        with tempfile.TemporaryDirectory() as directory:
            result = stage_uploaded_assets(frame, [self.upload("media.zip", archive.getvalue())], directory)
            self.assertEqual(Path(result.asset_path.iloc[0]).read_bytes(), b"image-content")
            self.assertEqual(frame.asset_path.iloc[0], "images/cats.png")
            with self.assertRaisesRegex(ValueError, "Upload the referenced"):
                stage_uploaded_assets(pd.DataFrame({"asset_path": ["/etc/passwd"]}), [], directory)

    def test_archive_cannot_escape_or_expand_past_limit(self):
        from chameleon.ui import stage_uploaded_assets
        for name, payload, limit in [("../escape", b"x", 50), ("huge", b"x" * 100, 10)]:
            archive = io.BytesIO()
            with zipfile.ZipFile(archive, "w") as bundle:
                bundle.writestr(name, payload)
            with tempfile.TemporaryDirectory() as directory:
                with self.assertRaises(ValueError):
                    stage_uploaded_assets(pd.DataFrame({"asset_path": [name]}), [self.upload("media.zip", archive.getvalue())], directory, max_bytes=limit)

    def test_archive_symlinks_and_duplicate_names_are_rejected(self):
        from chameleon.ui import stage_uploaded_assets
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w") as bundle:
            entry = zipfile.ZipInfo("link")
            entry.create_system = 3
            entry.external_attr = 0o120777 << 16
            bundle.writestr(entry, "/etc/passwd")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "symbolic links"):
                stage_uploaded_assets(pd.DataFrame({"asset_path": ["link"]}), [self.upload("media.zip", archive.getvalue())], directory)
            with self.assertRaisesRegex(ValueError, "Duplicate uploaded"):
                stage_uploaded_assets(pd.DataFrame({"asset_path": ["a.png"]}), [self.upload("a.png", b"x"), self.upload("a.png", b"y")], directory)

    def test_preview_cannot_read_outside_the_project(self):
        from types import SimpleNamespace
        from chameleon.ui import resolve_project_asset
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "project"
            root.mkdir()
            outside = Path(directory) / "outside"
            outside.write_text("private")
            with self.assertRaisesRegex(ValueError, "inside the selected project"):
                resolve_project_asset(SimpleNamespace(project_dir=root), outside)

    def test_transform_parameters_must_be_an_object(self):
        from chameleon.ui import parse_transform_parameters
        self.assertEqual(parse_transform_parameters('{"max_radius": 2}'), {"max_radius": 2})
        for value in ["[]", "null", "not-json"]:
            with self.assertRaises(ValueError):
                parse_transform_parameters(value)

    def test_unknown_cost_is_distinct_from_explicit_zero(self):
        from chameleon.ui import display_money
        for value in (None, float("nan"), float("inf"), -1):
            self.assertEqual(display_money(value), "Unavailable")
        self.assertEqual(display_money(0), "USD 0.000000")
        self.assertEqual(display_money(.125), "USD 0.125000")

    def test_events_show_tail_and_keep_unreadable_evidence_line(self):
        import json
        from chameleon.ui import read_run_events
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            payload = "\n".join(json.dumps({"event": "row_completed", "row_id": i}) for i in range(5)) + "\nunfinished"
            path.write_text(payload, encoding="utf-8")
            events = read_run_events(directory, limit=3)
            self.assertEqual([event.get("row_id") for event in events[:2]], [3, 4])
            self.assertEqual(events[-1]["event"], "unreadable_log_line")
            self.assertEqual(path.read_text(encoding="utf-8"), payload)

    def test_report_archive_contains_runtime_evidence_and_excludes_symlinks(self):
        from chameleon.ui import report_archive
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = {"run.json", "inputs.csv", "events.jsonl", "estimate.json", "generation_run.json", "generation_events.jsonl",
                     "generation_estimate.json", "connection_checks.json", "final_report/REPORT.md", "final_report/score.json"}
            for name in names:
                (root / name).parent.mkdir(parents=True, exist_ok=True)
                (root / name).write_text("public evidence", encoding="utf-8")
            (root / ".env").write_text("SECRET=private", encoding="utf-8")
            try:
                (root / "REPORT.md").symlink_to(root / ".env")
            except OSError:
                pass
            with zipfile.ZipFile(io.BytesIO(report_archive(root))) as archive:
                self.assertEqual(set(archive.namelist()), names)
                self.assertNotIn(b"private", b"".join(archive.read(name) for name in archive.namelist()))

    def test_answer_table_preserves_literals_and_rejects_malformed_or_linked_csv(self):
        import os
        from unittest.mock import MagicMock, patch
        from chameleon.ui import _show_run_answers
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            path = directory / "results.csv"
            path.write_text("question_id,distortion_id,expected_answer,model_answer,raw_model_answer,is_correct\n"
                            "001,002,NA,1e3,0001,0\n", encoding="utf-8")
            st = MagicMock()
            _show_run_answers(st, directory)
            row = st.dataframe.call_args.args[0].iloc[0]
            self.assertEqual(row.tolist(), ["001", "002", "NA", "1e3", "0001", 0])
            for invalid in (b"", b"wrong,headers\n1,2", b"question_id,is_correct\n1,\"private", b"\xff"):
                path.write_bytes(invalid)
                st.reset_mock()
                _show_run_answers(st, directory)
                st.dataframe.assert_not_called()
                st.warning.assert_called_once()
                self.assertNotIn("private", st.warning.call_args.args[0])
            path.unlink()
            private = directory / "private.csv"
            private.write_text("question_id,is_correct\nprivate,1\n", encoding="utf-8")
            for link in (os.link, os.symlink):
                try:
                    link(private, path)
                except OSError:
                    continue  # Some Windows CI hosts do not permit symbolic links.
                st.reset_mock()
                with patch("pandas.read_csv") as read:
                    _show_run_answers(st, directory)
                    read.assert_not_called()
                st.dataframe.assert_not_called()
                st.warning.assert_called_once()
                path.unlink()

    def test_pdf_download_is_on_demand_bound_to_run_and_matches_zip(self):
        from types import SimpleNamespace
        from unittest.mock import MagicMock, Mock, patch
        from chameleon.ui import _report_downloads
        renderer = Mock(side_effect=[b"%PDF-1.7 first", b"%PDF-1.7 resumed"])
        st = MagicMock(session_state={})
        markdown, pdf, archive = st.columns.return_value = [MagicMock() for _ in range(3)]
        slot = pdf.empty.return_value
        with tempfile.TemporaryDirectory() as folder, patch.dict(
                "sys.modules", {"chameleon.pdf_report": SimpleNamespace(render_pdf=renderer)}):
            directory = Path(folder) / "run with spaces"
            directory.mkdir()
            (directory / "score.json").write_text('{"chameleon_score": null}')
            (directory / "REPORT.md").write_bytes("# Chameleon μ".encode())
            (directory / "final_report").mkdir()
            (directory / "final_report" / "REPORT.pdf").write_bytes(b"stale")
            slot.button.return_value = False
            _report_downloads(st, directory, "my/project")
            renderer.assert_not_called()
            self.assertEqual(markdown.download_button.call_args.kwargs["on_click"], "ignore")
            self.assertEqual(archive.download_button.call_args.kwargs["on_click"], "ignore")
            self.assertEqual(markdown.download_button.call_args.args[1], "# Chameleon μ".encode())
            self.assertRegex(markdown.download_button.call_args.args[2], r"^[A-Za-z0-9_.-]+\.md$")
            with zipfile.ZipFile(io.BytesIO(archive.download_button.call_args.args[1])) as bundle:
                self.assertNotIn("final_report/REPORT.pdf", bundle.namelist())

            slot.button.return_value = True
            _report_downloads(st, directory, "my/project")
            _report_downloads(st, directory, "my/project")
            renderer.assert_called_once_with(directory)
            self.assertEqual(slot.download_button.call_args.kwargs["on_click"], "ignore")
            self.assertEqual(slot.download_button.call_args.args[1], b"%PDF-1.7 first")
            with zipfile.ZipFile(io.BytesIO(archive.download_button.call_args.args[1])) as bundle:
                self.assertEqual(bundle.read("final_report/REPORT.pdf"), b"%PDF-1.7 first")

            (directory / "score.json").write_text('{"chameleon_score": 100}')
            _report_downloads(st, directory, "my/project")
            self.assertEqual(slot.download_button.call_args.args[1], b"%PDF-1.7 resumed")
            other = Path(folder) / "second-run"
            other.mkdir()
            (other / "REPORT.md").write_bytes(b"Another report")
            (other / "score.json").write_bytes(b"{}")
            slot.button.return_value = False
            slot.download_button.reset_mock()
            _report_downloads(st, other, "my/project")
            slot.download_button.assert_not_called()
            self.assertNotIn("_prepared_report_pdf", st.session_state)

    def test_pdf_failure_keeps_markdown_and_archive_available_without_leaking_errors(self):
        from types import SimpleNamespace
        from unittest.mock import MagicMock, Mock, patch
        from chameleon.ui import _report_downloads
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            (directory / "score.json").write_text("{}")
            (directory / "REPORT.md").write_text("Report")
            for error in (ImportError("private-library-detail"), ValueError("private-report-detail")):
                with self.subTest(error=error), patch.dict("sys.modules", {
                        "chameleon.pdf_report": SimpleNamespace(render_pdf=Mock(side_effect=error))}):
                    st = MagicMock(session_state={})
                    markdown, pdf, archive = st.columns.return_value = [MagicMock() for _ in range(3)]
                    pdf.empty.return_value.button.return_value = True
                    _report_downloads(st, directory, "project")
                    st.error.assert_called_once()
                    self.assertNotIn("private", st.error.call_args.args[0])
                    markdown.download_button.assert_called_once()
                    archive.download_button.assert_called_once()
                    pdf.empty.return_value.download_button.assert_not_called()
                    self.assertEqual(st.session_state, {})

    def test_archive_rejects_linked_final_report_parent_and_report_picker_uses_root(self):
        from chameleon.ui import report_archive, saved_report_paths
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "run"
            final = run / "final_report"
            final.mkdir(parents=True)
            (run / "REPORT.md").write_text("root report", encoding="utf-8")
            (final / "REPORT.md").write_text("nested report", encoding="utf-8")
            (final / "score.json").write_text("{}", encoding="utf-8")
            self.assertEqual(saved_report_paths(root), [run / "REPORT.md"])
            (final / "REPORT.md").unlink()
            (final / "score.json").unlink()
            final.rmdir()
            secret = root / "private"
            secret.mkdir()
            (secret / "REPORT.md").write_text("secret", encoding="utf-8")
            try:
                final.symlink_to(secret, target_is_directory=True)
            except OSError:
                return
            with zipfile.ZipFile(io.BytesIO(report_archive(run))) as archive:
                self.assertEqual(archive.namelist(), ["REPORT.md"])
                self.assertEqual(archive.read("REPORT.md"), b"root report")


class TestUIReviewHelpers(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        questions = [
            ("001", "Arithmetic", "What is 2 plus 2?", "Which value equals the sum of 2 and 2?"),
            ("002", "Geography", "Which city is Canada's capital?", "Name the capital city of Canada."),
        ]
        options = ['{"A":"3","B":"4"}', '{"A":"Ottawa","B":"Toronto"}']
        answers = ["B", "A"]
        originals = []
        variants = []
        for (question_id, subject, original, rewrite), choices, answer in zip(
            questions, options, answers
        ):
            originals.append({
                "question_id": question_id,
                "subject": subject,
                "question": original,
                "answer_options": choices,
                "correct_answer": answer,
            })
            for level, wording in [(0.0, original), (1.0, rewrite)]:
                variants.append({
                    "question_id": question_id,
                    "question_text": original,
                    "subject": "Unrelated imported category",
                    "distorted_question": wording,
                    "options_json": choices,
                    "answer": answer,
                    "miu": level,
                    "semantic_review": "approved",
                })
        self.project = create_benchmark_project(
            pd.DataFrame(originals), "review", "local-test", Path(scratch.name), [0.0, 1.0], 1
        )
        self.variants = pd.DataFrame(variants)

    def test_review_one_complete_question_while_another_is_pending(self):
        pending = self.variants.question_id.eq("002") & self.variants.miu.eq(1)
        self.variants.loc[pending, "distorted_question"] = ""

        with self.assertRaisesRegex(ValueError, "distorted_question must not be blank"):
            validate_reviewed_variants(self.project, self.variants)

        first_question = self.variants.loc[self.variants.question_id.eq("001")]
        reviewed = validate_reviewed_variants(self.project, first_question, question_ids=["001"])
        self.assertEqual(reviewed.question_id.tolist(), ["001", "001"])
        self.assertEqual(reviewed.semantic_review.tolist(), ["baseline", "approved"])
        self.assertEqual(self.variants.loc[pending, "distorted_question"].tolist(), [""])

    def test_full_review_uses_original_subjects_and_canonical_baseline_statuses(self):
        reviewed = validate_reviewed_variants(self.project, self.variants)

        self.assertEqual(reviewed.subject.tolist(), ["Arithmetic", "Arithmetic", "Geography", "Geography"])
        self.assertEqual(reviewed.semantic_review.tolist(), ["baseline", "approved", "baseline", "approved"])
        self.assertEqual(reviewed.question_id.tolist(), ["001", "001", "002", "002"])


class TestUIConnections(unittest.TestCase):
    def test_new_local_project_reuses_connection_for_generation(self):
        from chameleon.kernel import BenchmarkKernel
        questions = pd.DataFrame([{
            "question_id": "q1", "question": "What is 2 plus 2?",
            "answer_options": '{"A":"3","B":"4"}', "correct_answer": "B",
        }])
        with tempfile.TemporaryDirectory() as directory:
            project = create_benchmark_project(
                questions, "local", "my-local-model", directory, [0.0, 1.0], 1,
                provider="openai-compatible", base_url="http://localhost:1234/v1",
            )
            saved = BenchmarkKernel(directory).load_project("local")
            engine = saved.config.distortion_config.engine
            self.assertEqual(engine.vendor, "openai-compatible")
            self.assertEqual(engine.model_name, "my-local-model")
            self.assertEqual(engine.api_base_url, "http://localhost:1234/v1")
            self.assertIsNone(engine.api_key_env_var)
            self.assertFalse((project.project_dir / ".env").exists())

    def test_connection_check_makes_one_request_and_closes_adapter(self):
        from unittest.mock import patch
        from chameleon.models.providers import TargetAdapter
        from chameleon.ui import check_model_connection
        requests, closed = [], []
        adapter = TargetAdapter({}, complete_fn=lambda messages: requests.append(messages) or "OK",
                                close_fn=lambda: closed.append(True))
        with patch("chameleon.models.providers.create_target_adapter", return_value=adapter) as create:
            self.assertTrue(check_model_connection("local-model", "openai-compatible", "http://localhost:1234/v1"))
        create.assert_called_once_with("local-model", provider="openai-compatible", base_url="http://localhost:1234/v1", api_key=None)
        self.assertEqual(len(requests), 1)
        self.assertEqual(closed, [True])
        self.assertNotIn("correct_answer", str(requests))

    def test_connection_check_rejects_empty_response(self):
        from unittest.mock import patch
        from chameleon.models.providers import TargetAdapter
        from chameleon.ui import check_model_connection
        with patch("chameleon.models.providers.create_target_adapter", return_value=TargetAdapter({}, complete_fn=lambda messages: "")):
            with self.assertRaisesRegex(ValueError, "returned no text"):
                check_model_connection("test-model", "openai")

    def test_media_connection_check_uses_question_asset_and_transport_settings(self):
        from unittest.mock import MagicMock, patch
        from chameleon.ui import check_model_connection
        adapter = MagicMock(return_value="B")
        adapter.__enter__.return_value = adapter
        sample = {"question": "How many cats?", "choices": {"A": "One", "B": "Two"},
                  "assets": [{"path": "/project/cats.png", "sha256": "a" * 64}]}
        transport = {"max_asset_bytes": 12345}
        with patch("chameleon.models.multimodal.create_multimodal_adapter", return_value=adapter) as create:
            self.assertTrue(check_model_connection("vision-model", "openai", modality="image", sample=sample, transport=transport))
        create.assert_called_once_with("vision-model", provider="openai", modality="image", base_url=None, api_key=None, settings=transport)
        adapter.assert_called_once_with(sample["question"], sample["choices"], sample["assets"])
        self.assertNotIn("correct_answer", str(adapter.call_args))
