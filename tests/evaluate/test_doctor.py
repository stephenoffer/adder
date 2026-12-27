"""The aggregate check, its ranking rule, and its exit code.

`doctor` computes nothing itself — every check delegates to the module that
owns the measurement. So these tests are about the contract around the checks:
findings are ordered by dollars, materiality has a floor, `--strict` means
something stable, and a check that cannot run says SKIP rather than OK.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from adder.evaluate import doctor
from adder.evaluate.doctor import (
    MATERIAL_SHARE,
    MIN_MATERIAL,
    Check,
    _material,
    check_prices,
    report,
    run,
)


class TestMateriality:
    def test_absolute_floor(self):
        assert _material(MIN_MATERIAL, 1e9) is True
        assert _material(MIN_MATERIAL - 0.01, 1e9) is False

    def test_relative_floor_catches_small_workloads(self):
        assert _material(0.5, 1.0) is True          # half of everything
        assert _material(0.5, 1e6) is False

    def test_share_threshold_is_honoured(self):
        total = 100.0
        assert _material(total * MATERIAL_SHARE, total) is True


class TestTheGuardCheck:
    """The only finding in `doctor` about money that has not been spent yet,
    which is why an advisory guard is reported as a problem and not as a
    preference. Its whole saving is multiplied by a guess."""

    def test_an_uninstalled_guard_fails_and_points_at_activation(self, monkeypatch):
        from adder.evaluate import doctor
        monkeypatch.setattr("adder.decide.guard.installed_in", lambda *a, **k: [])
        got = doctor.check_guard()
        assert not got.ok and 'adder auto on' in got.action

    def test_an_installed_but_advisory_guard_is_also_a_finding(self, monkeypatch):
        from adder.evaluate import doctor
        monkeypatch.setattr("adder.decide.guard.installed_in",
                            lambda *a, **k: [Path('/somewhere/settings.json')])
        monkeypatch.setenv('ADDER_GUARD_ENFORCE', 'off')
        got = doctor.check_guard()
        assert not got.ok and '--full' in got.action

    def test_an_enforcing_guard_passes_that_gate(self, monkeypatch):
        from adder.evaluate import doctor
        monkeypatch.setattr("adder.decide.guard.installed_in",
                            lambda *a, **k: [Path('/somewhere/settings.json')])
        monkeypatch.setenv('ADDER_GUARD_ENFORCE', 'full')
        got = doctor.check_guard()
        assert 'advisory' not in got.headline


class TestTheGuardCheckBesideThePlugin:
    """Plugin hooks and settings.json hooks merge without deduplication."""

    def test_hooks_declared_by_both_are_a_finding(self, monkeypatch):
        from adder.evaluate import doctor
        monkeypatch.setattr("adder.decide.auto.plugin_enabled", lambda *a, **k: True)
        monkeypatch.setattr("adder.decide.guard.installed_in",
                            lambda *a, **k: [Path('/somewhere/settings.json')])
        got = doctor.check_guard()
        assert not got.ok and 'twice' in got.headline
        assert 'adder auto on' in got.action

    def test_the_plugin_alone_counts_as_installed(self, monkeypatch):
        from adder.evaluate import doctor
        monkeypatch.setattr("adder.decide.auto.plugin_enabled", lambda *a, **k: True)
        monkeypatch.setattr("adder.decide.guard.installed_in", lambda *a, **k: [])
        monkeypatch.setenv('ADDER_GUARD_ENFORCE', 'off')
        got = doctor.check_guard()
        assert 'not installed' not in got.headline
        assert 'advisory' in got.headline


class TestHonestDegradation:
    """What `doctor` says on a machine that has not been running long.

    Everything in this tool that adapts -- the size model, `p_fail`, the uptake
    term, savings read as a trend -- needs weeks of transcripts. Below that
    each one silently falls back to a prior measured on one workload, and the
    report reads exactly the same either way. That is the failure mode this
    project names as its worst: a confident number with nothing behind it.
    """

    def test_a_fresh_machine_is_told_which_numbers_are_not_its_own(
            self, tmp_path, make_sessions, isolated_home):
        from adder.evaluate import doctor

        got = doctor.check_history(tmp_path, make_sessions(3))
        assert not got.ok
        assert got.detail, "a finding with no list is an accusation, not a report"

    @pytest.mark.parametrize("name, what", [
        ("adder.decide.track.outcomes.load", "p_fail"),
        ("adder.measure.session.horizon.Horizon.from_sessions", "horizon"),
        ("adder.decide.guard.uptake", "uptake")])
    def test_a_check_that_crashed_does_not_vouch_for_the_number(
            self, name, what, tmp_path, make_sessions, isolated_home, monkeypatch):
        from adder.evaluate import doctor

        def broken(*a, **k):
            raise OSError("unreadable")

        monkeypatch.setattr(name, broken)
        got = doctor.check_history(tmp_path, make_sessions(3))
        assert not got.ok
        assert any(what in d and "OSError: unreadable" in d for d in got.detail)

    def test_it_is_not_priced(self, tmp_path, make_sessions, isolated_home):
        """Being new is not a defect and costs nothing. Putting a dollar figure
        on it would push it up the ranking over findings that are real money."""
        from adder.evaluate import doctor

        assert doctor.check_history(tmp_path, make_sessions(3)).dollars == 0.0

    def test_a_prior_within_the_band_is_not_a_finding(self, monkeypatch):
        from adder.core.shapes import PRIOR, SizeModel
        from adder.evaluate import doctor

        tool = next(iter(PRIOR))
        model = SizeModel(shapes={}, heads={},
                          tools={tool: (0, PRIOR[tool][1], 50)},
                          built=1.0, calls=50)
        monkeypatch.setattr("adder.core.shapes.load_model", lambda *a, **k: model)
        assert doctor.check_prior(None).ok

    def test_a_prior_that_is_orders_out_becomes_a_finding(self, monkeypatch):
        """On the machine this was written for, `Agent` was 13.5x out -- and it
        was a column in a report nobody opens unless they already suspect the
        guard."""
        from adder.core.shapes import PRIOR, SizeModel
        from adder.evaluate import doctor

        tool = next(iter(PRIOR))
        model = SizeModel(shapes={}, heads={},
                          tools={tool: (0, max(1, PRIOR[tool][1] // 14), 50)},
                          built=1.0, calls=50)
        monkeypatch.setattr("adder.core.shapes.load_model", lambda *a, **k: model)
        got = doctor.check_prior(None)
        assert not got.ok and tool in got.detail[0] and "--learn" in got.action

    def test_too_few_calls_on_a_tool_is_not_evidence_about_it(self, monkeypatch):
        from adder.core.shapes import PRIOR, SizeModel
        from adder.evaluate import doctor

        tool = next(iter(PRIOR))
        model = SizeModel(shapes={}, heads={},
                          tools={tool: (0, max(1, PRIOR[tool][1] // 14), 2)},
                          built=1.0, calls=2)
        monkeypatch.setattr("adder.core.shapes.load_model", lambda *a, **k: model)
        assert doctor.check_prior(None).ok

    def test_no_local_model_at_all_is_a_skip_not_a_pass(self, monkeypatch):
        from adder.core.shapes import SizeModel
        from adder.evaluate import doctor

        monkeypatch.setattr("adder.core.shapes.load_model",
                            lambda *a, **k: SizeModel(shapes={}, heads={}, tools={},
                                                      built=0.0, calls=0))
        assert doctor.check_prior(None).skipped


class TestChecks:
    def test_price_expiry_is_flagged_inside_the_window(self, scheduled_intro):
        from datetime import date

        c = check_prices(date(2026, 8, 15))         # Sonnet 5 intro ends 08-31
        assert c.ok is False
        assert any("2026-08-31" in d for d in c.detail)

    def test_price_expiry_is_quiet_outside_the_window(self):
        from datetime import date

        assert check_prices(date(2026, 1, 1)).ok is True

    def test_a_check_that_cannot_run_reports_skip(self):
        assert Check("x", True, "n/a", skipped=True).status == "SKIP"

    def test_status_strings(self):
        assert Check("x", True, "").status == "OK"
        assert Check("x", False, "").status == "FIX"


class TestQualityCheck:
    """The half of the thesis a cost report cannot see."""

    def _root(self, write_jsonl, *, calls=60, errors=0):
        records = []
        for i in range(calls):
            records.append({
                "type": "assistant", "sessionId": "s",
                "timestamp": f"2026-08-01T10:{i % 60:02d}:00Z",
                "message": {"id": f"m{i}", "model": "claude-opus-5",
                            "usage": {"input_tokens": 1,
                                      "cache_read_input_tokens": 5_000,
                                      "output_tokens": 50},
                            "content": [{"type": "tool_use", "id": f"u{i}",
                                         "name": "Bash", "input": {}}]}})
            block = {"type": "tool_result", "tool_use_id": f"u{i}", "content": "x"}
            if i < errors:
                block["is_error"] = True
            records.append({"type": "user", "sessionId": "s",
                            "timestamp": f"2026-08-01T10:{i % 60:02d}:30Z",
                            "message": {"content": [block]}})
        return write_jsonl(records)

    def test_a_healthy_tool_error_rate_passes(self, write_jsonl, make_sessions):
        from adder.evaluate.doctor import check_quality

        root = self._root(write_jsonl, calls=60, errors=1)
        assert check_quality(root, make_sessions(1, 20), 100.0).ok is True

    def test_a_high_tool_error_rate_fails_and_is_priced(self, write_jsonl,
                                                        make_sessions):
        from adder.evaluate.doctor import check_quality

        root = self._root(write_jsonl, calls=60, errors=30)
        c = check_quality(root, make_sessions(1, 20), 100.0)
        assert c.ok is False
        assert c.dollars > 0

    def test_too_few_calls_to_judge_does_not_fail(self, write_jsonl, make_sessions):
        """Three failures out of ten is noise, not a finding."""
        from adder.evaluate.doctor import check_quality

        root = self._root(write_jsonl, calls=10, errors=3)
        assert check_quality(root, make_sessions(1, 20), 100.0).ok is True

    def test_no_tool_calls_is_skipped_rather_than_passed(self, tmp_path,
                                                         make_sessions):
        from adder.evaluate.doctor import check_quality

        c = check_quality(tmp_path, make_sessions(1, 5), 10.0)
        assert c.skipped is True

    def test_the_other_proxies_are_reported_without_a_verdict(self, write_jsonl,
                                                              make_sessions):
        from adder.evaluate.doctor import check_quality

        root = self._root(write_jsonl, calls=60)
        c = check_quality(root, make_sessions(1, 20), 100.0)
        assert any("before/after" in d for d in c.detail)


class TestRun:
    def test_every_check_runs_on_a_synthetic_workload(self, tmp_path, make_sessions,
                                                      isolated_home):
        checks = run(tmp_path, make_sessions(3, 60))
        names = {c.name for c in checks}
        assert {"spend", "cache", "delegation", "anomalies", "horizon",
                "prices", "catalog", "quality"} <= names

    def test_findings_are_ordered_by_dollars(self, tmp_path, make_sessions,
                                             isolated_home):
        checks = run(tmp_path, make_sessions(3, 60))
        fixes = [c for c in checks if not c.ok and not c.skipped]
        assert fixes == sorted(fixes, key=lambda c: -c.dollars)

    def test_skipped_checks_sort_last(self, tmp_path, make_sessions, isolated_home):
        checks = run(tmp_path, make_sessions(2, 20))
        skipped_at = [i for i, c in enumerate(checks) if c.skipped]
        active_at = [i for i, c in enumerate(checks) if not c.skipped]
        assert not skipped_at or min(skipped_at) > max(active_at)

    def test_order_is_stable_between_runs(self, tmp_path, make_sessions,
                                          isolated_home):
        sessions = make_sessions(3, 40)
        a = [c.name for c in run(tmp_path, sessions)]
        b = [c.name for c in run(tmp_path, sessions)]
        assert a == b

    def test_a_clean_workload_has_no_actionable_findings(self, tmp_path, make_session,
                                                         isolated_home):
        """One tiny session: nothing here is worth a dollar of anybody's attention."""
        checks = run(tmp_path, {"s": make_session(3, base=1_000, growth=0)})
        material = [c for c in checks
                    if not c.ok and not c.skipped and c.dollars >= MIN_MATERIAL]
        assert not material


class TestReport:
    def test_names_every_check(self, tmp_path, make_sessions, isolated_home):
        text = report(run(tmp_path, make_sessions(2, 30)))
        assert "spend" in text and "cache" in text

    def test_says_so_when_nothing_is_wrong(self):
        text = report([Check("spend", True, "fine")])
        assert "Nothing material to fix" in text

    def test_dollars_line_up_in_one_column(self):
        text = report([Check("tools", False, "big", action="a", dollars=1234.5),
                       Check("memory", False, "small", action="b", dollars=7.0)])
        big = next(line for line in text.splitlines() if "big" in line)
        small = next(line for line in text.splitlines() if "small" in line)
        assert big.index("$1,234.50") + len("$1,234.50") == small.index("$7.00") + len("$7.00")

    def test_an_unpriced_finding_does_not_read_as_free(self):
        text = report([Check("guard", False, "not installed", action="adder auto on")])
        assert "$0.00" not in text

    def test_warns_that_levers_overlap(self, tmp_path, make_sessions, isolated_home):
        text = report(run(tmp_path, make_sessions(3, 80)))
        if "at stake" in text:
            assert "does not save the sum" in text


class TestCli:
    def _root(self, write_jsonl, n=40, read=200_000):
        return write_jsonl([
            {"type": "assistant", "sessionId": "s",
             "timestamp": f"2026-08-01T10:{i:02d}:00Z",
             "message": {"id": f"m{i}", "model": "claude-opus-5",
                         "usage": {"input_tokens": 1,
                                   "cache_read_input_tokens": read + i * 1000,
                                   "output_tokens": 400}, "content": []}}
            for i in range(n)])

    def test_json_shape(self, write_jsonl, capsys, isolated_home):
        from adder.evaluate.doctor import main

        root = self._root(write_jsonl)
        assert main([str(root), "--json"]) in (0, 1)
        d = json.loads(capsys.readouterr().out)
        assert "checks" in d and "at_stake" in d
        assert all("status" in c for c in d["checks"])

    def test_strict_returns_one_when_something_failed(self, write_jsonl, capsys,
                                                      isolated_home):
        from adder.evaluate.doctor import main

        root = self._root(write_jsonl)
        rc = main([str(root), "--strict", "--json"])
        d = json.loads(capsys.readouterr().out)
        assert rc == (1 if d["failed"] else 0)

    def test_without_strict_it_always_returns_zero(self, write_jsonl, capsys,
                                                   isolated_home):
        from adder.evaluate.doctor import main

        assert main([str(self._root(write_jsonl))]) == 0

    def test_no_sessions_exits_one(self, tmp_path, capsys, isolated_home):
        from adder.evaluate.doctor import main

        assert main([str(tmp_path)]) == 1
        assert "No sessions" in capsys.readouterr().out


class TestTheWindowReachesEveryCheck:
    """`--since` filtered the turns and not the raw scans, so all of history's
    tool results were set against one week's total."""

    def test_old_tool_calls_are_outside_a_window(self, write_jsonl):
        from datetime import date

        from adder.core.filters import Window
        from adder.core.trace import load_sessions

        def turn(day, uid):
            ts = f"2026-06-{day:02d}T12:00:00Z"
            return [
                {"type": "assistant", "sessionId": "s", "timestamp": ts, "message": {
                    "id": f"m{uid}", "model": "claude-opus-5-6",
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                    "content": [{"type": "tool_use", "id": uid, "name": "Bash",
                                 "input": {"command": "false"}}]}},
                {"type": "user", "sessionId": "s", "timestamp": ts, "message": {
                    "content": [{"type": "tool_result", "tool_use_id": uid,
                                 "is_error": True, "content": "x" * 400}]}}]

        # 60 of each: the error-rate gate needs 50 calls before it says anything.
        root = write_jsonl([r for day, name in ((1, "old"), (20, "new"))
                            for i in range(60) for r in turn(day, f"{name}{i}")])
        w = Window(since=date(2026, 6, 10))
        sessions = w.apply(load_sessions(root, use_cache=False))
        everything = doctor.check_quality(root, sessions, 1.0)
        windowed = doctor.check_quality(root, sessions, 1.0, window=w)
        assert everything.dollars == pytest.approx(2 * windowed.dollars)

    def test_unpriced_turns_are_a_finding(self):
        c = doctor.check_unpriced({"glm-9": 30, "<synthetic>": 5}, {})
        assert not c.ok and "30 of 30" in c.headline and "glm-9" in c.detail[0]
        assert doctor.check_unpriced({"<synthetic>": 5}, {}).ok
        assert "models refresh" in c.action
        # No refresh lists a model somebody runs themselves.
        own = doctor.check_unpriced({"glm-5.3-nvfp4": 30}, {}).action
        assert "adder models local glm-5.3-nvfp4 --per-hour" in own and "refresh" not in own
        both = doctor.check_unpriced({"glm-9": 1, "glm-5.3-nvfp4": 30}, {}).action
        assert both.index("models local glm-5.3") < both.index("models refresh`, or give glm-9")
        assert doctor.check_unpriced(None, {}).skipped


def test_an_unusual_turn_is_not_money_at_stake(make_session, make_turn):
    s = make_session(60)
    s.turns.append(make_turn(read=0, write=900_000, minutes=300))
    c = doctor.check_anomalies({"s": s}, s.cost)
    assert "1 unusual turn" in c.headline and c.dollars == 0.0


class TestTheWindowIsWired:
    """The checks took a window correctly while nothing tested that `main` and
    `run` hand them one."""

    WINDOWED = ("check_tools", "check_reread", "check_quality", "check_formats")

    def test_run_passes_it_to_every_raw_scan(self, monkeypatch, tmp_path, make_session,
                                             isolated_home):
        seen = {}
        for name in self.WINDOWED:
            monkeypatch.setattr(doctor, name, lambda *a, _n=name, window=None, **k: (
                seen.__setitem__(_n, window), Check(_n, True, ""))[1])
        marker = object()
        doctor.run(tmp_path, {"s": make_session(5)}, window=marker)
        assert seen == dict.fromkeys(self.WINDOWED, marker)

    def test_main_passes_the_window_and_the_windowed_tally(self, monkeypatch, write_jsonl,
                                                           isolated_home, capsys):
        def rec(day, model, uid):
            return {"type": "assistant", "sessionId": "s",
                    "timestamp": f"2026-06-{day:02d}T12:00:00Z",
                    "message": {"id": uid, "model": model,
                                "usage": {"input_tokens": 10, "output_tokens": 5}}}

        root = write_jsonl([rec(1, "nope-1", "a"), rec(20, "nope-2", "b"),
                            rec(20, "claude-opus-5-6", "c")])
        got = {}
        monkeypatch.setattr(doctor, "run", lambda *a, **k: got.update(k) or [])
        doctor.main([str(root), "--since", "2026-06-10"])
        assert got["window"].since.day == 10
        assert got["unknown"] == {"nope-2": 1}

    def test_a_history_with_no_priced_turn_is_not_a_format_problem(self, write_jsonl,
                                                                  isolated_home, capsys):
        root = write_jsonl([{"type": "assistant", "sessionId": "s", "message": {
            "id": "a", "model": "nope-1", "usage": {"input_tokens": 10}}}])
        assert doctor.main([str(root)]) == 1
        out = capsys.readouterr().out
        assert "nope-1" in out and "format" not in out


def test_a_filter_that_empties_the_window_is_not_blamed_on_prices(write_jsonl, capsys,
                                                                  isolated_home):
    def rec(uid, model):
        return {"type": "assistant", "sessionId": uid, "timestamp": "2026-12-20T10:00:00Z",
                "message": {"id": uid, "model": model, "usage": {"input_tokens": 10}}}

    root = write_jsonl([rec("a", "claude-opus-5-6"), rec("b", "nope-1")])
    assert doctor.main([str(root), "--min-turns", "20"]) == 1
    out = capsys.readouterr().out
    assert "No priced sessions" not in out and "Nothing matched" in out


class TestTheFormatMoves:
    """A new token bucket is left out of the bill without breaking anything."""

    @staticmethod
    def _log(tmp_path, **extra):
        usage = {"input_tokens": 5, "output_tokens": 7, "cache_read_input_tokens": 9,
                 "cache_creation_input_tokens": 3, "service_tier": "standard",
                 "speed": "standard", "inference_geo": "global",
                 "server_tool_use": {"web_search_requests": 2},
                 "output_tokens_details": {"thinking_tokens": 4},
                 "cache_creation": {"ephemeral_5m_input_tokens": 0,
                                    "ephemeral_1h_input_tokens": 3}, **extra}
        d = tmp_path / "-p"
        d.mkdir(exist_ok=True)
        (d / "s.jsonl").write_text(json.dumps(
            {"type": "assistant", "message": {"id": "m", "model": "claude-opus-5-6",
                                              "usage": usage}}) + "\n")
        return doctor.check_usage_fields(tmp_path)

    def test_todays_records_are_fully_read(self, tmp_path):
        got = self._log(tmp_path)
        assert got.ok and not got.skipped

    @pytest.mark.parametrize("extra,name", [
        ({"audio_tokens": 40}, "audio_tokens"),
        ({"cache_creation": {"ephemeral_24h_input_tokens": 8}},
         "cache_creation.ephemeral_24h_input_tokens"),
        ({"service_tier": "batch"}, "service_tier=batch"),
        ({"speed": "turbo"}, "speed=turbo"),
    ])
    def test_what_is_not_read_is_named(self, tmp_path, extra, name):
        got = self._log(tmp_path, **extra)
        assert not got.ok and got.detail == [f"{name} on 1 of 1 records"]

    def test_an_unused_new_field_says_nothing(self, tmp_path):
        assert self._log(tmp_path, audio_tokens=0).ok

    def test_no_claude_code_records_is_a_skip(self, tmp_path):
        assert doctor.check_usage_fields(tmp_path).skipped

    def test_a_claude_launch_reaches_the_report(self, monkeypatch):
        monkeypatch.setattr("adder.pricing.catalog.claude_drift",
                            lambda: ["claude-opus-97 ($6/$30) is newer"])
        got = doctor.check_claude_table()
        assert not got.ok and got.detail and "update adder" in got.action


def test_the_transcripts_are_read_once_and_every_check_agrees(tmp_path, monkeypatch, make_session):
    """Three checks each parsed every transcript: most of a fourteen-minute run."""
    from adder.core import scan as shared
    from adder.measure.session import quality
    from adder.measure.window import reread, tools

    text = "\n".join(f"line number {i} of the file" for i in range(400))
    recs = []
    for i in range(3):
        recs += [
            {"type": "assistant", "sessionId": "s", "message": {"id": f"m{i}", "content": [
                {"type": "tool_use", "id": f"u{i}", "name": "Read",
                 "input": {"file_path": "/a.py"}}]}},
            {"type": "user", "sessionId": "s", "message": {"content": [
                {"type": "tool_result", "tool_use_id": f"u{i}", "content": text}]}}]
    (tmp_path / "s.jsonl").write_text("\n".join(json.dumps(r) for r in recs))
    apart = [m.scan(tmp_path) for m in (tools, reread, quality)]
    together = shared.read_records(tmp_path, [m.reader() for m in (tools, reread, quality)])
    assert together == apart and together[1].admissions == 3

    calls = []
    read = shared.read_records
    monkeypatch.setattr(shared, "read_records",
                        lambda *a, **k: calls.append(1) or read(*a, **k))
    for m in (tools, reread, quality):
        monkeypatch.setattr(m, "scan", lambda *a, **k: pytest.fail("read it again"))
    doctor.run(tmp_path, {"s": make_session(5)})
    assert calls == [1]


def test_one_claude_turn_does_not_make_a_proxys_log_claude_codes(tmp_path):
    from adder.core.scan import read_records

    turn = {"type": "assistant", "sessionId": "s", "message": {"id": "m"}}
    call = {"id": "1", "model": "gpt-5", "usage": {"prompt_tokens": 1, "completion_tokens": 1}}
    (tmp_path / "proxy.jsonl").write_text("\n".join(map(json.dumps, [call] * 6 + [turn])))
    (tmp_path / "s.jsonl").write_text(json.dumps(turn))
    (tmp_path / "agent-a1.jsonl").write_text(json.dumps(turn | {"agentId": "a1"}))
    claude = read_records(tmp_path, [doctor._claude_files()])[0]
    assert {p.name for p in claude} == {"s.jsonl", "agent-a1.jsonl"}
    check = doctor.check_formats(tmp_path, {}, claude=claude)
    assert "2 claude-code" in check.headline and "1 openai-chat" in check.headline
