"""Exercise the launcher without installing anything or loading weights."""

import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import agent


class _FakeTTY(io.StringIO):
    def isatty(self):
        return True


class LauncherTests(unittest.TestCase):
    def setUp(self):
        home = tempfile.TemporaryDirectory()
        self.addCleanup(home.cleanup)
        self.home = Path(home.name)
        splash = self.home / "splash"
        splash.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
        splash.chmod(0o755)

    def serve(self):
        return subprocess.check_output(
            [agent.ROOT / "agent", "serve", "--port", "18001"], text=True, cwd=self.home,
            stdin=subprocess.DEVNULL,
            env={"HOME": str(self.home), "PATH": f"{self.home}:/bin:/usr/bin"},
        ).splitlines()

    def test_fresh_install_uses_splash_with_persistent_cache_and_fast_defaults(self):
        args = self.serve()
        self.assertEqual(args[:3], [
            "serve", "--model", "meta-models/Muse-Glimmer-1.5-30B-GGUF:INT4-Q4_K",
        ])
        self.assertNotIn("--model-dir", args)
        self.assertNotIn("--disable-ane", args)
        self.assertNotIn("--cached-states", args)
        self.assertIn("--persistent-cache", args)
        self.assertIn("--announce-served-name", args)
        for flag, value in [
            ("--host", "127.0.0.1"), ("--served-model-name", agent.MODEL),
            ("--kv-format", "int8"), ("--verify-rows", "auto"),
            ("--weights", "original"), ("--activations", "bf16"),
            ("--idle-release", "off"),
        ]:
            self.assertEqual(args[args.index(flag) + 1], value)
        self.assertEqual(args[-2:], ["--port", "18001"])

    def test_command_link_finds_agent_in_checkout_and_keeps_project_directory(self):
        link = self.home / "local-agent"
        link.symlink_to(agent.ROOT / "agent")
        python = self.home / "python3"
        python.write_text('#!/bin/sh\npwd -P\nprintf "%s\\n" "$@"\n')
        python.chmod(0o755)
        args = subprocess.check_output(
            [link, "ask", "read two files"], cwd=self.home, text=True,
            env={"PATH": f"{self.home}:/bin:/usr/bin"},
        ).splitlines()
        self.assertEqual(args, [
            str(self.home.resolve()), str(agent.ROOT / "scripts/agent.py"),
            "run", "ask", "read two files",
        ])

    def test_local_files_with_spaces_reach_splash_together(self):
        base = self.home / "Library/Application Support/local-agent/glimmer_1_5"
        target = base / "model/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
        vision = base / "model/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"
        draft = base / "assistant"
        for path in [target, vision, draft / "config.json"]:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
        self.assertNotIn("--model-dir", self.serve())
        (draft / "model.safetensors").touch()
        args = self.serve()
        for flag, path in [("--model-dir", target), ("--mmproj", vision), ("--draft-model", draft)]:
            self.assertEqual(args[args.index(flag) + 1], str(path))

    def test_stale_record_does_not_allow_stopping_another_process(self):
        record = self.home / f"serve-{agent.PORT}.lock"
        record.write_text(json.dumps({"host": "127.0.0.1", "pid": 1234, "port": agent.PORT}))
        command = "python -m server.server --serve-record /other.json --served-model-name=glimmer_1_5"
        with patch.object(agent, "RUNTIME", self.home), patch("subprocess.run") as run:
            run.return_value.stdout = command
            self.assertIsNone(agent.running())
            run.return_value.stdout = command.replace("/other.json", str(record.with_suffix(".json")))
            self.assertEqual(agent.running(), 1234)

    def test_an_existing_server_is_reused(self):
        with patch.object(agent, "LOG", self.home / "splash.log"), patch.object(
            agent, "ready", return_value={"id": agent.MODEL}
        ), patch("subprocess.Popen") as launch:
            self.assertEqual(agent.ensure_server()["id"], agent.MODEL)
            launch.assert_not_called()

    def test_fx_version_and_help_do_not_start_splash(self):
        for args, expected in [
            (("--version",), ["--version"]),
            (("-v",), ["-v"]),
            (("--", "--help"), ["--help"]),
            (("help",), ["help"]),
        ]:
            with self.subTest(args=args):
                with patch.object(agent, "find_fx", return_value="/fake/bin/fx"), patch.object(
                    agent, "ensure_server"
                ) as launch, patch("os.execvp", side_effect=SystemExit) as execute:
                    with self.assertRaises(SystemExit):
                        agent.main("run", *args)
                    execute.assert_called_once_with("/fake/bin/fx", ["fx", *expected])
                    launch.assert_not_called()

    def test_confirm_handles_defaults_retries_decline_and_non_interactive(self):
        with patch("sys.stdin", _FakeTTY("\n")), patch("sys.stderr", io.StringIO()):
            self.assertTrue(agent.confirm("Proceed?", default=True))
        with patch("sys.stdin", _FakeTTY("maybe\nn\n")), patch("sys.stderr", io.StringIO()):
            self.assertFalse(agent.confirm("Proceed?", default=True))
        with patch("sys.stdin", io.StringIO("y\n")):
            with self.assertRaises(SystemExit):
                agent.confirm("Proceed?")

    def test_step_by_step_splash_and_fx_installs_ask_before_running(self):
        # Declining Homebrew stops before running installer.
        with patch("shutil.which", return_value=None), patch.object(
            agent, "find_brew", return_value=None
        ), patch.object(agent, "confirm", return_value=False) as ask, patch(
            "subprocess.run"
        ) as run, patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                agent.ensure_brew_tool("splash", "incoai/tap/splash", "Splash")
            ask.assert_called_once()
            run.assert_not_called()

        # Declining fx install stops before running setup.sh.
        with patch.object(agent, "find_fx", return_value=None), patch.object(
            agent, "confirm", return_value=False
        ) as ask, patch("subprocess.run") as run:
            with self.assertRaises(SystemExit):
                agent.ensure_fx()
            self.assertIn(agent.FX_INSTALL_URL, ask.call_args.args[0])
            run.assert_not_called()

        # Approving fx install invokes setup.sh and locates fx afterwards.
        with patch.object(agent, "find_fx", side_effect=[None, "/Users/test/.local/bin/fx"]), patch.object(
            agent, "confirm", return_value=True
        ), patch("subprocess.run") as run:
            run.return_value.returncode = 0
            self.assertEqual(agent.ensure_fx(), "/Users/test/.local/bin/fx")
            run.assert_called_once_with(["/bin/bash", "-c", f"curl -fsSL {agent.FX_INSTALL_URL} | bash"])

    def test_find_fx_checks_local_bin_and_fx_install_dir(self):
        fx_bin = self.home / ".local/bin/fx"
        fx_bin.parent.mkdir(parents=True)
        fx_bin.write_text("#!/bin/sh\n")
        fx_bin.chmod(0o755)
        with patch.object(Path, "home", return_value=self.home), patch(
            "shutil.which", return_value=None
        ), patch.dict(os.environ, {"PATH": "/usr/bin"}, clear=False):
            os.environ.pop("FX_INSTALL_DIR", None)
            self.assertEqual(agent.find_fx(), str(fx_bin))
            self.assertTrue(os.environ["PATH"].startswith(str(fx_bin.parent)))

    def test_setup_splash_does_not_silently_install_when_non_interactive(self):
        with patch("shutil.which", side_effect=lambda name: "/fake/brew" if name == "brew" else None), patch(
            "sys.stdin", io.StringIO("y\n")
        ), patch("subprocess.run") as run:
            with self.assertRaises(SystemExit) as ctx:
                agent.main("setup-splash")
            self.assertIn("Cannot prompt in a non-interactive terminal", str(ctx.exception))
            run.assert_not_called()

    def test_model_download_prompts_only_when_missing(self):
        with patch.object(Path, "home", return_value=self.home), patch.object(
            agent, "ready", return_value=False
        ), patch.object(agent, "running", return_value=None), patch.dict(
            os.environ, {}, clear=False
        ):
            os.environ.pop("SPLASH_DATA_DIR", None)
            with patch.object(agent, "confirm", return_value=False) as ask, patch("sys.stderr", io.StringIO()):
                with self.assertRaises(SystemExit):
                    agent.confirm_model_download()
                self.assertIn("21 GiB", ask.call_args.args[0])

            model_json = (
                self.home / "Library/Application Support/Splash/models" / agent.SPLASH_MODEL_ID / "model.json"
            )
            model_json.parent.mkdir(parents=True, exist_ok=True)
            model_json.write_text("{}")
            with patch.object(agent, "confirm") as ask:
                agent.confirm_model_download()
                ask.assert_not_called()

    def test_fx_uses_live_limits_and_prompts_only_when_config_changes(self):
        target = self.home / "dotfile.json"
        target.write_text(json.dumps({
            "provider": "gateway",
            "theme": "dark",
            "providers": {
                "other": {
                    "protocol": "openai-chat-completions",
                    "base_url": "https://example.com/v1",
                    "auth": {"type": "none"},
                }
            },
            "models": {"other": "demo"},
        }, indent=2) + "\n")
        fx_dir = self.home / "fx-home"
        fx_dir.mkdir()
        settings = fx_dir / "settings.json"
        settings.symlink_to(target)
        live_model = {
            "reasoning": {"efforts": ["low", "medium", "high", "xhigh"], "default": "xhigh"},
            "vision": True,
            "max_model_len": 1048576,
        }
        with patch.dict(os.environ, {"FX_HOME": str(fx_dir)}, clear=False):
            os.environ.pop("SPLASH_API_KEY", None)
            # Declining leaves existing settings.json untouched.
            with patch.object(agent, "confirm", return_value=False) as ask:
                with self.assertRaises(SystemExit):
                    agent.configure_fx(live_model)
                ask.assert_called_once()
            self.assertNotIn("splash", json.loads(target.read_text())["providers"])

            # Approving writes the splash connection while preserving symlink and other settings.
            with patch.object(agent, "confirm", return_value=True) as ask:
                provider = agent.configure_fx(live_model)
                ask.assert_called_once()

            # Re-running with identical live limits does not prompt again.
            with patch.object(agent, "confirm") as ask:
                self.assertEqual(agent.configure_fx(live_model), provider)
                ask.assert_not_called()

        self.assertEqual(provider, "splash")
        self.assertTrue(settings.is_symlink())
        data = json.loads(target.read_text())
        self.assertEqual(data["provider"], "gateway")
        self.assertEqual(data["theme"], "dark")
        self.assertIn("other", data["providers"])
        self.assertEqual(data["models"]["other"], "demo")
        self.assertEqual(data["models"]["splash"], agent.MODEL)

        splash = data["providers"]["splash"]
        self.assertEqual(splash["protocol"], "openai-chat-completions")
        self.assertEqual(splash["base_url"], agent.URL + "/v1")
        self.assertEqual(splash["auth"], {"type": "none"})
        self.assertEqual(splash["timeouts"], agent.FX_TIMEOUTS)
        self.assertNotIn("title_model", splash)

        meta = splash["model_metadata"][agent.MODEL]
        self.assertEqual(meta["context_window"], 1048576)
        self.assertEqual(meta["max_output_tokens"], agent.FX_RESPONSE_TOKENS)
        self.assertIs(meta["supports_tool_use"], True)
        self.assertIs(meta["supports_vision"], True)
        self.assertEqual(meta["request"], {"reasoning_effort": "medium"})
        self.assertEqual(meta["reasoning_efforts"], {
            "low": {"reasoning_effort": "low"},
            "medium": {"reasoning_effort": "medium"},
            "high": {"reasoning_effort": "high"},
            "xhigh": {"reasoning_effort": "xhigh"},
        })

    def test_fx_invalid_json_or_bad_types_are_never_overwritten(self):
        fx_dir = self.home / "fx-broken"
        fx_dir.mkdir()
        path = fx_dir / "settings.json"
        original = "{broken json"
        path.write_text(original)
        with patch.dict(os.environ, {"FX_HOME": str(fx_dir)}, clear=False):
            with self.assertRaises(ValueError):
                agent.configure_fx({"reasoning": {}, "vision": False, "max_model_len": 65536}, prompt=False)
        self.assertEqual(path.read_text(), original)

        bad_providers = '{"providers": []}'
        path.write_text(bad_providers)
        with patch.dict(os.environ, {"FX_HOME": str(fx_dir)}, clear=False):
            with self.assertRaises(SystemExit):
                agent.configure_fx({"reasoning": {}, "vision": False, "max_model_len": 65536}, prompt=False)
        self.assertEqual(path.read_text(), bad_providers)

    def test_fx_home_validation_non_default_port_and_api_key(self):
        with patch.dict(os.environ, {"FX_HOME": "relative/path"}, clear=False):
            with self.assertRaises(SystemExit):
                agent.fx_home()

        fx_dir = self.home / "fx-port"
        with patch.object(agent, "PORT", 8001), patch.object(agent, "URL", "http://127.0.0.1:8001"):
            with patch.dict(
                os.environ, {"FX_HOME": str(fx_dir), "SPLASH_API_KEY": "secret"}, clear=False
            ):
                provider = agent.configure_fx(
                    {"reasoning": {}, "vision": False, "max_model_len": 16384},
                    prompt=False,
                )
        self.assertEqual(provider, "splash-8001")
        data = json.loads((fx_dir / "settings.json").read_text())
        conn = data["providers"]["splash-8001"]
        self.assertEqual(conn["base_url"], "http://127.0.0.1:8001/v1")
        self.assertEqual(conn["auth"], {"type": "bearer", "env": "SPLASH_API_KEY"})
        meta = conn["model_metadata"][agent.MODEL]
        self.assertEqual(meta["max_output_tokens"], 16383)
        self.assertIs(meta["supports_vision"], False)
        self.assertNotIn("reasoning_efforts", meta)
        self.assertNotIn("request", meta)

    def test_offer_symlink_creates_link_or_remembers_decline(self):
        with patch.object(Path, "home", return_value=self.home), patch("sys.stdin", _FakeTTY()):
            with patch.object(agent, "confirm", return_value=False) as ask:
                agent.offer_symlink()
                ask.assert_called_once()
            self.assertFalse((self.home / ".local/bin/local-agent").exists())
            with patch.object(agent, "confirm") as ask:
                agent.offer_symlink()
                ask.assert_not_called()

            (self.home / ".cache/local-agent/skip-symlink").unlink()
            with patch.object(agent, "confirm", return_value=True), patch("sys.stderr", io.StringIO()):
                agent.offer_symlink()
            link = self.home / ".local/bin/local-agent"
            self.assertTrue(link.is_symlink())
            self.assertEqual(link.resolve(), (agent.ROOT / "agent").resolve())

            with patch.object(agent, "confirm") as ask:
                agent.offer_symlink()
                ask.assert_not_called()

    def test_run_sets_fx_env_respects_saved_permission_mode_and_forwards_args(self):
        fx_dir = self.home / "fx-run"
        fx_dir.mkdir()

        # Without saved permission_mode, defaults FX_PERMISSION_MODE to `ask`.
        with patch.object(agent, "ensure_brew_tool") as install_splash, patch.object(
            agent, "ensure_fx", return_value="/fake/bin/fx"
        ) as install_fx, patch.object(
            agent, "confirm_model_download"
        ) as confirm_dl, patch.object(
            agent, "ensure_server", return_value={"reasoning": {}, "vision": False, "max_model_len": 65536}
        ), patch.object(
            agent, "configure_fx", return_value="splash"
        ) as configure, patch.object(
            agent, "offer_symlink"
        ) as symlink, patch("os.execvp", side_effect=SystemExit) as execute, patch.dict(
            os.environ, {"FX_HOME": str(fx_dir)}, clear=False
        ):
            for var in ("FX_PROVIDER", "FX_MODEL", "FX_PERMISSION_MODE"):
                os.environ.pop(var, None)
            with self.assertRaises(SystemExit):
                agent.main("run", "ask", "read two files")
            install_splash.assert_called_once()
            install_fx.assert_called_once()
            confirm_dl.assert_called_once()
            configure.assert_called_once()
            symlink.assert_called_once()
            self.assertEqual(os.environ["FX_PROVIDER"], "splash")
            self.assertEqual(os.environ["FX_MODEL"], agent.MODEL)
            self.assertEqual(os.environ["FX_PERMISSION_MODE"], "ask")
            execute.assert_called_once_with("/fake/bin/fx", ["fx", "ask", "read two files"])

        # With saved permission_mode in settings.json, leaves FX_PERMISSION_MODE unset.
        (fx_dir / "settings.json").write_text(json.dumps({"permission_mode": "full-access"}))
        with patch.object(agent, "ensure_brew_tool"), patch.object(
            agent, "ensure_fx", return_value="/fake/bin/fx"
        ), patch.object(agent, "confirm_model_download"), patch.object(
            agent, "ensure_server", return_value={"reasoning": {}, "vision": False, "max_model_len": 65536}
        ), patch.object(agent, "configure_fx", return_value="splash"), patch.object(
            agent, "offer_symlink"
        ), patch("os.execvp", side_effect=SystemExit), patch.dict(
            os.environ, {"FX_HOME": str(fx_dir)}, clear=False
        ):
            for var in ("FX_PROVIDER", "FX_MODEL", "FX_PERMISSION_MODE"):
                os.environ.pop(var, None)
            with self.assertRaises(SystemExit):
                agent.main("run")
            self.assertNotIn("FX_PERMISSION_MODE", os.environ)
