from __future__ import annotations

import os
import stat
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import providers
import setup_wizard


SAMPLE_EPISODE = {
    "title": "Interview with Jane Doe",
    "podcast_title": "Example Show",
    "full_date": "2026-12-29",
    "description": "A chat about building local-first tools.",
    "guest": "Jane Doe",
    "audio_url": "https://example.com/ep1.mp3",
}


class TestProviderConfigResolution(unittest.TestCase):
    def test_backwards_compatible_gemini_env(self):
        cfg = providers.build_provider_config(env={"GEMINI_API_KEY": "test-gem-key"})
        self.assertEqual(cfg.preset, "gemini")
        self.assertTrue(cfg.is_gemini_native)
        self.assertEqual(cfg.stt_provider, "gemini")
        self.assertEqual(cfg.llm_provider, "gemini")
        self.assertEqual(cfg.stt_api_key, "test-gem-key")
        self.assertEqual(cfg.stt_model, "gemini-3.8-flash")
        providers.validate_config(cfg)

    def test_openai_preset(self):
        cfg = providers.build_provider_config(env={"OPENAI_API_KEY": "sk-test"})
        self.assertEqual(cfg.preset, "openai")
        self.assertFalse(cfg.is_gemini_native)
        self.assertEqual(cfg.stt_provider, "openai")
        self.assertEqual(cfg.stt_model, "whisper-1")
        self.assertEqual(cfg.llm_provider, "openai-compatible")
        self.assertEqual(cfg.llm_base_url, "https://api.openai.com/v1")
        self.assertEqual(cfg.llm_model, "gpt-4o-mini")
        providers.validate_config(cfg)

    def test_groq_preset(self):
        cfg = providers.build_provider_config(env={"GROQ_API_KEY": "gsk-test"})
        self.assertEqual(cfg.preset, "groq")
        self.assertEqual(cfg.stt_provider, "groq")
        self.assertEqual(cfg.stt_base_url, "https://api.groq.com/openai/v1")
        self.assertEqual(cfg.stt_model, "whisper-large-v3-turbo")
        self.assertEqual(cfg.llm_provider, "openai-compatible")
        providers.validate_config(cfg)

    def test_ollama_local_preset_requires_no_key(self):
        args = SimpleNamespace(provider="local", stt_provider=None, llm_provider=None, model="qwen2.5", base_url=None, no_summary=False)
        cfg = providers.build_provider_config(args=args, env={})
        self.assertEqual(cfg.preset, "ollama")
        self.assertEqual(cfg.stt_provider, "local-whisper")
        self.assertEqual(cfg.llm_provider, "openai-compatible")
        self.assertEqual(cfg.llm_base_url, "http://localhost:11434/v1")
        self.assertEqual(cfg.llm_model, "qwen2.5")
        providers.validate_config(cfg)

    def test_anthropic_preset_with_groq_stt(self):
        cfg = providers.build_provider_config(
            env={"AI_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": "sk-ant-test", "GROQ_API_KEY": "gsk-test"}
        )
        self.assertEqual(cfg.stt_provider, "groq")
        self.assertEqual(cfg.llm_provider, "anthropic")
        self.assertEqual(cfg.llm_api_key, "sk-ant-test")
        providers.validate_config(cfg)

    def test_no_summary_flag_disables_llm(self):
        args = SimpleNamespace(provider="ollama", stt_provider=None, llm_provider=None, model=None, base_url=None, no_summary=True)
        cfg = providers.build_provider_config(args=args, env={})
        self.assertEqual(cfg.llm_provider, "none")
        self.assertTrue(cfg.no_summary)
        providers.validate_config(cfg)

    def test_missing_gemini_key_fails_validation(self):
        cfg = providers.build_provider_config(env={})
        with self.assertRaises(ValueError):
            providers.validate_config(cfg)


class TestProviderPipelines(unittest.TestCase):
    def test_format_timestamp(self):
        self.assertEqual(providers.format_timestamp(0), "[00:00]")
        self.assertEqual(providers.format_timestamp(75.4), "[01:15]")
        self.assertEqual(providers.format_timestamp(3665), "[01:01:05]")

    @patch("providers.requests.post")
    def test_openai_compatible_two_stage_pipeline(self, mock_post):
        stt_resp = MagicMock()
        stt_resp.status_code = 200
        stt_resp.json.return_value = {
            "segments": [
                {"start": 0.0, "text": "Welcome to the show."},
                {"start": 12.5, "text": "Thanks for having me."},
            ]
        }

        llm_resp = MagicMock()
        llm_resp.status_code = 200
        llm_resp.json.return_value = {
            "choices": [
                {
                    "message": {
                        "content": "## Summary\nGreat chat.\n\n## Key Topics\n- Local tools\n\n---\n\n## Transcript\n\n**Host** [00:00]: Welcome to the show."
                    }
                }
            ]
        }
        mock_post.side_effect = [stt_resp, llm_resp]

        cfg = providers.build_provider_config(env={"OPENAI_API_KEY": "sk-test"})
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "ep.mp3"
            audio.write_bytes(b"0" * 1024)
            output = providers.process_episode(cfg, audio, SAMPLE_EPISODE, "Host")

        self.assertIn("## Summary", output)
        self.assertIn("Welcome to the show.", output)
        self.assertEqual(mock_post.call_count, 2)
        self.assertTrue(mock_post.call_args_list[0].args[0].endswith("/audio/transcriptions"))
        self.assertTrue(mock_post.call_args_list[1].args[0].endswith("/chat/completions"))

    @patch("providers.requests.post")
    def test_anthropic_stage2_formatting(self, mock_post):
        resp = MagicMock()
        resp.status_code = 200
        resp.json.return_value = {"content": [{"type": "text", "text": "## Summary\nClaude summary."}]}
        mock_post.return_value = resp

        cfg = providers.build_provider_config(env={"AI_PROVIDER": "anthropic", "ANTHROPIC_API_KEY": "sk-ant-123"})
        result = providers.format_with_anthropic(cfg, "[00:00] Hello world", SAMPLE_EPISODE, "Host")
        self.assertEqual(result, "## Summary\nClaude summary.")
        headers = mock_post.call_args.kwargs["headers"]
        self.assertEqual(headers["x-api-key"], "sk-ant-123")
        self.assertEqual(headers["anthropic-version"], "2023-06-01")

    @patch("providers.transcribe_local_whisper", return_value="[00:00] Hello local world")
    def test_raw_local_whisper_no_summary(self, _mock_whisper):
        args = SimpleNamespace(provider="local", stt_provider=None, llm_provider=None, model=None, base_url=None, no_summary=True)
        cfg = providers.build_provider_config(args=args, env={})
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "ep.mp3"
            audio.write_bytes(b"0" * 128)
            output = providers.process_episode(cfg, audio, SAMPLE_EPISODE, "Host")
        self.assertEqual(output, "## Transcript\n\n[00:00] Hello local world")


class TestSetupWizard(unittest.TestCase):
    def test_setup_wizard_writes_env_with_600_permissions(self):
        inputs = iter([
            "4",                         # 100% Local & Free
            "ollama",                    # Local LLM server
            "small",                     # Whisper model size
            "http://localhost:11434/v1", # Ollama URL
            "llama3.2",                  # Ollama model
            "/tmp/vault",                # Vault path
            "Podcasts/Transcripts",      # Rel folder
            "https://example.com/rss",   # Feed URL
            "Alex",                      # Host name
        ])
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            setup_wizard.run_setup_wizard(
                env_path=env_path,
                input_fn=lambda _prompt: next(inputs),
                secret_fn=lambda _prompt: "",
                run_connection_test=False,
            )
            self.assertTrue(env_path.exists())
            mode = stat.S_IMODE(os.stat(env_path).st_mode)
            self.assertEqual(mode, 0o600)
            parsed = setup_wizard.read_existing_env(env_path)
            self.assertEqual(parsed["AI_PROVIDER"], "ollama")
            self.assertEqual(parsed["STT_PROVIDER"], "local-whisper")
            self.assertEqual(parsed["LLM_MODEL"], "llama3.2")
            self.assertEqual(parsed["DEFAULT_HOST_NAME"], "Alex")


if __name__ == "__main__":
    unittest.main()
