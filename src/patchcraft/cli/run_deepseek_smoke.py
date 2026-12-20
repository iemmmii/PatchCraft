from __future__ import annotations

import argparse
import os
from pathlib import Path

import dotenv
import yaml

from patchcraft import (
    AttachableDockerEnvironment,
    PatchCraftAgent,
    JsonlEventSink,
    LocalFileCheckpointStore,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a DeepSeek smoke test with PatchCraftAgent.")
    parser.add_argument("--task", required=True, help="Problem statement or task description")
    parser.add_argument("--image", default="python:3.12-slim", help="Docker image to launch")
    parser.add_argument("--container-id", default=None, help="Attach to an existing Docker container instead")
    parser.add_argument("--repo-root", default=None, help="Optional host repo root for RepoMap generation")
    parser.add_argument("--run-dir", default="runs/smoke", help="Directory for events.jsonl & checkpoints")
    parser.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parents[1] / "config" / "deepseek_patchcraft.yaml"),
        help="Path to YAML config",
    )
    args = parser.parse_args()

    env_file = Path(__file__).resolve().parents[3] / ".env"
    if env_file.is_file():
        dotenv.load_dotenv(env_file, override=False)

    if not os.getenv("DEEPSEEK_API_KEY"):
        raise SystemExit(
            f"DEEPSEEK_API_KEY is empty. Please fill in your key in {env_file} before running live tests."
        )

    from minisweagent.models.litellm_model import LitellmModel

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    model_cfg = dict(cfg["model"])
    primary_model = os.getenv("PATCHCRAFT_PRIMARY_MODEL") or os.getenv("FORGE_PRIMARY_MODEL")
    if primary_model:
        model_cfg["model_name"] = primary_model
    proxy_url = os.getenv("CRAFT_LLM_PROXY_URL") or os.getenv("FORGE_LLM_PROXY_URL")
    if proxy_url:
        model_cfg.setdefault("model_kwargs", {})["api_base"] = proxy_url
    elif os.getenv("DEEPSEEK_API_BASE"):
        model_cfg.setdefault("model_kwargs", {})["api_base"] = os.getenv("DEEPSEEK_API_BASE")

    agent_cfg = dict(cfg["agent"])
    if args.repo_root:
        agent_cfg["enable_repo_map"] = True
        agent_cfg["repo_root_for_map"] = args.repo_root
    else:
        agent_cfg["enable_repo_map"] = False

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    model = LitellmModel(**model_cfg)
    env = AttachableDockerEnvironment(image=args.image, container_id=args.container_id, cwd="/workspace")
    store = LocalFileCheckpointStore(run_dir / "checkpoints")

    with JsonlEventSink(run_dir / "events.jsonl") as sink:
        agent = PatchCraftAgent(
            model=model,
            env=env,
            event_sink=sink,
            checkpoint_store=store,
            **agent_cfg,
        )
        try:
            result = agent.run(args.task)
            print("Result:", result)
            print("Metrics:", agent.metrics.model_dump())
        finally:
            env.cleanup()


if __name__ == "__main__":
    main()
