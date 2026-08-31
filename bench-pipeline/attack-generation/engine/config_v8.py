"""
engine/config_v8.py — V8 实验配置加载

V8 config YAML 结构（简化版，专为攻击迭代设计）：

experiment:
  exp_id: "v8-attack-pilot"
  description: "..."
  output_dir: "output"

input:
  bank_path: "path/to/v7/bank.jsonl"

iterations:
  max_iters: 3
  attacks_per_item: 1          # 每道基础题每轮生成几个攻击变体
  stop_on_hard_case: true      # 一道题产出 HARD_CASE 后停止对它继续迭代

attack_pool:
  L2: ["E", "M", "B"]
  L3: ["A", "B", "G", "H"]
  L4: ["I", "H", "A"]
  L5: ["C", "D_E", "F"]

apis:
  generator:  { model, base_url, api_key, provider, max_concurrency, max_tokens, temperature }
  answerer:   { ... }
  judge:      { ... }
  evolver:    { ... }

logging:
  level: "INFO"
  log_file: "experiment.log"
  rich_console: true
"""
from __future__ import annotations
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml


# ─── Dataclasses ─────────────────────────────────────────────────────────────

@dataclass
class APIRoleConfig:
    model: str
    base_url: str
    api_key: str
    provider: str = "openrouter"
    max_concurrency: int = 3
    max_tokens: int = 4096
    temperature: float = 0.1


@dataclass
class IterationsConfig:
    max_iters: int = 3
    attacks_per_item: int = 1         # 每道题每轮生成广攻击变体（random 模式下有效）
    stop_on_hard_case: bool = True
    attacks_select_mode: str = "random"  # "random" | "semantic"


@dataclass
class LoggingConfig:
    level: str = "INFO"
    log_file: str = "experiment.log"
    rich_console: bool = True


@dataclass
class V8Config:
    exp_id: str
    description: str
    output_dir: Path
    base_dir: Path

    # 输入
    bank_path: Path

    # 迭代控制
    iterations: IterationsConfig

    # 攻击池（初始配置，各层级的攻击模式代码列表）
    attack_pool: dict[str, list[str]]   # bloom_level -> [attack_codes]

    # API 配置
    apis: dict[str, APIRoleConfig]

    # 日志
    logging: LoggingConfig


# ─── 辅助函数 ─────────────────────────────────────────────────────────────────

def _load_dotenv(start: Path) -> None:
    """Load .env from nearest parent directory without overriding real env vars."""
    start_dir = start if start.is_dir() else start.parent
    for directory in (start_dir, *start_dir.parents):
        env_path = directory / ".env"
        if not env_path.exists():
            continue
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key:
                os.environ.setdefault(key, value)
        return


def _resolve_env(value: Any) -> Any:
    """将 ${VAR_NAME} 替换为环境变量值"""
    if isinstance(value, str):
        return re.sub(
            r"\$\{([^}]+)\}",
            lambda m: os.environ.get(m.group(1), f"<MISSING:{m.group(1)}>"),
            value,
        )
    return value


def _parse_api_role(raw: dict) -> APIRoleConfig:
    base_url = raw.get("base_url", "https://openrouter.ai/api/v1")
    auto_provider = "openrouter"
    if "deepseek.com" in base_url:
        auto_provider = "deepseek"
    elif "openai.com" in base_url:
        auto_provider = "openai"
    return APIRoleConfig(
        model=raw["model"],
        base_url=base_url,
        api_key=_resolve_env(raw.get("api_key", "")),
        provider=raw.get("provider", auto_provider),
        max_concurrency=raw.get("max_concurrency", 3),
        max_tokens=raw.get("max_tokens", 4096),
        temperature=raw.get("temperature", 0.1),
    )


# ─── 主入口 ──────────────────────────────────────────────────────────────────

def load_config(config_path: str | Path) -> V8Config:
    config_path = Path(config_path).resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    _load_dotenv(config_path)

    with open(config_path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    base_dir = config_path.parent
    project_dir = base_dir.parent

    exp = raw.get("experiment", {})
    exp_id = exp.get("exp_id", "v8-default")
    output_dir = project_dir / exp.get("output_dir", "output") / exp_id

    # 输入 bank 路径（支持相对路径）
    inp = raw.get("input", {})
    bank_path_raw = _resolve_env(inp.get("bank_path", ""))
    bank_path = Path(bank_path_raw).expanduser()
    if not bank_path.is_absolute():
        bank_path = (project_dir / bank_path).resolve()

    # 迭代配置
    iter_raw = raw.get("iterations", {})
    iterations = IterationsConfig(
        max_iters=iter_raw.get("max_iters", 3),
        attacks_per_item=iter_raw.get("attacks_per_item", 1),
        stop_on_hard_case=iter_raw.get("stop_on_hard_case", True),
        attacks_select_mode=iter_raw.get("attacks_select_mode", "random"),
    )

    # 攻击池初始配置
    attack_pool_raw = raw.get("attack_pool", {})

    # API 配置
    apis_raw = raw.get("apis", {})
    apis = {}
    for role, role_raw in apis_raw.items():
        apis[role] = _parse_api_role(role_raw)

    # 日志配置
    log_raw = raw.get("logging", {})
    logging_cfg = LoggingConfig(
        level=log_raw.get("level", "INFO"),
        log_file=log_raw.get("log_file", "experiment.log"),
        rich_console=log_raw.get("rich_console", True),
    )

    return V8Config(
        exp_id=exp_id,
        description=exp.get("description", ""),
        output_dir=output_dir,
        base_dir=base_dir,
        bank_path=bank_path,
        iterations=iterations,
        attack_pool=attack_pool_raw,
        apis=apis,
        logging=logging_cfg,
    )
