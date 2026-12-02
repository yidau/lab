"""Validate model roles, resolve selectors, and keep credentials out of plans."""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import re
from urllib.parse import urlparse


ALIAS = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*\Z")
ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
RESERVED_PARAMETERS = {"model", "messages", "stream", "stream_options", "n", "tools", "functions", "audio"}


def load_env(path):
    """Read literal KEY=value entries; never source/execute a shell script."""
    path = Path(path)
    if not path.exists():
        return
    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, separator, value = line.partition("=")
        key, value = key.strip(), value.strip()
        if not separator or not ENV_NAME.fullmatch(key):
            raise ValueError(f"{path.name}:{number} 应为 KEY=value。")
        if value[:1] in {"'", '"'}:
            if len(value) < 2 or value[-1] != value[0]:
                raise ValueError(f"{path.name}:{number} 引号未闭合。")
            value = value[1:-1]
        else:
            value = re.split(r"\s+#", value, maxsplit=1)[0].rstrip()
        if not os.environ.get(key):
            os.environ[key] = value


def _no_secrets(value):
    if isinstance(value, dict):
        for key, item in value.items():
            if key.lower() in {"api_key", "authorization", "password", "secret", "access_token", "token"}:
                raise ValueError("请把密钥放在 .env 或环境变量中，配置文件只能写 api_key_env。")
            _no_secrets(item)
    elif isinstance(value, list):
        for item in value:
            _no_secrets(item)


def read_paths(path):
    """Offline reports need only output locations, never current model credentials."""
    path = Path(path).resolve()
    value = json.loads(path.read_text(encoding="utf-8"))
    paths = value.get("paths", {}) if isinstance(value, dict) else {}
    resolved = {}
    for field in ("data", "results", "reports"):
        if not isinstance(paths.get(field), str) or not paths[field]:
            raise ValueError(f"paths.{field} 必须是非空路径。")
        resolved[field] = str((path.parent / paths[field]).resolve())
    return resolved


def read_config(path):
    path = Path(path).resolve()
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or value.get("schema_version") != 1:
        raise ValueError("experiment.json 的 schema_version 必须为 1。")
    _no_secrets(value)
    json.dumps(value, allow_nan=False)
    for field in ("dataset", "providers", "inference_models", "eval_models", "paths"):
        if not isinstance(value.get(field), dict) or not value[field]:
            raise ValueError(f"配置缺少 {field} 对象。")
    value["paths"] = read_paths(path)
    for role in ("inference_models", "eval_models"):
        for alias, item in value[role].items():
            if not ALIAS.fullmatch(alias) or not isinstance(item, dict):
                raise ValueError(f"{role} 的模型别名或配置无效。")
            if item.get("provider") not in value["providers"]:
                raise ValueError(f"模型 {alias} 引用了未注册的 provider。")
            if not isinstance(item.get("model"), str) or not item["model"].strip():
                raise ValueError(f"模型 {alias} 缺少实际 API model ID。")
            if not isinstance(item.get("enabled", True), bool):
                raise ValueError(f"{alias}.enabled 必须是布尔值。")
            if role == "inference_models" and item.get("supports_audio") is not True:
                raise ValueError(f"被测模型 {alias} 必须声明 supports_audio: true，并通过语音实测。")
    routes = value.get("evaluation_routes", {})
    if not isinstance(routes, dict):
        raise ValueError("evaluation_routes 必须是对象。")
    for alias, judges in routes.items():
        if alias != "*" and alias not in value["inference_models"]:
            raise ValueError(f"路由引用了未注册的被测模型 {alias}。")
        if not isinstance(judges, list) or not judges or len(set(judges)) != len(judges):
            raise ValueError(f"{alias} 的裁判路由必须是非空且不重复的列表。")
        if judges != ["*"] and any(judge not in value["eval_models"] for judge in judges):
            raise ValueError(f"{alias} 的路由引用了未注册的裁判。")
    return value


def _select(registry, selector):
    if not selector:
        selected = [alias for alias, item in registry.items() if item.get("enabled", True)]
    elif selector == "all":
        selected = list(registry)
    else:
        selected = []
        for item in selector.split(","):
            item = item.strip()
            if item in registry:
                alias = item
            else:
                matches = [alias for alias, config in registry.items() if config["model"] == item]
                if len(matches) != 1:
                    raise ValueError(f"无法唯一匹配模型 {item!r}，请使用配置中的别名。")
                alias = matches[0]
            if alias in selected:
                raise ValueError(f"模型 {alias} 被重复选择。")
            selected.append(alias)
    if not selected:
        raise ValueError("至少选择一个被测模型和一个裁判模型。")
    return selected


def resolve_model(config, registry, alias):
    item = config[registry][alias]
    spec = copy.deepcopy(config["providers"][item["provider"]])
    spec.update({key: value for key, value in item.items() if key not in {"provider", "enabled"}})
    spec.setdefault("stream", True)
    spec.setdefault("timeout_seconds", 180)
    spec.setdefault("parameters", {})
    spec.setdefault("supports_audio", False)
    name = spec.get("api_key_env")
    if not isinstance(name, str) or not ENV_NAME.fullmatch(name):
        raise ValueError(f"{alias} 的 api_key_env 必须为环境变量名。")
    env = spec.get("base_url_env")
    if env is not None and (not isinstance(env, str) or not ENV_NAME.fullmatch(env)):
        raise ValueError(f"{alias} 的 base_url_env 无效。")
    spec["base_url"] = (os.environ.get(env, "").strip() if env else "") or spec.get("base_url", "")
    url = urlparse(spec["base_url"])
    local = url.hostname in {"localhost", "127.0.0.1", "::1"}
    if (url.scheme != "https" and not (url.scheme == "http" and local)) or not url.hostname:
        raise ValueError(f"{alias} 的 base_url 必须是 HTTPS 服务地址。")
    if url.username or url.password or url.query or url.fragment or any(char in spec["base_url"] for char in "{}"):
        raise ValueError(f"{alias} 的 base_url 不可含凭据、占位符、查询参数。")
    # Freeze the actual endpoint in the saved plan; later env changes cannot retarget a job.
    spec.pop("base_url_env", None)
    timeout = spec["timeout_seconds"]
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError(f"{alias} 的 timeout_seconds 无效。")
    if not isinstance(spec["stream"], bool):
        raise ValueError(f"{alias} 的 stream 必须为布尔值。")
    parameters = spec["parameters"]
    if not isinstance(parameters, dict) or RESERVED_PARAMETERS.intersection(parameters):
        raise ValueError(f"{alias} 的 parameters 无效或覆盖了实验保留字段。")
    if "modalities" in parameters and parameters["modalities"] != ["text"]:
        raise ValueError("实验只请求文字输出，不生成语音。")
    if registry == "inference_models" and spec["supports_audio"] is not True:
        raise ValueError(f"{alias} 不支持原生音频输入。")
    return spec


def selection(config, inference="", evaluators=""):
    targets = _select(config["inference_models"], inference)
    judges = _select(config["eval_models"], evaluators)
    routes = {}
    configured = config.get("evaluation_routes", {})
    for target in targets:
        rule = configured.get(target, configured.get("*", ["*"]))
        # A command-line evaluator selection explicitly overrides per-target routing.
        routes[target] = list(judges) if evaluators or rule == ["*"] else [j for j in judges if j in rule]
        if not routes[target]:
            raise ValueError(f"被测模型 {target} 未分配任何启用的裁判。")
    used_judges = [j for j in judges if any(j in route for route in routes.values())]
    return (
        {alias: resolve_model(config, "inference_models", alias) for alias in targets},
        {alias: resolve_model(config, "eval_models", alias) for alias in used_judges},
        routes,
    )


def require_keys(models):
    missing = sorted({spec["api_key_env"] for spec in models if not os.environ.get(spec["api_key_env"], "").strip()})
    if missing:
        raise ValueError("请先在 .env 中填写密钥：" + ", ".join(missing) + "；make init 不需要密钥。")


def model_identity(spec):
    """Credentials, labels, and network timeouts do not identify generated content."""
    return {key: value for key, value in spec.items() if key not in {"api_key_env", "timeout_seconds"}}
