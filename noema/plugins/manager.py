"""Plugin system — extending the framework with custom kernels and agents."""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from noema.logging import get_logger
from noema.sandbox.static_check import _STDLIB_MODULES, analyze_code

if TYPE_CHECKING:
    from collections.abc import MutableMapping
    from types import ModuleType

    from noema.agents.base import BaseAgent
    from noema.kernels.base import BaseKernel

logger = get_logger(__name__)

_MODULE_PREFIX = "noema_plugin_"


def _imported_roots(source: str) -> set[str]:
    """Top-level module names the plugin source asks for."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def _allowed_plugin_imports(plugin_dir: Path, source: str) -> set[str]:
    """What a plugin may import: stdlib, the framework, and what is really there.

    Mirrors ``noema.experiments.gate._environment_import_roots``: a third-party
    root passes only when it resolves in the running interpreter, so a dependency
    nobody installed is named before the plugin executes in-process. Sibling
    files of the plugin are importable because the directory is on ``sys.path``
    while its module runs.
    """
    allowed = set(_STDLIB_MODULES) | {"noema"} | {p.stem for p in plugin_dir.glob("*.py")}
    for root in _imported_roots(source) - allowed:
        try:
            if importlib.util.find_spec(root) is not None:
                allowed.add(root)
        except (ImportError, ValueError, AttributeError):
            continue  # unresolvable stays blocked, fail closed
    return allowed


def _module_name_for(plugin_dir: Path, plugin_file: Path) -> str:
    """A per-file module identity, so two plugins can never share one cache slot."""
    digest = hashlib.sha1(str(plugin_file.resolve()).encode(), usedforsecurity=False).hexdigest()
    slug = plugin_dir.name.replace("-", "_").replace(" ", "_")[:32] or "plugin"
    return f"{_MODULE_PREFIX}{slug}_{digest[:12]}"


def _drop_plugin_modules(
    modules: MutableMapping[str, ModuleType], module_name: str, plugin_dir: Path
) -> None:
    """Forget the plugin module and every sibling it pulled in from its directory."""
    modules.pop(module_name, None)
    for name in [n for n in modules if n != module_name]:
        origin = getattr(modules[name], "__file__", None)
        if not origin:
            continue
        try:
            if Path(origin).resolve().is_relative_to(plugin_dir):
                modules.pop(name, None)
        except OSError:
            continue


class PluginMeta:
    """Plugin metadata."""

    def __init__(
        self,
        name: str,
        version: str = "0.1.0",
        author: str = "",
        description: str = "",
        dependencies: list[str] | None = None,
    ) -> None:
        self.name = name
        self.version = version
        self.author = author
        self.description = description
        self.dependencies = dependencies or []


class Plugin:
    """Base plugin class."""

    def __init__(self, meta: PluginMeta) -> None:
        self.meta = meta
        self._kernels: list[BaseKernel] = []
        self._agents: list[BaseAgent] = []
        self._hooks: dict[str, list] = {}
        self._initialized = False

    async def setup(self) -> None:
        """Initialize the plugin (override)."""
        self._initialized = True

    async def teardown(self) -> None:
        """Cleanup on unload (override)."""
        self._initialized = False

    def register_kernel(self, kernel: BaseKernel) -> None:
        self._kernels.append(kernel)

    def register_agent(self, agent: BaseAgent) -> None:
        self._agents.append(agent)

    def on(self, event: str, callback: Any) -> None:
        self._hooks.setdefault(event, []).append(callback)

    async def emit(self, event: str, data: Any) -> None:
        for cb in self._hooks.get(event, []):
            if not callable(cb):
                continue
            try:
                result = cb(data)
                if hasattr(result, "__await__"):
                    await result
            except Exception as e:  # noqa: BLE001 - one failing hook must not break the rest
                logger.warning("plugin_hook_failed", event_name=event, error=str(e))


class PluginManager:
    """
    Plugin manager.

    Manages loading, registration, and the plugin lifecycle.
    """

    def __init__(self, plugin_dirs: list[str] | None = None) -> None:
        self.plugins: dict[str, Plugin] = {}
        self._plugin_dirs = plugin_dirs or []
        self._load_paths: list[Path] = []

    async def discover(self) -> list[str]:
        """Discover plugins in the configured directories."""
        discovered = []

        for dir_path in self._plugin_dirs:
            path = Path(dir_path)
            if not path.exists():
                continue

            for plugin_file in path.glob("**/plugin.py"):
                plugin_dir = plugin_file.parent
                meta_file = plugin_dir / "plugin_meta.json"
                if meta_file.exists():
                    discovered.append(str(plugin_dir))
                    logger.info(f"Discovered plugin: {plugin_dir}")

        return discovered

    async def load_plugin(self, plugin_path: str) -> Plugin | None:
        """Load a plugin from a directory."""
        path = Path(plugin_path)
        meta_file = path / "plugin_meta.json"
        plugin_file = path / "plugin.py"

        if not plugin_file.exists():
            logger.error(f"plugin.py not found in {plugin_path}")
            return None

        # Read metadata
        import json

        meta_data = {}
        if meta_file.exists():
            meta_data = json.loads(meta_file.read_text(encoding="utf-8"))

        meta = PluginMeta(
            name=meta_data.get("name", path.name),
            version=meta_data.get("version", "0.1.0"),
            author=meta_data.get("author", ""),
            description=meta_data.get("description", ""),
            dependencies=meta_data.get("dependencies", []),
        )

        # The plugin's top-level code runs in this process, so it is parsed and
        # checked against what this environment actually provides first: a broken
        # or unresolvable plugin is refused instead of half-executed.
        source = plugin_file.read_text(encoding="utf-8")
        issues = analyze_code(source, allowed_imports=_allowed_plugin_imports(path, source))
        if issues:
            logger.error(
                "plugin_rejected",
                plugin=meta.name,
                path=str(plugin_file),
                issues=[issue.render() for issue in issues[:5]],
            )
            return None

        # Each plugin gets a module name derived from its own path. Importing
        # every plugin under the single name "plugin" meant a plugin loaded while
        # another one was still awaiting its setup() picked up that other
        # directory's cached module.
        module_name = _module_name_for(path, plugin_file)
        spec = importlib.util.spec_from_file_location(module_name, plugin_file)
        if spec is None or spec.loader is None:
            logger.error(f"cannot create an import spec for {plugin_file}")
            return None

        # The directory goes on sys.path only while this module executes, so a
        # plugin's sibling files stay importable without the path staying open.
        sys.path.insert(0, str(path))
        sys.modules[module_name] = module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
            plugin_class = getattr(module, "PluginImpl", None)
            if plugin_class and issubclass(plugin_class, Plugin):
                plugin = plugin_class(meta)
                await plugin.setup()
                self.plugins[meta.name] = plugin
                logger.info(f"Plugin loaded: {meta.name} v{meta.version}")
                return cast("Plugin | None", plugin)
            else:
                logger.error(f"PluginImpl not found or not a Plugin subclass in {plugin_path}")
        except Exception as e:
            logger.error(f"Failed to load plugin from {plugin_path}: {e}")
        finally:
            sys.path.pop(0)
            _drop_plugin_modules(sys.modules, module_name, path.resolve())

        return None

    async def load_all(self) -> int:
        """Load all discovered plugins."""
        discovered = await self.discover()
        loaded = 0
        for path in discovered:
            plugin = await self.load_plugin(path)
            if plugin:
                loaded += 1
        return loaded

    async def unload_plugin(self, name: str) -> bool:
        """Unload a plugin by name."""
        plugin = self.plugins.get(name)
        if plugin:
            await plugin.teardown()
            del self.plugins[name]
            logger.info(f"Plugin unloaded: {name}")
            return True
        return False

    def get_all_kernels(self) -> list[BaseKernel]:
        """Get all kernels contributed by plugins."""
        kernels = []
        for plugin in self.plugins.values():
            kernels.extend(plugin._kernels)
        return kernels

    def get_all_agents(self) -> list[BaseAgent]:
        """Get all agents contributed by plugins."""
        agents = []
        for plugin in self.plugins.values():
            agents.extend(plugin._agents)
        return agents

    def get_stats(self) -> dict[str, Any]:
        return {
            "total_plugins": len(self.plugins),
            "plugins": {
                name: {
                    "version": p.meta.version,
                    "author": p.meta.author,
                    "kernels": len(p._kernels),
                    "agents": len(p._agents),
                }
                for name, p in self.plugins.items()
            },
        }
