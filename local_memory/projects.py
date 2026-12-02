"""Map a working directory to the project it belongs to.

Every command uses this one function, so memories are saved and searched under the
same project path wherever inside the project an agent happens to be.
"""

import os
from pathlib import Path


def split_paths(value):
    """Split a comma-separated list of paths, dropping blanks."""
    return [item.strip() for item in (value or "").split(",") if item.strip()]


def _absolute(path):
    return Path(os.path.abspath(os.path.expanduser(str(path))))


def _real(path):
    return Path(os.path.realpath(_absolute(path)))


def _within(path, root):
    return path == root or root in path.parents


def project_for(path, projects=(), workspaces=()):
    """Return the project path for a working directory, or None if it is out of scope.

    - An explicit project contains all of its subfolders.
    - Inside a workspace, the project is the nearest folder with a `.git` entry (a
      directory, or a file for worktrees and submodules), searching up to the
      workspace root. Without one, it is the workspace's first-level folder.
    - Anything outside every project and workspace is out of scope.
    """
    target = _real(path)
    best = None
    for root, explicit in [(_real(p), True) for p in projects] + \
                          [(_real(w), False) for w in workspaces]:
        if _within(target, root) and (best is None or len(root.parts) > len(best[0].parts)):
            best = (root, explicit)
    if best is None:
        return None
    root, explicit = best
    if explicit:
        return str(root)
    for candidate in (target, *target.parents):
        if (candidate / ".git").exists():
            return str(candidate)
        if candidate == root:
            break
    if target == root:
        return str(root)
    return str(root / target.relative_to(root).parts[0])


class Scope:
    """The configured projects and workspaces, read from flags or the environment."""

    def __init__(self, projects=(), workspaces=()):
        self.projects = [str(_real(p)) for p in projects]
        self.workspaces = [str(_real(w)) for w in workspaces]

    @classmethod
    def from_env(cls, projects=(), workspaces=()):
        env_projects = split_paths(os.environ.get("MEMORY_PROJECTS", ""))
        if [p.lower() for p in env_projects] == ["auto"]:
            env_projects = []
        env_workspaces = split_paths(os.environ.get("MEMORY_WORKSPACES", ""))
        return cls(list(projects) or env_projects, list(workspaces) or env_workspaces)

    def __bool__(self):
        return bool(self.projects or self.workspaces)

    def resolve(self, path):
        """Project for a path; with nothing configured, the path itself."""
        if not self:
            return str(_real(path))
        return project_for(path, self.projects, self.workspaces)
