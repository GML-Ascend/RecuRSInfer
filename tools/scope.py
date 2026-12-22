"""Look up a repository path in the editable allocation table. No GitHub access required."""

import argparse
import re
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Area:
    key: str
    name: str
    owner: str
    paths: tuple[str, ...]


def read_table(path=ROOT / "docs/TEAM.md"):
    result = []
    for line in path.read_text(encoding="utf8").splitlines():
        if not re.match(r"^\|\s*(?:L[0-3]|CORE)-", line):
            continue
        key, label, owner, scope, _ = (v.strip() for v in line.strip("|").split("|"))
        paths = tuple(re.findall(r"`([^`]+)`", scope))
        if not paths or any(a.key == key for a in result):
            raise ValueError(f"请检查 {key} 的编号和文件范围")
        name = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", label)
        result.append(Area(key, name, owner, paths))
    if not result:
        raise ValueError("分工表中没有模块")
    return result


def covers(pattern, path):
    if pattern.endswith("/"):
        return path.startswith(pattern) or path == pattern[:-1]
    # A single star must not swallow subdirectories in another component.
    return path.count("/") == pattern.count("/") and fnmatchcase(path, pattern)


def lookup(areas, path):
    rel = PurePosixPath(str(path).replace("\\", "/"))
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"请输入仓库相对路径 {path}")
    matches = [a for a in areas if any(covers(p, str(rel)) for p in a.paths)]
    if len(matches) != 1:
        keys = ", ".join(a.key for a in matches) or "未划分"
        raise ValueError(f"{rel}  {keys}")
    return matches[0]


def repository_files():
    # Also works in an exported source archive, without Git metadata.
    for path in sorted(ROOT.iterdir()):
        if path.name == ".git":
            continue
        if path.is_file():
            yield path.name
        elif path.name in {"recursinfer", "tests", "docs", "examples", "tools", ".github"}:
            for f in sorted(path.rglob("*")):
                if f.is_file() and "__pycache__" not in f.parts and f.suffix != ".pyc":
                    yield f.relative_to(ROOT).as_posix()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*")
    parser.add_argument("--check", action="store_true", help="检查代码、测试、示例和文档的归属")
    args = parser.parse_args()
    areas = read_table()
    if not args.paths and not args.check:
        for a in areas:
            print(a.key, a.name, a.owner or "—", sep="\t")
        return
    errors = []
    if args.check:
        for area in areas:
            for pattern in area.paths:
                if "*" not in pattern and not (ROOT / pattern).exists():
                    errors.append(f"{area.key}  路径不存在 {pattern}")
    paths = list(repository_files()) if args.check else []
    for path in paths + args.paths:
        try:
            area = lookup(areas, path)
            if path in args.paths:
                print(path, area.key, area.name, area.owner or "—", sep="\t")
        except ValueError as error:
            errors.append(str(error))
    if errors:
        parser.exit(1, "\n".join(errors) + "\n")
    if args.check:
        print(f"{len(paths)} 个文件均有唯一模块，分工表共 {len(areas)} 项。")


if __name__ == "__main__":
    main()
