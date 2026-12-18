"""Verify that a candidate recipe.py modifies ONLY the editable `build_recipe` function."""
from __future__ import annotations

import ast
from pathlib import Path

EDITABLE_FUNCTIONS = {"build_recipe"}


def protected_source(path: Path | str) -> bytes:
    source = Path(path).read_bytes()
    tree = ast.parse(source, filename=str(path))
    compile(tree, str(path), "exec", dont_inherit=True)
    lines = source.splitlines(keepends=True)
    for node in reversed(tree.body):
        if isinstance(node, ast.FunctionDef) and node.name in EDITABLE_FUNCTIONS:
            start = min([node.lineno] + [d.lineno for d in node.decorator_list])
            node.body = []
            lines[start - 1 : node.end_lineno] = [
                f"<editable {ast.dump(node)}>\n".encode("utf-8")
            ]
    return b"".join(lines)


def check_modifications(candidate_path: Path | str, reference_path: Path | str | None = None) -> bool:
    ref = Path(reference_path) if reference_path is not None else Path(__file__).with_name("recipe.py")
    try:
        candidate = protected_source(candidate_path)
    except SyntaxError:
        return False
    return candidate == protected_source(ref)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-path", type=Path, required=True)
    parser.add_argument("--reference-path", type=Path, default=None)
    args = parser.parse_args()
    ok = check_modifications(args.code_path, args.reference_path)
    print("True" if ok else "False")
    raise SystemExit(0 if ok else 1)
