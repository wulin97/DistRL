#!/usr/bin/env python3
"""生成 MLJ 平铺投稿包或正文阅读 PDF；不运行实验，也不上传。"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1] / "aaa_latex" / "mlj_latex"
BUILD = ROOT / "build"
INPUT = re.compile(r"\\input\{([^}]+)\}")
GRAPHIC = re.compile(r"(\\includegraphics(?:\[[^\]]*\])?)\{([^}]+)\}")


def local_file(name):
    path = (ROOT / name).resolve()
    path.relative_to(ROOT.resolve())
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def flatten(path, stack=()):
    if path in stack:
        raise ValueError("循环 input: " + str(path))

    def expand(match):
        name = match.group(1)
        child = local_file(name if Path(name).suffix else name + ".tex")
        return ("\n% BEGIN " + name + "\n"
                + flatten(child, stack + (path,))
                + "\n% END " + name + "\n")

    return INPUT.sub(expand, path.read_text())


def preview():
    # 使用完整稿的附录页码，自动截取正文；保持完整稿为引用权威版本。
    aux = (BUILD / "main.aux").read_text()
    match = re.search(r"\\newlabel\{app:config\}\{\{[^}]*\}\{(\d+)\}", aux)
    if not match:
        raise ValueError("找不到附录首页；请先构建完整稿")
    last = int(match.group(1)) - 1
    tex = (r"\documentclass{article}\usepackage{pdfpages}\begin{document}"
           + r"\includepdf[pages=1-" + str(last) + r"]{main.pdf}\end{document}")
    result = subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
         "-jobname=main_text_preview", tex], cwd=BUILD,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if result.returncode:
        raise RuntimeError(result.stdout[-5000:])
    print("正文阅读版: " + str(BUILD / "main_text_preview.pdf") + " (" + str(last) + " pages)")


def export():
    source = flatten(local_file("main.tex"))
    images = {}

    def flat_graphic(match):
        path = local_file(match.group(2))
        if path.name in images and images[path.name] != path:
            raise ValueError("图文件重名: " + path.name)
        images[path.name] = path
        return match.group(1) + "{" + path.name + "}"

    source = GRAPHIC.sub(flat_graphic, source)
    copies = {path.name: path for path in [
        local_file("references.bib"), local_file("sn-jnl.cls"),
        local_file("bst/sn-mathphys-ay.bst"), local_file("build/main.pdf"),
        local_file("build/contribution_sheet.pdf"), *images.values()]}
    destination = BUILD / "submission_mlj"
    # 保留之前的目录；遇到不属于生成器的文件时停止，避免混入旧稿。
    expected = set(copies) | {"main.tex"}
    if destination.exists():
        unexpected = {p.name for p in destination.iterdir()} - expected
        if unexpected:
            raise ValueError("投稿目录存在额外文件，请先人工检查: " + str(sorted(unexpected)))
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "main.tex").write_text(source)
    for name, path in copies.items():
        shutil.copy2(path, destination / name)
    manifest = {name: hashlib.sha256((destination / name).read_bytes()).hexdigest()
                for name in sorted(expected)}
    (BUILD / "submission_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("平铺投稿包: " + str(destination) + " (" + str(len(expected)) + " files)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    preview() if args.preview else export()
