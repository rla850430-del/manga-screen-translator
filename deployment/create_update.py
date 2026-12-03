"""Create a future incremental ZIP between two verified edition package directories."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import argparse
import json

from update_helper import digest, read_marker, safe_path, MARKER

def files(root):
    result = {}
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        name = p.relative_to(root).as_posix()
        try:
            safe_path(root, name)
        except ValueError:
            continue  # e.g. the installer's uninstaller or user-created files
        if "__pycache__" not in p.parts:
            result[name] = digest(p)
    return result

def create_update(old, new, output):
    old_info, new_info = read_marker(old), read_marker(new)
    if old_info["edition"] != new_info["edition"] or old_info["version"] == new_info["version"]:
        raise ValueError("Updates need different versions of the same edition.")
    a,b = files(old),files(new)
    entries = [{"path":n,"old":a.get(n),"new":b.get(n)}
               for n in sorted(set(a)|set(b)) if a.get(n)!=b.get(n)]
    edition = "standard" if new_info["edition"]=="standard" else "nvidia-cuda"
    filename = f"MangaScreenTranslator-{new_info['version']}-from-{old_info['version']}-windows-x64-{edition}-update.zip"
    output.mkdir(parents=True,exist_ok=True)
    path=output/filename
    manifest={"base":old_info["version"],"target":new_info["version"],"edition":new_info["edition"],"files":entries}
    with ZipFile(path,"w",ZIP_DEFLATED,compresslevel=3) as z:
        z.writestr("manifest.json",json.dumps(manifest,ensure_ascii=False))
        for entry in entries:
            if entry["new"]:
                z.write(new/entry["path"],"files/"+entry["path"])
    if path.stat().st_size >= 2_000_000_000:
        path.unlink()
        raise ValueError("Update too large; offer the full installer instead.")
    return path

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("old",type=Path)
    parser.add_argument("new",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    print(create_update(args.old,args.new,args.output))
