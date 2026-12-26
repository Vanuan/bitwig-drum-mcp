"""Unit tests for multi-root asset listing and cross-version dedupe.

Builds a temporary asset layout mimicking:

  - a non-package Library root (no matching subdir),
  - installed-packages/5.0 with Bitwig/Kit/*.wav (newest),
  - installed-packages/1.0 with samples/Bitwig/Kit/*.wav (legacy duplicate layout).

Verifies ``subdir`` resolution scans all roots (including legacy package layout),
``not_found`` only when absent everywhere, and duplicate factory samples keep the
newest package entry.
"""

import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SERVER_DIR = HERE.parent
if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

from bitwig_core_mcp import paths as p  # noqa: E402
from bitwig_core_mcp.paths import PathResolutionError, PathResolver  # noqa: E402

FAILURES: list[str] = []


def check(label: str, cond: bool, detail: str = "") -> None:
    if cond:
        print(f"PASS {label}" + (f" :: {detail}" if detail else ""))
    else:
        FAILURES.append(label)
        print(f"FAIL {label} :: {detail}")


def resolver() -> PathResolver:
    r = PathResolver()
    # Asset listing must not require the live Bitwig bridge.
    r._binding_for_paths = lambda: None  # type: ignore[method-assign]
    return r


def main() -> int:
    orig_asset_roots = p.asset_roots
    orig_pkg_roots = p.installed_package_roots
    try:
        with tempfile.TemporaryDirectory(prefix="bitwig-asset-test-") as td:
            tmp = Path(td)
            library = tmp / "Library"
            (library / "Templates").mkdir(parents=True)

            pkg50 = tmp / "installed-packages" / "5.0"
            kit50 = pkg50 / "Bitwig" / "Kit"
            kit50.mkdir(parents=True)
            (kit50 / "Kick.wav").write_bytes(b"RIFF-new-kick")
            (kit50 / "New.wav").write_bytes(b"RIFF-new-only")

            pkg10 = tmp / "installed-packages" / "1.0"
            kit10 = pkg10 / "samples" / "Bitwig" / "Kit"
            kit10.mkdir(parents=True)
            (kit10 / "Kick.wav").write_bytes(b"RIFF-old-kick")
            (kit10 / "Old.wav").write_bytes(b"RIFF-old-only")
            # A legacy-only subdir (exists only under 1.0/samples/Bitwig).
            old_sub = pkg10 / "samples" / "Bitwig" / "OldOnly"
            old_sub.mkdir(parents=True)
            (old_sub / "Only.wav").write_bytes(b"RIFF-old-subdir")

            # Deliberately return old package root before new one; resolver must
            # still prefer the newest package version (5.0).
            p.asset_roots = lambda: [library, pkg10, pkg50]  # type: ignore[assignment]
            p.installed_package_roots = lambda: [pkg50, pkg10]  # type: ignore[assignment]

            # ---- subdir resolution across all roots ----------------------
            res = resolver().list_audio_files(
                scope="assets",
                subdir="Bitwig/Kit",
                include_metadata=False,
                sort="name",
                limit=100,
            )
            files = {f["name"]: f for f in res["files"]}
            check(
                "subdir resolves despite first asset root lacking it",
                res["ok"] is True and "Kick.wav" in files and "Old.wav" in files,
                str(sorted(files))[:300],
            )
            check(
                "subdir matches both 5.0 direct layout and 1.0 legacy samples/ layout",
                len(res["roots"]) == 3
                and any(Path(r["path"]).name == "5.0" and r["exists"] for r in res["roots"])
                and any(Path(r["path"]).name == "1.0" and r["exists"] for r in res["roots"])
                and any(Path(r["path"]).name == "Library" and not r["exists"] for r in res["roots"]),
                str(res["roots"])[:500],
            )
            check(
                "duplicate Kick.wav keeps newest package (5.0)",
                files.get("Kick.wav", {}).get("path") == str(kit50 / "Kick.wav")
                and files.get("Kick.wav", {}).get("fileId") == "asset:Bitwig/Kit/Kick.wav",
                str(files.get("Kick.wav"))[:400],
            )
            check(
                "legacy-unique file is still returned",
                files.get("Old.wav", {}).get("path") == str(kit10 / "Old.wav"),
                str(files.get("Old.wav"))[:300],
            )

            # Legacy-only subdir must resolve too, not fail on earlier roots.
            res_old = resolver().list_audio_files(
                scope="assets",
                subdir="Bitwig/OldOnly",
                include_metadata=False,
            )
            old_names = [f["name"] for f in res_old["files"]]
            check(
                "subdir existing only in 1.0 legacy layout resolves",
                res_old["ok"] is True and old_names == ["Only.wav"],
                str(old_names),
            )

            # ---- no subdir: duplicate suppression whole assets scope ----
            res_all = resolver().list_audio_files(
                scope="assets",
                include_metadata=False,
                sort="path",
                limit=100,
            )
            all_names = [f["name"] for f in res_all["files"]]
            check(
                "whole assets listing has no duplicate Kick.wav",
                res_all.get("totalMatches") == 4 and all_names.count("Kick.wav") == 1,
                f"total={res_all.get('totalMatches')} names={sorted(all_names)}",
            )
            check(
                "duplicate Kick.wav has no legacy samples/ entry",
                all(
                    f["fileId"] != "asset:samples/Bitwig/Kit/Kick.wav"
                    for f in res_all["files"]
                )
                and sum(1 for f in res_all["files"] if f["name"] == "Kick.wav") == 1,
                str([f["fileId"] for f in res_all["files"]])[:400],
            )

            # ---- absent subdir everywhere -> not_found ------------------
            try:
                resolver().list_audio_files(
                    scope="assets", subdir="Missing/Dir", include_metadata=False
                )
            except PathResolutionError as e:
                check("missing subdir in all roots -> not_found", e.code == "not_found", str(e))
            else:
                check("missing subdir in all roots -> not_found", False, "no error raised")
    finally:
        p.asset_roots = orig_asset_roots  # type: ignore[assignment]
        p.installed_package_roots = orig_pkg_roots  # type: ignore[assignment]

    if FAILURES:
        print(f"\n{len(FAILURES)} check(s) failed: {', '.join(FAILURES)}")
        return 1
    print("\nALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
