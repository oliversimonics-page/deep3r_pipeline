"""Task runner (the Windows-friendly stand-in for the planned Makefile).

  python tasks.py test  [c00|c01|...|all]     run the unit tests of a component
  python tasks.py gate  <cNN>                 run the tests and write a report (evidence for the acceptance gate)
  python tasks.py regress                     re-run the tests of every component that has tests
  python tasks.py manifest build <dir> <out.yaml>
  python tasks.py manifest verify <dir> <manifest.yaml>
"""

import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from d3p.common import manifest as mf  # noqa: E402
from d3p.common.config import load_config  # noqa: E402
from d3p.common.reporting import write_report  # noqa: E402


def test_dirs(which):
    base = ROOT / "tests"
    dirs = sorted(p for p in base.iterdir() if p.is_dir() and p.name[0] == "c" and p.name[1:3].isdigit())
    if which in (None, "all"):
        return dirs
    sel = [d for d in dirs if d.name.startswith(which.lower())]
    if not sel:
        raise SystemExit(f"no tests for {which}")
    return sel


def run_pytest(dirs, xml):
    cmd = [sys.executable, "-m", "pytest", *[str(d) for d in dirs], "-q", "-p", "no:cacheprovider", f"--junitxml={xml}"]
    rc = subprocess.run(cmd, cwd=ROOT).returncode
    suite = ET.parse(xml).getroot()
    suite = suite if suite.tag == "testsuite" else suite[0]
    return rc, {k: int(suite.attrib.get(k, 0)) for k in ("tests", "failures", "errors", "skipped")}


def main(argv):
    cmd = argv[1] if len(argv) > 1 else "test"
    tmp = ROOT / "reports" / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    xml = tmp / "junit.xml"
    if cmd == "test":
        rc, _ = run_pytest(test_dirs(argv[2] if len(argv) > 2 else "all"), xml)
        return rc
    if cmd == "regress":
        rc, c = run_pytest(test_dirs("all"), xml)
        print("regress:", c)
        return rc
    if cmd == "gate":
        comp = argv[2]
        rc, counts = run_pytest(test_dirs(comp), xml)
        cfg = load_config(ROOT / "configs" / "pipeline.yaml")
        res = dict(counts, passed=counts["tests"] - counts["failures"] - counts["errors"] - counts["skipped"], gate_unit_tests="PASS" if rc == 0 else "FAIL")
        jp, mp = write_report(comp, res, cfg, ROOT, ROOT / "reports")
        print("report:", jp.name)
        return rc
    if cmd == "manifest":
        sub = argv[2]
        if sub == "build":
            m = mf.build_manifest(argv[3])
            mf.write_manifest(m, argv[4])
            print(f"{len(m['files'])} files")
            return 0
        if sub == "verify":
            problems = mf.verify_manifest(mf.read_manifest(argv[4]), argv[3])
            print("\n".join(problems) or "manifest OK")
            return 1 if problems else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
