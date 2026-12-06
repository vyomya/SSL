"""python -m soundloc.census report --work out/mvr
python -m soundloc.census merge mvr_full/task_* --out mvr_full/all
(recut is source-specific: python -m soundloc.sources.{multivent,youtube} recut ...)"""
import argparse

from .report import merge, report


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("report", help="summary of a census folder")
    p.add_argument("--work", required=True)
    p = sub.add_parser("merge", help="combine the work folders of parallel tasks into one")
    p.add_argument("works", nargs="+", help="task work folders, e.g. mvr_full/task_*")
    p.add_argument("--out", required=True, help="merged folder (use it for report / recut)")
    a = ap.parse_args()
    report(a.work) if a.cmd == "report" else merge(a.works, a.out)


if __name__ == "__main__":
    main()
