"""Route the optional plant edit scan without changing the prediction parser."""

import sys


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["scan-edits"]:
        from .edit_scan import main as scan

        return scan(args[1:])
    from .predict import main as predict

    if args[:1] == ["predict"]:
        return predict(args[1:])
    if args in (["--help"], ["-h"]):
        print("Additional commands: predict (optional alias), scan-edits (see scan-edits --help)")
    return predict(args)
