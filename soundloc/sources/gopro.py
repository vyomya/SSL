"""GoPro — a helmet-mounted GoPro Hero 7 ride on a motorbike (stereo mics, GPMF gyro, 118 deg Wide lens).

The bike's own engine / exhaust / wind is present the whole time and moves with the camera, so it carries no
direction. Both tools below are built to ignore it.

  mine      EVENT MINER (soundloc.miner) with the GoPro profile: finds sound events that rise above the ride's rolling
            background and pan between the mics, checks them against residual motion in the image and head yaw
            (gyro), ranks them A/B/B2/C/R and cuts preview clips + 24-bit wavs of the shortlist.
            Several chapter files of one ride are joined.
  inspect   WINDOW LABELLER on the ride (soundloc.inspect): the VGGSound labelling, with ego-noise-suppressed IID,
            and a report explaining every window's decision.

  python -m soundloc.sources.gopro mine GX010123.MP4 GX020123.MP4 -o out/ride1
  python -m soundloc.sources.gopro mine ride.mp4 -o out/ride1 --tagger panns --yolo yolo11n.pt --require-match
  python -m soundloc.sources.gopro inspect ride.mp4 -o inspect_ride --matcher orb      # quick CPU look
"""
import argparse
import sys

from .. import inspect as window_inspect
from ..miner import __main__ as miner_cli


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["mine"]:  # the miner's own `run` CLI, defaulting to the GoPro camera profile
        return miner_cli.main(["run", "--profile", "gopro", *argv[1:]], prog="soundloc.sources.gopro mine",
                              description=__doc__)
    ap = argparse.ArgumentParser(prog="soundloc.sources.gopro", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("mine", help="event miner (see python -m soundloc.sources.gopro mine -h)")
    window_inspect.add_args(sub.add_parser("inspect", help="window labeller report on one ride"))
    window_inspect.inspect(ap.parse_args(argv))


if __name__ == "__main__":
    main()
