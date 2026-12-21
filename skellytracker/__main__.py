from __future__ import annotations

import argparse
import sys

from skellytracker.core.detectors.keypoint_detectors.aruco.run_demo import build_aruco_demo
from skellytracker.core.detectors.keypoint_detectors.charuco.run_demo import build_charuco_demo
from skellytracker.core.detectors.keypoint_detectors.dlc.run_demo import build_dlc_demo
from skellytracker.core.detectors.keypoint_detectors.mediapipe.run_demo import build_mediapipe_demo
from skellytracker.core.detectors.keypoint_detectors.rtmpose.run_demo import build_rtmpose_demo

_BUILDERS = {
    "mediapipe": build_mediapipe_demo,
    "rtmpose": build_rtmpose_demo,
    "aruco": build_aruco_demo,
    "charuco": build_charuco_demo,
    "dlc": build_dlc_demo,
}


def cli_main() -> None:
    if sys.argv[1:2] and sys.argv[1] in ("detectors", "describe"):
        from skellytracker.core.detectors.cli import main

        sys.exit(main(sys.argv[1:]))
    if sys.argv[1:2] and sys.argv[1] in ("run", "validate", "nodes"):
        from skellytracker.core.pipelines.cli import main

        sys.exit(main(sys.argv[1:]))
    parser = argparse.ArgumentParser(
        description="skellytracker live demo",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "examples:\n"
            "  skellytracker\n"
            "  skellytracker --tracker rtmpose\n"
            "  skellytracker --tracker aruco --camera 1\n"
            "  skellytracker detectors\n"
            "  skellytracker describe <key>\n"
            "  skellytracker --pipeline mediapipe-holistic-tasks@skellytracker\n"
            "  skellytracker run --pipeline <key> --coco <annotations.json> --images <dir> --out <dir>\n"
            "  skellytracker validate <pipeline file or key>\n"
            "  skellytracker nodes\n"
            "\n"
            "for tracker-specific options (model, provider, etc.) use the tracker's module directly:\n"
            "  python -m skellytracker.core.detectors.keypoint_detectors.rtmpose.run_demo --help"
        ),
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="list available trackers and exit",
    )
    parser.add_argument(
        "--tracker",
        choices=list(_BUILDERS),
        default="mediapipe",
        help="tracker to run (default: mediapipe)",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="camera index (default: 0)",
    )
    parser.add_argument(
        "--rotate",
        type=int,
        choices=[0, 90, 180, 270],
        default=0,
        help="rotate incoming frames clockwise by this many degrees before tracking (default: 0)",
    )
    parser.add_argument("--sidecar", help="Converted DLC model YAML (required for --tracker dlc)")
    parser.add_argument("--provider", choices=("cpu", "cuda"), default=None, help="DLC FP32 provider (default: cpu); use other trackers' modules for their provider options")
    parser.add_argument(
        "--pipeline",
        default=None,
        metavar="KEY_OR_FILE",
        help="run this pipeline on the camera, in place of --tracker: a key of the pipeline catalog or a pipeline file",
    )
    parser.add_argument("--ep", default=None, help="with --pipeline: a key of the EP catalog (default: the recommended EP)")
    parser.add_argument("--ep-option", action="append", metavar="NAME=VALUE", help="with --pipeline: one EP option; repeatable")
    parser.add_argument("--device", action="append", metavar="KEY", help="with --pipeline: one GPU key; repeatable")
    parser.add_argument("--cpu-threads", type=int, default=None, metavar="N", help="with --pipeline: the threads of each session on the CPU EP")
    args = parser.parse_args()

    if args.list:
        for name in _BUILDERS:
            print(name)
        return

    if args.pipeline is not None:
        from skellytracker.core.pipelines.cli import demo_main

        sys.exit(demo_main(args.pipeline, camera=args.camera, rotation=args.rotate, ep=args.ep, ep_option=args.ep_option, device=args.device,
                           cpu_threads=args.cpu_threads))
    if args.ep is not None or args.ep_option or args.device or args.cpu_threads is not None:
        parser.error("--ep, --ep-option, --device and --cpu-threads need --pipeline")

    if args.tracker == "dlc":
        if not args.sidecar:
            parser.error("--tracker dlc requires --sidecar; use the dlc.run_demo module for video and confidence options")
        demo = build_dlc_demo(args.sidecar, provider=args.provider or "cpu")
    else:
        if args.sidecar or args.provider:
            parser.error("--sidecar and --provider apply to --tracker dlc; use other trackers' modules for model options")
        demo = _BUILDERS[args.tracker]()
    demo.run_webcam(camera_index=args.camera, rotation=args.rotate)


if __name__ == "__main__":
    cli_main()
