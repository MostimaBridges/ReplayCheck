import argparse
import json
import sys
from .core import inspect_checkpoint


def main():
    p = argparse.ArgumentParser(
        description="Inspect checkpoint metadata or verify a native V4 batch replay."
    )
    p.add_argument("checkpoint")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--sync",
        action="store_true",
        help="Reconstruct and check native NEXT_STEP lanes (no trainer schema check)",
    )
    mode.add_argument(
        "--inspect-sync",
        action="store_true",
        help="Check V4 metadata and checksums without simulation (reports runtime mismatch)",
    )
    a = p.parse_args()
    from .sync import inspect_sync_checkpoint, verify_sync
    operation = verify_sync if a.sync else inspect_sync_checkpoint if a.inspect_sync else inspect_checkpoint

    try:
        print(
            json.dumps(
                operation(a.checkpoint), indent=2
            )
        )
    except (ValueError, OSError, KeyError, TypeError) as err:
        print(str(err), file=sys.stderr)
        return 2
    return 0
