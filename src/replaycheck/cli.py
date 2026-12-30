import argparse
import json
import sys
from .core import inspect_checkpoint


def main():
    p = argparse.ArgumentParser(
        description="Use --sync for batch replay validation. Without it, inspect V3 single-episode metadata."
    )
    p.add_argument("checkpoint")
    p.add_argument(
        "--sync",
        action="store_true",
        help="Reconstruct and check native NEXT_STEP lanes (no trainer schema check)",
    )
    a = p.parse_args()
    from .sync import verify_sync

    try:
        print(
            json.dumps(
                (verify_sync if a.sync else inspect_checkpoint)(a.checkpoint), indent=2
            )
        )
    except (ValueError, OSError, KeyError, TypeError) as err:
        print(str(err), file=sys.stderr)
        return 2
    return 0
