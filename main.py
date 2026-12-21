# SPDX-License-Identifier: AGPL-3.0-only
"""Start the desktop studio or its classic editor."""
import sys


def main():
    if "--classic" in sys.argv or "--notes" in sys.argv:
        from handwriting.ui.classic import run
        return run(notes="--notes" in sys.argv)

    from handwriting.ui.studio import run
    return run()


if __name__ == "__main__":
    sys.exit(main())
