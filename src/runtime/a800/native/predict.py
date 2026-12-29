#!/usr/bin/env python3
from runtime.cli import main

if __name__ == "__main__":
    import sys
    if sys.argv[1:2]==["--cold227"]:
        from runtime.cli import cold227
        raise SystemExit(cold227(sys.argv[2:]))
    raise SystemExit(main())
