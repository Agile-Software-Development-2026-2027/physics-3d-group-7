import sys

from . import main

if __name__ == "__main__":
    # when installing the app as a system app on windows we can't pass
    # the gui parameter to the cli like we do on linux
    if len(sys.argv) == 1 and sys.platform in ("win32", "darwin"):
        sys.argv.append("gui")
    main()
