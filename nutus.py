"""Nutus command-line entry point for the downloadable distribution."""
import sys

__version__ = "0.2.2rc2"


if __name__ == "__main__":
    if sys.argv[1:] == ["--version"]:
        print(f"nutus {__version__}")
    else:
        from motion import main

        main()
