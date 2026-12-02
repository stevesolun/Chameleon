"""Allow ``python -m chameleon`` alongside the installed console command."""

from chameleon.cli.commands import main

if __name__ == "__main__":
    raise SystemExit(main())
