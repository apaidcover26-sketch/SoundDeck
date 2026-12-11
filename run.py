import sys

if __name__ == "__main__":
    if len(sys.argv) in (3, 5) and sys.argv[1] == "--smoke-test":
        from sounddeck.smoke import run
        raise SystemExit(run(sys.argv[2], sys.argv[4] if len(sys.argv) == 5 and sys.argv[3] == "--asr" else None))
    from sounddeck.app import main
    raise SystemExit(main())
