from experiments.ts_common import run_ts_suite


def main() -> None:
    run_ts_suite("Weather", "results/ts/Weather", epochs=100)


if __name__ == "__main__":
    main()
