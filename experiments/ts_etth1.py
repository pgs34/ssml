from experiments.ts_common import run_ts_suite


def main() -> None:
    run_ts_suite("ETTh1", "results/ts/ETTh1", epochs=100)


if __name__ == "__main__":
    main()
