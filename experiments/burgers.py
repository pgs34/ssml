from experiments.operator_common import run_all_operator_suites


def main() -> None:
    run_all_operator_suites("burgers", "results/burgers1d", epochs=1000)


if __name__ == "__main__":
    main()
