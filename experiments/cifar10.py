from experiments.cifar_common import run_all_image_suites


def main() -> None:
    run_all_image_suites("cifar10", "results/cifar10")


if __name__ == "__main__":
    main()
