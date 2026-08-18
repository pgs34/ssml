from experiments.cifar_common import run_all_image_suites


def main() -> None:
    run_all_image_suites("cifar100", "results/cifar100")


if __name__ == "__main__":
    main()
