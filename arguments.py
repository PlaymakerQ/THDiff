import argparse


def parse_arguments():
    parser = argparse.ArgumentParser(description="THDiff")

    parser.add_argument('--data_name', default='a')
    parser.add_argument('--TEST_MODE', default=False)
    parser.add_argument('--cuda', type=bool, default=True)
    parser.add_argument('--save', type=bool, default=True)
    parser.add_argument('--best_metric', default='hits@01', type=str.lower,
                        choices=[f'{name}@{k:02d}' for name in ('hits') for k in (1, 2, 3, 5, 10, 20)]
                                + ['mrr', 'rmse', 'mae'])

    args = parser.parse_args()

    return args
