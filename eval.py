import argparse
import csv
import os

import torch
import yaml
from torch.utils.data import DataLoader

from main import set_seed
from model import HHDiff as Model
from runner import Runner
from utils.checkpoint import load_model
from utils.dataload import DataProcess, CascadeLoader
from utils.others import format_metrics, set_print_log


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate a saved THDiff model')
    parser.add_argument('save_path')
    parser.add_argument('--epoch', type=int, help='Checkpoint epoch; defaults to best.pt')
    args = parser.parse_args()

    with open(os.path.join(args.save_path, 'config.yaml'), encoding='utf-8') as file:
        config = yaml.safe_load(file)

    evaluation_dir = os.path.join(args.save_path, 'evaluation')
    os.makedirs(evaluation_dir, exist_ok=True)
    set_print_log(evaluation_dir, 'eval.log')
    checkpoint_name = 'best.pt' if args.epoch is None else f'epoch_{args.epoch:03d}.pt'
    checkpoint_path = os.path.join(args.save_path, 'checkpoints', checkpoint_name)
    print(f'checkpoint: {checkpoint_path}')

    use_cuda = config['args']['cuda'] and torch.cuda.is_available()
    config['device'] = torch.device('cuda' if use_cuda else 'cpu')
    set_seed(config['seed'], use_cuda)
    data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
    data = DataProcess(data_path, config['args']['data_name'], config)
    test_cascades = CascadeLoader(data.test, data.test_time, config)
    test_loader = DataLoader(test_cascades, batch_size=config['batch_size'], shuffle=False,
                             drop_last=False, num_workers=config['workers'], collate_fn=lambda x: x)

    model = Model(config).to(config['device'])
    load_model(model, checkpoint_path, config['device'])
    run = Runner(config, model)
    if args.epoch is not None:
        run.current_epoch = args.epoch
    with torch.no_grad():
        metrics = run.test_epoch(test_loader)
    print(format_metrics(metrics))

    row = {'checkpoint': checkpoint_name}
    row.update({name: f'{value:.3f}' if name in ('RMSE', 'MAE') else f'{value:.4f}'
                for name, value in metrics.items()})
    with open(os.path.join(evaluation_dir, 'result.csv'), 'a', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=list(row))
        if file.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
    print(f'results saved to: {evaluation_dir}')
