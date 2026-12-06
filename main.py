import csv
import os

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from arguments import parse_arguments
from model import HHDiff as Model
from runner import Runner
from utils.checkpoint import save_model
from utils.dataload import DataProcess, CascadeLoader
from utils.others import load_configs, set_save_path, format_metrics
from utils.others import set_print_log, log_results, info_check


def set_seed(seed, CUDA_MODE):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if CUDA_MODE:
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


if __name__ == '__main__':
    args = parse_arguments()
    command_args = vars(args).copy()
    config = load_configs(args.data_name)

    model_name = Model.__name__
    args.model_name = model_name
    args.save_path = set_save_path(model_name, args.data_name, TEST_MODE=args.TEST_MODE)
    set_print_log(args.save_path)
    args.save_file = os.path.join(args.save_path, f'result.txt')
    print(f"save path: {args.save_path}")

    if args.cuda and torch.cuda.is_available():
        config['device'] = torch.device('cuda')
    else:
        config['device'] = torch.device('cpu')

    set_seed(config['seed'], args.cuda)

    # all default settings and arguments are initialized.
    Data = DataProcess('data', args.data_name, config)
    args.u2idx_dict = Data.u2idx
    config['n_user'] = len(args.u2idx_dict)
    train_cascades = CascadeLoader(Data.train, Data.train_time, config)
    val_cascades = CascadeLoader(Data.valid, Data.valid_time, config)
    test_cascades = CascadeLoader(Data.test, Data.test_time, config)
    train_loader = DataLoader(train_cascades, batch_size=config['batch_size'], shuffle=True, drop_last=False,
                              num_workers=config['workers'], collate_fn=lambda x: x)
    val_loader = DataLoader(val_cascades, batch_size=config['batch_size'], shuffle=False, drop_last=False,
                            num_workers=config['workers'], collate_fn=lambda x: x)
    test_loader = DataLoader(test_cascades, batch_size=config['batch_size'], shuffle=False, drop_last=False,
                             num_workers=config['workers'], collate_fn=lambda x: x)

    edge_list = Data.load_edge_set()
    adj_list = None
    total_train, total_val, total_test = len(train_cascades), len(val_cascades), len(test_cascades)

    # data loaded
    model = Model(config).to(config['device'])
    run = Runner(config, model, edge_list=edge_list)
    saved_config = {**config, 'device': str(config['device']), 'args': command_args}
    with open(os.path.join(args.save_path, 'config.yaml'), 'w', encoding='utf-8') as file:
        yaml.safe_dump(saved_config, file, allow_unicode=True, sort_keys=False)
    checkpoint_dir = os.path.join(args.save_path, 'checkpoints')
    print(f"all preparation is complete...")

    info_check(config, args.data_name)

    print("start training process...")
    early_stopping_check = 0
    for epoch in range(config['epochs']):

        loss = run.train_epoch(train_loader)

        eval_metrics = run.test_epoch(val_loader)
        eval_metric_string = format_metrics(eval_metrics)

        metrics = run.test_epoch(test_loader)
        metric_string = format_metrics(metrics)
        print(f"evaluation [{run.current_epoch:>02d}]: \n" + eval_metric_string + "\n" + metric_string)

        updated_metrics = run.check_best_result(metrics)
        if args.save:
            save_model(model, os.path.join(checkpoint_dir, f'epoch_{run.current_epoch:03d}.pt'))
            if any(name.lower().replace('hit@', 'hits@') == args.best_metric for name in updated_metrics):
                save_model(model, os.path.join(checkpoint_dir, 'best.pt'))
        row = {'epoch': run.current_epoch}
        row.update({name: f'{value:.3f}' if name in ('RMSE', 'MAE') else f'{value:.4f}'
                    for name, value in metrics.items()})
        row['updated_metrics'] = '; '.join(updated_metrics)
        csv_mode = 'w' if run.current_epoch == 1 else 'a'
        with open(os.path.join(args.save_path, 'result.csv'), csv_mode, newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=list(row))
            if run.current_epoch == 1:
                writer.writeheader()
            writer.writerow(row)

        if updated_metrics:
            best_values = {name: result['value'] for name, result in run.best_metrics.items()}
            best_epochs = ', '.join(f"{name}: {result['epoch']}" for name, result in run.best_metrics.items())
            best_string = format_metrics(best_values) + '\nbest epochs: ' + best_epochs
            print(f"updated metrics at epoch {run.current_epoch}: {', '.join(updated_metrics)}")
            if args.save:
                log_results(args.save_file, best_string, run.current_epoch)
            early_stopping_check = 0
        else:
            early_stopping_check += 1
            if early_stopping_check >= config['patience']:
                print(f"stop training at epoch {run.current_epoch}")
                break
        run.current_epoch += 1

    print('final best results:\n' + best_string)
