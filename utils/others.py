import os
import datetime
import torch
import numpy as np
import json
import sys
import yaml


def get_previous_user_mask(seq, user_size):
    assert seq.dim() == 2
    prev_shape = (seq.size(0), seq.size(1), seq.size(1))
    seqs = seq.repeat(1, 1, seq.size(1)).view(seq.size(0), seq.size(1), seq.size(1))
    previous_mask = np.tril(np.ones(prev_shape)).astype('float32')
    previous_mask = torch.from_numpy(previous_mask)
    if seq.is_cuda:
        previous_mask = previous_mask.cuda()
    masked_seq = previous_mask * seqs.data.float()
    PAD_tmp = torch.zeros(seq.size(0), seq.size(1), 1)
    if seq.is_cuda:
        PAD_tmp = PAD_tmp.cuda()
    masked_seq = torch.cat([masked_seq, PAD_tmp], dim=2)
    ans_tmp = torch.zeros(seq.size(0), seq.size(1), user_size)
    if seq.is_cuda:
        ans_tmp = ans_tmp.cuda()
    masked_seq = ans_tmp.scatter_(2, masked_seq.long(), float('-inf'))
    return masked_seq


def find_target_path(target_folder_name):
    current_path = os.path.abspath(__file__)
    while True:
        current_path, folder_name = os.path.split(current_path)
        if folder_name == target_folder_name:
            return os.path.join(current_path, folder_name)
        if not folder_name:  # 到达根目录
            raise ValueError(f"cannot find folder named {target_folder_name}")

def set_save_path(model_name="no-name", data_name='test', save_name='save', TEST_MODE=False):
    root_path = find_target_path('THDiff')
    save_root_path = os.path.join(root_path, save_name)
    if not os.path.exists(save_root_path):
        os.mkdir(save_root_path)
    save_path = os.path.join(root_path, save_name, data_name)
    if not os.path.exists(save_path):
        os.mkdir(save_path)
    # change <folder_path> to set the path for the project.
    if TEST_MODE:
        folder_name = 'TEST'
    else:
        dt = datetime.datetime.now()
        date_str, time_str = dt.strftime("%m%d_"), dt.strftime('%H%M%S_')
        folder_name = date_str + time_str + model_name
    folder_path = os.path.join(save_path, folder_name)
    if not os.path.exists(folder_path):
        os.mkdir(folder_path)

    return folder_path

class Tee:
    def __init__(self, path):
        self.terminal = sys.stdout
        self.file = open(path, 'a', encoding='utf-8', buffering=1)

    def write(self, text):
        self.terminal.write(text)
        return self.file.write(text)

    def flush(self):
        self.terminal.flush()
        self.file.flush()


def set_print_log(log_dir, log_name='train.log'):
    sys.stdout = Tee(os.path.join(log_dir, log_name))


def load_configs(data_name, configs_path='configs'):
    root_path = find_target_path('THDiff')
    config_file = os.path.join(root_path, configs_path, f"{data_name}.yaml")
    with open(config_file, 'r') as file:
        config = yaml.safe_load(file)
    return config

def info_check(config, data_name):
    print(f"base information:")
    print(f" - dataset: {data_name}")
    print(f" - device: {config['device']}")
    print(f" - seed: {config['seed']}")
    print(f" - batch size: {config['batch_size']}")
    print(f" - learning rate: {config['lr']}")
    print(f" - edge learn ratio: {config['edge_ratio']}")
    print(f"data information")
    print(f" - initial minimum length : {config['min_len']}")
    print(f" - time scale             : {config['time_scale']}")
    print(f" - is sparse?             : {config['is_sparse']}")
    print(f" - is split?              : {config['is_split']}")
    if config['is_split']:
        print(f" - split time threshold   : {config['split_time']}")
    print(f" - minimum cascade length : {config['min_cas']}")
    print(f" - maximum cascade length : {config['max_cas']}")
    print(f"model information:")
    for key in config['model'].keys():
        print(f" - {key.ljust(16)} : {config['model'][key]}")

def format_metrics(metrics, fix_len=6):
    names = " | ".join(name.ljust(fix_len) for name in metrics)
    values = " | ".join(
        f"{value:.3f}".ljust(fix_len) if name in ('RMSE', 'MAE') else f"{value:.4f}".ljust(fix_len)
        for name, value in metrics.items()
    )
    return names + "\n" + values


def log_results(save_file, metric_str, epoch):
    with open(save_file, 'a') as file:
        file.write(f"update best score in epoch {epoch}:\n")
        file.write(metric_str + "\n")


if __name__ == '__main__':
    print("done.")
