# THDiff
Code of paper THDiff: A Time-Aware Hyperbolic Prediction Model for Social Information Diffusion Prediction (IP&M, 2026)

## 1. Environment

Please check `requirements.txt` for the Python packages used in the experiment.

One can create a new Conda environment to run the code as:

```
conda create -n <ENV_NAME> python=3.9 -y
conda activate <ENV_NAME>	
pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Please replace `<ENV_NAME>` with any custom environment name.

## 2. Run

After activating the environment, the experiment code can be run directly using:

```
python main.py --data_name a  # run THDiff on Android
python main.py --data_name c  # run THDiff on Christianity
python main.py --data_name t  # run THDiff on Twitter
python main.py --data_name d  # run THDiff on Douban
```

All configurations for each dataset can be found in `.yaml` files in `configs`.

## 3. Reference

If you find our code useful for your research, please consider citing our paper :)

```latex
@article{qiao_2027_thdiff,
  title={THDiff: Joint modeling of social and temporal factors in hyperbolic space for time-aware information diffusion prediction},
  author={Qiao, Hongliang and Feng, Shanshan and Wang, Jun and Zhang, Fengyi and Li, Fan},
  journal={Information Processing \& Management},
  volume={64},
  number={2},
  pages={105182},
  year={2027},
  publisher={Elsevier}
}
```

