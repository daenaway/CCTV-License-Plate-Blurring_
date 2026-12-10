"""Run official YOLOv7 training/evaluation using explicit local configuration."""
import argparse
import subprocess
import sys
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['train', 'evaluate'])
    p.add_argument('--model', choices=['yolov7', 'yolov7-tiny'], default='yolov7-tiny')
    p.add_argument('--repo', type=Path, default=ROOT/'yolov7')
    p.add_argument('--data', type=Path, default=ROOT/'data/prepared/cctv.yaml')
    p.add_argument('--weights', default='', help='Empty: train from scratch; evaluation requires custom best.pt')
    p.add_argument('--device', default='cpu')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--img-size', type=int, choices=[480, 960], default=960)
    p.add_argument('--workers', type=int, default=0)
    p.add_argument('--name', default='cctv-tiny-960')
    p.add_argument('--execute', action='store_true', help='Without this flag, print the prepared command')
    a = p.parse_args()
    repo, data = a.repo.resolve(), a.data.resolve()
    if not (repo/'train.py').is_file():
        p.error('Clone YOLOv7 as described in README.md or pass --repo')
    if not data.is_file():
        p.error('Run src/dataset.py first or pass --data with a YOLOv7 YAML')
    weights = str(Path(a.weights).resolve()) if a.weights else ''
    if weights and not Path(weights).is_file():
        p.error('Weights file does not exist')
    if a.mode == 'evaluate' and not weights:
        p.error('Evaluation requires --weights pointing to custom best.pt')
    script = 'train.py' if a.mode == 'train' else 'test.py'
    command = [
        sys.executable, str(repo / script), '--data', str(data),
        '--weights', weights, '--device', a.device, '--batch-size', str(a.batch_size),
        '--name', a.name, '--project', str(ROOT / 'artifacts/runs' / a.mode),
    ]
    if a.mode == 'train':
        hyp_name = 'hyp.scratch.tiny.yaml' if a.model.endswith('tiny') else 'hyp.scratch.p5.yaml'
        hyp = yaml.safe_load((repo/'data'/hyp_name).read_text())
        hyp.update(fliplr=0.0, flipud=0.0)
        config_dir = ROOT/'artifacts/runs/configs'
        hyp_file = config_dir/(a.model+'-no-flip.yaml')
        if a.execute:
            config_dir.mkdir(parents=True, exist_ok=True)
            hyp_file.write_text(yaml.safe_dump(hyp), encoding='utf-8')
        command += [
            '--workers', str(a.workers), '--cfg', str(repo / 'cfg/training' / (a.model + '.yaml')),
            '--hyp', str(hyp_file), '--epochs', str(a.epochs),
            '--img-size', str(a.img_size), str(a.img_size),
        ]
    else:
        command += ['--img-size', str(a.img_size), '--task', 'test', '--conf-thres', '0.001', '--iou-thres', '0.65']
    print(subprocess.list2cmdline(command))
    if a.execute:
        subprocess.run(command, cwd=repo, check=True)


if __name__ == '__main__':
    main()
