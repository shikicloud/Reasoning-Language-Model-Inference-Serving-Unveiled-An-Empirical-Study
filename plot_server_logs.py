#!/usr/bin/env python3
import re
import os
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams.update({
    'font.size': 40,
    'axes.titlesize': 48,
    'axes.labelsize': 44,
    'xtick.labelsize': 38,
    'ytick.labelsize': 38,
    'legend.fontsize': 40
})

# paths to server logs (32B and 7B sets)
LOGS_32 = {
    'Math-R1': '/data/zefan/projects/BurstGPT/example/outputs/Math-R1-32B/server.txt',
    'Math-Qwen': '/data/zefan/projects/BurstGPT/example/outputs/Math-Qwen-32B/server.txt',
    'Sharegpt-R1': '/data/zefan/projects/BurstGPT/example/outputs/Sharegpt-R1-32B/server.txt',
    'Sharegpt-Qwen': '/data/zefan/projects/BurstGPT/example/outputs/Sharegpt-Qwen-32B/server.txt',
}

LOGS_7 = {
    'Math-R1': '/data/zefan/projects/BurstGPT/example/outputs/Math-R1-7B/server.txt',
    'Math-Qwen': '/data/zefan/projects/BurstGPT/example/outputs/Math-Qwen-7B/server.txt',
    'Sharegpt-R1': '/data/zefan/projects/BurstGPT/example/outputs/Sharegpt-R1-7B/server.txt',
    'Sharegpt-Qwen': '/data/zefan/projects/BurstGPT/example/outputs/Sharegpt-Qwen-7B/server.txt',
}

RUN_RE = re.compile(r"Running:\s*(\d+)\s*req")
KV_RE = re.compile(r"GPU KV cache usage:\s*([0-9]*\.?[0-9]+)%")


def parse_log(path):
    running = []
    kv = []
    if not os.path.exists(path):
        print(f"WARN: log not found: {path}")
        return running, kv
    with open(path, 'r', errors='ignore') as f:
        for line in f:
            # prefer lines that contain "loggers.py:123" but general match is fine
            mrun = RUN_RE.search(line)
            mkv = KV_RE.search(line)
            # Some lines include both in same line; handle both
            if mrun:
                try:
                    running.append(int(mrun.group(1)))
                except:
                    running.append(None)
            if mkv:
                try:
                    kv.append(float(mkv.group(1)))
                except:
                    kv.append(None)
    return running, kv


def make_running_plot(data_map, out_path):
    # data_map: keys: Math-R1, Math-Qwen, Sharegpt-R1, Sharegpt-Qwen
    # choose an available style: prefer seaborn-whitegrid, then seaborn, then classic
    preferred = 'seaborn-whitegrid'
    if preferred in plt.style.available:
        plt.style.use(preferred)
    elif 'seaborn' in plt.style.available:
        plt.style.use('seaborn')
    else:
        plt.style.use('classic')
    fig, axes = plt.subplots(1, 2, figsize=(22, 6))

    # left: Math pair
    ax = axes[0]
    x1 = list(range(len(data_map['Math-R1'][0])))
    x2 = list(range(len(data_map['Math-Qwen'][0])))
    ax.plot(x1, data_map['Math-R1'][0], label='DeepSeek-R1-Distill-Qwen-32B', color='#1f77b4')
    ax.plot(x2, data_map['Math-Qwen'][0], label='Qwen2.5-32B', color='#ff7f0e')
    ax.set_title('Running Requests Over Time', fontsize=18)
    ax.set_xlabel('Time (Log Entry Index)', fontsize=20)
    ax.set_ylabel('Running Requests', fontsize=20)
    ax.tick_params(axis='both', which='major', labelsize=18)
    ax.legend(fontsize=14)

    # right: ShareGPT pair
    ax = axes[1]
    x3 = list(range(len(data_map['Sharegpt-R1'][0])))
    x4 = list(range(len(data_map['Sharegpt-Qwen'][0])))
    ax.plot(x3, data_map['Sharegpt-R1'][0], label='DeepSeek-R1-Distill-Qwen-32B', color='#1f77b4')
    ax.plot(x4, data_map['Sharegpt-Qwen'][0], label='Qwen2.5-32B', color='#ff7f0e')
    ax.set_title('Running Requests Over Time', fontsize=18)
    ax.set_xlabel('Time (Log Entry Index)', fontsize=20)
    ax.set_ylabel('Running Requests', fontsize=20)
    ax.tick_params(axis='both', which='major', labelsize=18)
    ax.legend(fontsize=14)

    plt.tight_layout()
    fig.savefig(out_path, format='pdf')
    print(f"Saved running requests plot to {out_path}")


def make_kv_plots(data_map, out_path):
    # choose an available style: prefer seaborn-whitegrid, then seaborn, then classic
    preferred = 'seaborn-whitegrid'
    if preferred in plt.style.available:
        plt.style.use(preferred)
    elif 'seaborn' in plt.style.available:
        plt.style.use('seaborn')
    else:
        plt.style.use('classic')
    fig, axes = plt.subplots(1, 4, figsize=(22, 4))
    keys = ['Math-R1', 'Math-Qwen', 'Sharegpt-R1', 'Sharegpt-Qwen']
    
    # Calculate global min/max for consistent axes
    all_kv = []
    max_x = 0
    for k in keys:
        kv = data_map[k][1]
        if len(kv) > 0:
            all_kv.extend(kv)
            max_x = max(max_x, len(kv))
    
    if all_kv:
        y_min = min(all_kv)
        y_max = max(all_kv)
        y_padding = (y_max - y_min) * 0.05
        y_min = max(0, y_min - y_padding)
        y_max = y_max + y_padding
    else:
        y_min, y_max = 0, 100
    
    for i, k in enumerate(keys):
        ax = axes[i]
        kv = data_map[k][1]
        x = list(range(len(kv)))
        ax.plot(x, kv, color='#1f77b4')
        ax.set_title('GPU KV Cache Usage Over Time', fontsize=18)
        ax.set_xlabel('Time (Log Entry Index)', fontsize=20)
        ax.set_ylabel('KV Cache Usage (%)', fontsize=20)
        ax.tick_params(axis='both', which='major', labelsize=18)
        
        # Set consistent axis limits
        ax.set_xlim(0, 500)
        ax.set_ylim(y_min, y_max)
        
        # Set x-axis ticks: 0, 100, 200, 300, 400, 500
        import numpy as np
        tick_positions = [0, 100, 200, 300, 400, 500]
        ax.set_xticks(tick_positions)
        ax.set_xticklabels([str(x) for x in tick_positions])
        
        # average dashed red line
        if len(kv) > 0:
            avg = sum(kv) / len(kv)
            ax.axhline(avg, color='red', linestyle='--')
            ax.text(0.98, 0.92, f"Average: {avg:.1f}%", transform=ax.transAxes,
                    ha='right', color='black', fontsize=14, bbox=dict(facecolor='white', alpha=0.6, edgecolor='none'))
    plt.tight_layout()
    fig.savefig(out_path, format='pdf')
    print(f"Saved KV cache usage plot to {out_path}")


if __name__ == '__main__':
    outdir = os.path.join(os.path.dirname(__file__), 'generated_analysis_charts')
    os.makedirs(outdir, exist_ok=True)

    # helper to parse and generate for a given logs dict and suffix
    def generate_for(logs_dict, suffix):
        data = {}
        for k, p in logs_dict.items():
            running, kv = parse_log(p)
            data[k] = (running, kv)
            print(f"Parsed {k} ({suffix}): {len(running)} running entries, {len(kv)} kv entries")

        make_running_plot(data, os.path.join(outdir, f'running_requests_{suffix}.pdf'))
        make_kv_plots(data, os.path.join(outdir, f'kv_cache_usage_{suffix}.pdf'))

    # generate for 32B and 7B sets
    generate_for(LOGS_32, '32B')
    generate_for(LOGS_7, '7B')
