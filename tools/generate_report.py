#!/usr/bin/env python3
"""
读取所有 run 的 metadata，生成汇总报告表格

用法:
    python tools/generate_report.py                    # 生成报告到 stdout
    python tools/generate_report.py -o report.csv     # 输出到 CSV 文件
    python tools/generate_report.py -o report.md      # 输出到 Markdown 文件
    python tools/generate_report.py --format json     # 输出 JSON 格式
"""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime

import yaml


def load_metadata(run_dir: Path) -> Optional[Dict[str, Any]]:
    """加载单个 run 的 metadata"""
    metadata_path = run_dir / "metadata.yaml"
    if not metadata_path.exists():
        return None
    
    with open(metadata_path, 'r') as f:
        return yaml.safe_load(f)


def find_run_dirs(results_dir: Path) -> List[Path]:
    """查找所有 run 目录"""
    run_dirs = []
    for item in results_dir.iterdir():
        if item.is_dir() and (item / "metadata.yaml").exists():
            run_dirs.append(item)
    return sorted(run_dirs)


def flatten_metadata(metadata: Dict[str, Any]) -> Dict[str, Any]:
    """将嵌套的 metadata 展平为单层字典"""
    flat = {}
    
    # 基本信息
    flat['run_id'] = metadata.get('run_id', '')
    flat['parsed_at'] = metadata.get('parsed_at', '')
    
    # 配置信息
    config = metadata.get('config', {})
    flat['name'] = config.get('name', '')
    flat['model_path'] = config.get('model_path', '')
    flat['served_name'] = config.get('served_name', '')
    
    # 并行配置
    flat['TP'] = config.get('tensor_parallel_size', 1)
    flat['DP'] = config.get('data_parallel_size', 1)
    flat['EP'] = config.get('expert_parallel_size', 1)
    flat['PP'] = config.get('pp_size', 1)
    
    # 推测解码
    flat['spec_algo'] = config.get('speculative_algorithm', '')
    flat['spec_v2'] = config.get('enable_spec_v2', False)
    flat['spec_steps'] = config.get('speculative_num_steps', 0)
    flat['spec_draft_tokens'] = config.get('speculative_num_draft_tokens', 0)
    flat['spec_eagle_topk'] = config.get('speculative_eagle_topk', 0)
    
    # 其他配置
    flat['chunked_prefill'] = config.get('chunked_prefill_size', 0)
    flat['disable_radix'] = config.get('disable_radix_cache', False)
    flat['attention_backend'] = config.get('attention_backend', '')
    flat['enable_dp_attn'] = config.get('enable_dp_attention', False)
    flat['quantization'] = config.get('quantization', '')
    flat['kv_cache_dtype'] = config.get('kv_cache_dtype', '')
    flat['moe_backend'] = config.get('moe_runner_backend', '')
    
    # Benchmark
    flat['benchmark'] = config.get('benchmark_type', '')
    
    # Server 统计
    stats = metadata.get('server_stats', {})
    flat['prefill_count'] = stats.get('prefill_count', 0)
    flat['decode_count'] = stats.get('decode_count', 0)
    
    # Prefill 统计
    prefill = stats.get('prefill', {})
    for field in ['new_token', 'cached_token', 'token_usage', 'running_req', 'queue_req']:
        field_stats = prefill.get(field, {})
        flat[f'pf_{field}_avg'] = field_stats.get('avg', '')
        flat[f'pf_{field}_max'] = field_stats.get('max', '')
        flat[f'pf_{field}_min'] = field_stats.get('min', '')
    
    # Decode 统计
    decode = stats.get('decode', {})
    for field in ['accept_len', 'accept_rate', 'gen_throughput', 'running_req', 'token_usage']:
        field_stats = decode.get(field, {})
        flat[f'dc_{field}_avg'] = field_stats.get('avg', '')
        flat[f'dc_{field}_max'] = field_stats.get('max', '')
        flat[f'dc_{field}_min'] = field_stats.get('min', '')
    
    return flat


def generate_table_data(metadata_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """生成表格数据"""
    return [flatten_metadata(m) for m in metadata_list]


def output_csv(data: List[Dict[str, Any]], output_path: Optional[str] = None):
    """输出 CSV 格式"""
    if not data:
        print("没有数据")
        return
    
    # 定义列顺序（重要的列在前）
    priority_columns = [
        'run_id', 'name', 'TP', 'DP', 'EP', 'PP',
        'spec_algo', 'spec_steps', 'spec_draft_tokens',
        'chunked_prefill', 'disable_radix', 'benchmark',
        'dc_accept_len_avg', 'dc_accept_rate_avg', 'dc_gen_throughput_avg',
        'pf_new_token_avg', 'pf_token_usage_avg',
        'prefill_count', 'decode_count',
    ]
    
    all_columns = list(data[0].keys())
    # 按优先级排序列
    columns = [c for c in priority_columns if c in all_columns]
    columns += [c for c in all_columns if c not in columns]
    
    if output_path:
        with open(output_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(data)
        print(f"✓ CSV 已保存: {output_path}")
    else:
        writer = csv.DictWriter(sys.stdout, fieldnames=columns)
        writer.writeheader()
        writer.writerows(data)


def output_markdown(data: List[Dict[str, Any]], output_path: Optional[str] = None):
    """输出 Markdown 表格格式"""
    if not data:
        print("没有数据")
        return
    
    # 选择要显示的关键列
    key_columns = [
        ('run_id', 'Run ID'),
        ('name', 'Name'),
        ('TP', 'TP'),
        ('DP', 'DP'),
        ('EP', 'EP'),
        ('spec_algo', 'Spec Algo'),
        ('chunked_prefill', 'Chunked PF'),
        ('benchmark', 'Benchmark'),
        ('dc_accept_len_avg', 'Avg Accept Len'),
        ('dc_accept_rate_avg', 'Avg Accept Rate'),
        ('dc_gen_throughput_avg', 'Avg Throughput'),
        ('prefill_count', 'Prefill #'),
        ('decode_count', 'Decode #'),
    ]
    
    lines = []
    lines.append("# SGLang Benchmark Results Summary")
    lines.append("")
    lines.append(f"Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append(f"Total runs: {len(data)}")
    lines.append("")
    
    # 表头
    header = "| " + " | ".join([name for _, name in key_columns]) + " |"
    separator = "| " + " | ".join(["---" for _ in key_columns]) + " |"
    lines.append(header)
    lines.append(separator)
    
    # 数据行
    for row in data:
        values = []
        for col, _ in key_columns:
            val = row.get(col, '')
            if isinstance(val, float):
                val = f"{val:.2f}"
            elif isinstance(val, bool):
                val = "✓" if val else ""
            values.append(str(val))
        lines.append("| " + " | ".join(values) + " |")
    
    content = "\n".join(lines)
    
    if output_path:
        with open(output_path, 'w') as f:
            f.write(content)
        print(f"✓ Markdown 已保存: {output_path}")
    else:
        print(content)


def output_json(data: List[Dict[str, Any]], output_path: Optional[str] = None):
    """输出 JSON 格式"""
    content = json.dumps(data, indent=2, ensure_ascii=False)
    
    if output_path:
        with open(output_path, 'w') as f:
            f.write(content)
        print(f"✓ JSON 已保存: {output_path}")
    else:
        print(content)


def output_summary(data: List[Dict[str, Any]]):
    """输出简洁的摘要表格到终端"""
    if not data:
        print("没有数据")
        return
    
    print("=" * 130)
    print("SGLang Benchmark Results Summary")
    print("=" * 130)
    print(f"Total runs: {len(data)}")
    print("-" * 130)
    
    # 简洁表头
    header_fmt = "{:<40} {:>4} {:>4} {:>4} {:>10} {:>8} {:>6} {:>10} {:>10} {:>8}"
    print(header_fmt.format(
        "Run ID", "TP", "DP", "EP", "Chunked", "Spec", "V2", "AcceptLen", "Throughput", "Decode#"
    ))
    print("-" * 130)
    
    for row in data:
        run_id = row.get('run_id', '')[:38]
        tp = row.get('TP', '')
        dp = row.get('DP', '')
        ep = row.get('EP', '')
        chunked = row.get('chunked_prefill', '')
        spec = row.get('spec_algo', '')[:6] if row.get('spec_algo') else ''
        spec_v2 = '✓' if row.get('spec_v2') else ''
        accept_len = row.get('dc_accept_len_avg', '')
        throughput = row.get('dc_gen_throughput_avg', '')
        decode_count = row.get('decode_count', '')
        
        # 格式化数值
        if isinstance(accept_len, float):
            accept_len = f"{accept_len:.2f}"
        if isinstance(throughput, float):
            throughput = f"{throughput:.1f}"
        
        print(header_fmt.format(
            run_id, tp, dp, ep, chunked, spec, spec_v2, accept_len, throughput, decode_count
        ))
    
    print("=" * 130)


def main():
    parser = argparse.ArgumentParser(description='生成 benchmark 汇总报告')
    parser.add_argument('--results-dir', '-d', default='results', help='results 目录路径')
    parser.add_argument('--output', '-o', help='输出文件路径（根据扩展名自动选择格式）')
    parser.add_argument('--format', '-f', choices=['csv', 'md', 'json', 'summary'], 
                        default='summary', help='输出格式')
    
    args = parser.parse_args()
    
    # 确定结果目录
    project_root = Path(__file__).parent.parent
    results_dir = project_root / args.results_dir
    
    if not results_dir.exists():
        print(f"❌ 结果目录不存在: {results_dir}")
        sys.exit(1)
    
    # 查找所有有 metadata 的 run
    run_dirs = find_run_dirs(results_dir)
    
    if not run_dirs:
        print("没有找到任何带有 metadata.yaml 的 run 目录")
        print("请先运行: python tools/parse_logs.py")
        sys.exit(0)
    
    # 加载所有 metadata
    metadata_list = []
    for run_dir in run_dirs:
        metadata = load_metadata(run_dir)
        if metadata:
            metadata_list.append(metadata)
    
    # 生成表格数据
    table_data = generate_table_data(metadata_list)
    
    # 根据输出路径或格式选择输出方式
    if args.output:
        output_path = args.output
        if output_path.endswith('.csv'):
            output_csv(table_data, output_path)
        elif output_path.endswith('.md'):
            output_markdown(table_data, output_path)
        elif output_path.endswith('.json'):
            output_json(table_data, output_path)
        else:
            # 默认 CSV
            output_csv(table_data, output_path)
    else:
        # 根据 format 参数输出
        if args.format == 'csv':
            output_csv(table_data)
        elif args.format == 'md':
            output_markdown(table_data)
        elif args.format == 'json':
            output_json(table_data)
        else:
            output_summary(table_data)


if __name__ == "__main__":
    main()

