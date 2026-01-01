#!/usr/bin/env python3
"""
解析单个 run 的日志，生成 metadata.yaml

用法:
    python tools/parse_logs.py                    # 解析 results/ 下所有 run
    python tools/parse_logs.py --run-dir results/20260101_093645_xxx  # 解析单个 run
    python tools/parse_logs.py --force            # 强制重新生成（覆盖已有的 metadata）
"""

import argparse
import re
import sys
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime

import yaml


class LogParser:
    def __init__(self, run_dir: Path):
        self.run_dir = run_dir
        self.config_path = run_dir / "config.yaml"
        self.server_log_path = run_dir / "server.log"
        self.metadata_path = run_dir / "metadata.yaml"
        
    def parse(self) -> Dict[str, Any]:
        """解析运行目录，返回 metadata"""
        metadata = {
            'run_id': self.run_dir.name,
            'run_dir': str(self.run_dir),
            'parsed_at': datetime.now().isoformat(),
        }
        
        # 解析配置
        if self.config_path.exists():
            config_info = self._parse_config()
            metadata['config'] = config_info
        else:
            metadata['config'] = {'error': 'config.yaml not found'}
        
        # 解析 server 日志
        if self.server_log_path.exists():
            log_stats = self._parse_server_log()
            metadata['server_stats'] = log_stats
        else:
            metadata['server_stats'] = {'error': 'server.log not found'}
        
        return metadata
    
    def _parse_config(self) -> Dict[str, Any]:
        """从 config.yaml 提取重要参数"""
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        result = {}
        
        # 基本信息
        result['name'] = config.get('name', '')
        
        # 模型信息
        model_config = config.get('model', {})
        result['model_path'] = model_config.get('path', '')
        result['served_name'] = model_config.get('served_name', '')
        
        # SGLang 配置
        backend_config = config.get('backend', {})
        sglang_config = backend_config.get('sglang_config', {})
        
        # 并行配置
        result['tensor_parallel_size'] = sglang_config.get('tensor-parallel-size', 1)
        result['data_parallel_size'] = sglang_config.get('data-parallel-size', 1)
        result['expert_parallel_size'] = sglang_config.get('expert-parallel-size', 1)
        result['pp_size'] = sglang_config.get('pp-size', 1)
        
        # Attention 配置
        result['attention_backend'] = sglang_config.get('attention-backend', '')
        result['enable_dp_attention'] = sglang_config.get('enable-dp-attention', False)
        
        # 推测解码配置
        result['speculative_algorithm'] = sglang_config.get('speculative-algorithm', '')
        result['speculative_num_steps'] = sglang_config.get('speculative-num-steps', 0)
        result['speculative_num_draft_tokens'] = sglang_config.get('speculative-num-draft-tokens', 0)
        result['speculative_eagle_topk'] = sglang_config.get('speculative-eagle-topk', 0)
        
        # 其他重要配置
        result['chunked_prefill_size'] = sglang_config.get('chunked-prefill-size', 0)
        result['disable_radix_cache'] = sglang_config.get('disable-radix-cache', False)
        result['quantization'] = sglang_config.get('quantization', '')
        result['kv_cache_dtype'] = sglang_config.get('kv-cache-dtype', '')
        result['mem_fraction_static'] = sglang_config.get('mem-fraction-static', 0)
        
        # MoE 配置
        result['moe_runner_backend'] = sglang_config.get('moe-runner-backend', '')
        result['moe_dense_tp_size'] = sglang_config.get('moe-dense-tp-size', 0)
        
        # 环境变量（重要的）
        env_config = backend_config.get('environment', {})
        result['enable_spec_v2'] = env_config.get('SGLANG_ENABLE_SPEC_V2', '0') == '1'
        result['flashinfer_fp4_gemm_backend'] = env_config.get('SGLANG_FLASHINFER_FP4_GEMM_BACKEND', '')
        
        # Benchmark 配置
        benchmark_config = config.get('benchmark', {})
        result['benchmark_type'] = benchmark_config.get('type', '')
        result['benchmark_model'] = benchmark_config.get('model', '')
        
        return result
    
    def _parse_server_log(self) -> Dict[str, Any]:
        """解析 server.log 提取统计信息"""
        with open(self.server_log_path, 'r') as f:
            lines = f.readlines()
        
        prefill_stats = []
        decode_stats = []
        
        # 正则表达式
        # Prefill: [2026-01-01 09:41:00 TP0] Prefill batch, #new-seq: 1, #new-token: 4096, ...
        prefill_pattern = re.compile(
            r'Prefill batch, #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+), '
            r'token usage: ([\d.]+), #running-req: (\d+), #queue-req: (\d+)'
        )
        
        # Decode: ... Decode batch, #running-req: 16, #token: 802496, token usage: 0.22, 
        # accept len: 2.41, accept rate: 0.80, cuda graph: True, gen throughput (token/s): 121.12, #queue-req: 0,
        decode_pattern = re.compile(
            r'Decode batch, #running-req: (\d+), #token: (\d+), token usage: ([\d.]+), '
            r'accept len: ([\d.]+), accept rate: ([\d.]+), cuda graph: \w+, '
            r'gen throughput \(token/s\): ([\d.]+), #queue-req: (\d+)'
        )
        
        for line in lines:
            # 解析 Prefill
            match = prefill_pattern.search(line)
            if match:
                prefill_stats.append({
                    'new_seq': int(match.group(1)),
                    'new_token': int(match.group(2)),
                    'cached_token': int(match.group(3)),
                    'token_usage': float(match.group(4)),
                    'running_req': int(match.group(5)),
                    'queue_req': int(match.group(6)),
                })
                continue
            
            # 解析 Decode
            match = decode_pattern.search(line)
            if match:
                decode_stats.append({
                    'running_req': int(match.group(1)),
                    'token': int(match.group(2)),
                    'token_usage': float(match.group(3)),
                    'accept_len': float(match.group(4)),
                    'accept_rate': float(match.group(5)),
                    'gen_throughput': float(match.group(6)),
                    'queue_req': int(match.group(7)),
                })
        
        result = {
            'prefill_count': len(prefill_stats),
            'decode_count': len(decode_stats),
        }
        
        # 计算 Prefill 统计
        if prefill_stats:
            result['prefill'] = self._compute_stats(prefill_stats, [
                'new_seq', 'new_token', 'cached_token', 'token_usage', 'running_req', 'queue_req'
            ])
        
        # 计算 Decode 统计
        if decode_stats:
            result['decode'] = self._compute_stats(decode_stats, [
                'running_req', 'token', 'token_usage', 'accept_len', 'accept_rate', 'gen_throughput', 'queue_req'
            ])
        
        return result
    
    def _compute_stats(self, data: List[Dict], fields: List[str]) -> Dict[str, Dict]:
        """计算指定字段的统计值（平均、最大、最小）"""
        stats = {}
        for field in fields:
            values = [d[field] for d in data if field in d]
            if values:
                stats[field] = {
                    'avg': round(sum(values) / len(values), 4),
                    'max': max(values),
                    'min': min(values),
                    'count': len(values),
                }
        return stats
    
    def save_metadata(self, metadata: Dict[str, Any]):
        """保存 metadata 到文件"""
        with open(self.metadata_path, 'w') as f:
            yaml.dump(metadata, f, default_flow_style=False, allow_unicode=True, sort_keys=False)
        print(f"✓ 已保存: {self.metadata_path}")


def find_run_dirs(results_dir: Path) -> List[Path]:
    """查找所有 run 目录"""
    run_dirs = []
    for item in results_dir.iterdir():
        if item.is_dir() and (item / "config.yaml").exists():
            run_dirs.append(item)
    return sorted(run_dirs)


def main():
    parser = argparse.ArgumentParser(description='解析运行日志生成 metadata')
    parser.add_argument('--run-dir', '-r', help='指定单个 run 目录')
    parser.add_argument('--results-dir', '-d', default='results', help='results 目录路径')
    parser.add_argument('--force', '-f', action='store_true', help='强制重新生成（覆盖已有）')
    
    args = parser.parse_args()
    
    # 确定要处理的目录
    project_root = Path(__file__).parent.parent
    
    if args.run_dir:
        run_dirs = [Path(args.run_dir)]
    else:
        results_dir = project_root / args.results_dir
        if not results_dir.exists():
            print(f"❌ 结果目录不存在: {results_dir}")
            sys.exit(1)
        run_dirs = find_run_dirs(results_dir)
    
    if not run_dirs:
        print("没有找到任何 run 目录")
        sys.exit(0)
    
    print(f"找到 {len(run_dirs)} 个 run 目录")
    print("=" * 60)
    
    parsed_count = 0
    skipped_count = 0
    
    for run_dir in run_dirs:
        metadata_path = run_dir / "metadata.yaml"
        
        if metadata_path.exists() and not args.force:
            print(f"⏭️  跳过（已存在）: {run_dir.name}")
            skipped_count += 1
            continue
        
        print(f"解析: {run_dir.name}")
        try:
            parser_obj = LogParser(run_dir)
            metadata = parser_obj.parse()
            parser_obj.save_metadata(metadata)
            parsed_count += 1
        except Exception as e:
            print(f"❌ 解析失败: {e}")
    
    print("=" * 60)
    print(f"完成: 解析 {parsed_count} 个, 跳过 {skipped_count} 个")


if __name__ == "__main__":
    main()

