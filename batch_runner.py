#!/usr/bin/env python3
"""
SGLang Batch Runner - 批量执行多组实验

用法:
    python batch_runner.py --batch configs/batch_example.yaml
    python batch_runner.py --batch configs/batch_example.yaml --dry-run
"""

import argparse
import os
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import yaml


class BatchRunner:
    def __init__(self, batch_config_path: str, dry_run: bool = False):
        self.batch_config_path = Path(batch_config_path).resolve()
        self.dry_run = dry_run
        # 项目根目录（batch_runner.py 所在目录）
        self.project_root = Path(__file__).parent.resolve()
        # configs 目录
        self.configs_dir = self.project_root / "configs"
        
        # 加载批量配置
        with open(batch_config_path, 'r') as f:
            self.batch_config = yaml.safe_load(f)
        
        self.current_process: Optional[subprocess.Popen] = None
        self.interrupted = False
        
        # 设置信号处理
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)
    
    def _signal_handler(self, signum, frame):
        """处理中断信号"""
        print("\n收到中断信号，停止当前任务...")
        self.interrupted = True
        if self.current_process:
            self.current_process.terminate()
            try:
                self.current_process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.current_process.kill()
    
    def _resolve_config_path(self, config_path: str) -> Path:
        """解析配置文件路径（支持相对路径）"""
        path = Path(config_path)
        if path.is_absolute():
            return path
        # 相对于 configs 目录
        return self.configs_dir / path
    
    def _get_task_list(self) -> List[dict]:
        """获取任务列表"""
        tasks = self.batch_config.get('tasks', [])
        result = []
        
        for task in tasks:
            if isinstance(task, str):
                # 简单字符串形式，只指定配置文件
                result.append({
                    'config': task,
                    'timeout': self.batch_config.get('default_timeout', 1800),  # 默认 30 分钟
                    'name': Path(task).stem
                })
            elif isinstance(task, dict):
                # 字典形式，可以指定额外参数
                config = task.get('config', '')
                result.append({
                    'config': config,
                    'timeout': task.get('timeout', self.batch_config.get('default_timeout', 1800)),
                    'name': task.get('name', Path(config).stem),
                    'skip': task.get('skip', False),
                    'extra_args': task.get('extra_args', [])
                })
        
        return result
    
    def _run_single_task(self, task: dict, task_index: int, total_tasks: int) -> dict:
        """运行单个任务"""
        config_path = self._resolve_config_path(task['config'])
        timeout = task['timeout']
        task_name = task['name']
        skip = task.get('skip', False)
        extra_args = task.get('extra_args', [])
        
        result = {
            'name': task_name,
            'config': str(config_path),
            'status': 'pending',
            'start_time': None,
            'end_time': None,
            'duration': None,
            'exit_code': None,
            'error': None
        }
        
        print("\n" + "=" * 70)
        print(f"任务 [{task_index + 1}/{total_tasks}]: {task_name}")
        print(f"配置文件: {config_path}")
        print(f"超时时间: {timeout}s ({timeout // 60} 分钟)")
        print("=" * 70)
        
        if skip:
            print("⏭️  任务已标记为跳过")
            result['status'] = 'skipped'
            return result
        
        if not config_path.exists():
            print(f"❌ 配置文件不存在: {config_path}")
            result['status'] = 'error'
            result['error'] = 'Config file not found'
            return result
        
        if self.dry_run:
            print("[DRY RUN] 跳过实际执行")
            result['status'] = 'dry_run'
            return result
        
        # 构建命令
        runner_script = Path(__file__).parent / "runner.py"
        cmd = [sys.executable, str(runner_script), "--config", str(config_path)]
        cmd.extend(extra_args)
        
        print(f"执行命令: {' '.join(cmd)}")
        print("-" * 70)
        
        result['start_time'] = datetime.now().isoformat()
        start_time = time.time()
        
        try:
            self.current_process = subprocess.Popen(
                cmd,
                stdout=sys.stdout,
                stderr=sys.stderr
            )
            
            # 等待进程完成或超时
            try:
                exit_code = self.current_process.wait(timeout=timeout)
                result['exit_code'] = exit_code
                result['status'] = 'success' if exit_code == 0 else 'failed'
            except subprocess.TimeoutExpired:
                print(f"\n⏰ 任务超时 ({timeout}s)，终止进程...")
                self.current_process.terminate()
                try:
                    self.current_process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.current_process.kill()
                result['status'] = 'timeout'
                result['error'] = f'Task timeout after {timeout}s'
            
        except Exception as e:
            result['status'] = 'error'
            result['error'] = str(e)
        
        finally:
            self.current_process = None
        
        end_time = time.time()
        result['end_time'] = datetime.now().isoformat()
        result['duration'] = round(end_time - start_time, 2)
        
        # 打印状态
        status_emoji = {
            'success': '✅',
            'failed': '❌',
            'timeout': '⏰',
            'error': '💥'
        }.get(result['status'], '❓')
        
        print("-" * 70)
        print(f"{status_emoji} 任务完成: {result['status']} (耗时: {result['duration']}s)")
        
        return result
    
    def run(self) -> bool:
        """运行所有任务"""
        tasks = self._get_task_list()
        
        if not tasks:
            print("没有找到任务")
            return False
        
        print("=" * 70)
        print("SGLang Batch Runner")
        print("=" * 70)
        print(f"批量配置: {self.batch_config_path}")
        print(f"任务数量: {len(tasks)}")
        print(f"模式: {'Dry Run' if self.dry_run else 'Execute'}")
        
        # 显示任务列表
        print("\n任务列表:")
        for i, task in enumerate(tasks):
            skip_mark = " [SKIP]" if task.get('skip') else ""
            print(f"  {i + 1}. {task['name']} (timeout: {task['timeout']}s){skip_mark}")
        
        results = []
        batch_start_time = time.time()
        
        for i, task in enumerate(tasks):
            if self.interrupted:
                print("\n⚠️  批量执行被中断")
                break
            
            result = self._run_single_task(task, i, len(tasks))
            results.append(result)
            
            # 任务间间隔
            if i < len(tasks) - 1 and not self.interrupted:
                interval = self.batch_config.get('task_interval', 5)
                print(f"\n等待 {interval} 秒后执行下一个任务...")
                time.sleep(interval)
        
        batch_end_time = time.time()
        batch_duration = round(batch_end_time - batch_start_time, 2)
        
        # 打印总结
        self._print_summary(results, batch_duration)
        
        # 保存结果
        self._save_results(results, batch_duration)
        
        # 返回是否全部成功
        return all(r['status'] in ('success', 'skipped', 'dry_run') for r in results)
    
    def _print_summary(self, results: List[dict], total_duration: float):
        """打印执行总结"""
        print("\n" + "=" * 70)
        print("批量执行总结")
        print("=" * 70)
        
        status_counts = {}
        for r in results:
            status = r['status']
            status_counts[status] = status_counts.get(status, 0) + 1
        
        print(f"总任务数: {len(results)}")
        print(f"总耗时: {total_duration}s ({total_duration / 60:.1f} 分钟)")
        print("\n状态统计:")
        for status, count in status_counts.items():
            emoji = {
                'success': '✅',
                'failed': '❌',
                'timeout': '⏰',
                'error': '💥',
                'skipped': '⏭️',
                'dry_run': '🔍'
            }.get(status, '❓')
            print(f"  {emoji} {status}: {count}")
        
        print("\n详细结果:")
        for i, r in enumerate(results):
            emoji = {
                'success': '✅',
                'failed': '❌',
                'timeout': '⏰',
                'error': '💥',
                'skipped': '⏭️',
                'dry_run': '🔍'
            }.get(r['status'], '❓')
            duration_str = f" ({r['duration']}s)" if r['duration'] else ""
            print(f"  {i + 1}. {emoji} {r['name']}: {r['status']}{duration_str}")
            if r.get('error'):
                print(f"      Error: {r['error']}")
        
        print("=" * 70)
    
    def _save_results(self, results: List[dict], total_duration: float):
        """保存结果到文件"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        results_dir = Path(__file__).parent / "batch_results"
        results_dir.mkdir(exist_ok=True)
        
        results_file = results_dir / f"batch_{timestamp}.yaml"
        
        summary = {
            'batch_config': str(self.batch_config_path),
            'timestamp': timestamp,
            'total_duration': total_duration,
            'total_tasks': len(results),
            'dry_run': self.dry_run,
            'results': results
        }
        
        with open(results_file, 'w') as f:
            yaml.dump(summary, f, default_flow_style=False, allow_unicode=True)
        
        print(f"\n结果已保存: {results_file}")


def main():
    parser = argparse.ArgumentParser(description='SGLang Batch Runner')
    parser.add_argument('--batch', '-b', required=True, help='批量配置文件路径')
    parser.add_argument('--dry-run', '-n', action='store_true', help='只打印命令不执行')
    
    args = parser.parse_args()
    
    runner = BatchRunner(args.batch, dry_run=args.dry_run)
    success = runner.run()
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()

