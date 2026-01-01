#!/usr/bin/env python3
"""
SGLang Runner - 自动化执行 server 和 benchmark 的工具

用法:
    python runner.py --config configs/example.yaml
    python runner.py --config configs/example.yaml --dry-run  # 只打印命令不执行
"""

import argparse
import os
import signal
import socket
import subprocess
import sys
import time
import shutil
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional

import yaml
import requests

from benchmarks import get_benchmark, BENCHMARK_REGISTRY


class SGLangRunner:
    def __init__(self, config_path: str, output_dir: str = "results", dry_run: bool = False):
        self.config_path = Path(config_path)
        self.output_base_dir = Path(output_dir)
        self.dry_run = dry_run
        self.server_process: Optional[subprocess.Popen] = None
        
        # 加载配置
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # 创建运行目录
        self.run_dir = self._create_run_directory()
        
        # 初始化 benchmark
        self.benchmark = self._init_benchmark()
        
    def _create_run_directory(self) -> Path:
        """创建带时间戳的运行目录（时间戳在前）"""
        config_name = self.config_path.stem
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = f"{timestamp}_{config_name}"
        run_dir = self.output_base_dir / run_name
        
        if not self.dry_run:
            run_dir.mkdir(parents=True, exist_ok=True)
            # 复制配置文件
            shutil.copy(self.config_path, run_dir / "config.yaml")
        
        # 保存 sglang 仓库状态
        self._save_sglang_git_status(run_dir)
        
        return run_dir
    
    def _save_sglang_git_status(self, run_dir: Path):
        """保存 sglang 仓库的 git 状态信息"""
        sglang_dir = self.config.get('sglang_dir', '/workspace/sglang')
        
        if not Path(sglang_dir).exists():
            print(f"⚠️  sglang 目录不存在: {sglang_dir}，跳过 git 状态保存")
            return
        
        git_info_path = run_dir / "sglang_git_status.txt"
        
        try:
            lines = []
            lines.append("=" * 60)
            lines.append("SGLang Repository Git Status")
            lines.append("=" * 60)
            lines.append(f"Repository: {sglang_dir}")
            lines.append("")
            
            # 当前分支
            result = subprocess.run(
                ["git", "branch", "--show-current"],
                cwd=sglang_dir, capture_output=True, text=True, timeout=10
            )
            branch = result.stdout.strip() or "(detached HEAD)"
            lines.append(f"Branch: {branch}")
            lines.append("")
            
            # 最近三个 commit
            lines.append("-" * 40)
            lines.append("Recent Commits (last 3):")
            lines.append("-" * 40)
            result = subprocess.run(
                ["git", "log", "--oneline", "-3", "--format=%h %s (%ci)"],
                cwd=sglang_dir, capture_output=True, text=True, timeout=10
            )
            if result.stdout.strip():
                for commit_line in result.stdout.strip().split('\n'):
                    lines.append(f"  {commit_line}")
            lines.append("")
            
            # 当前 HEAD 的完整 hash
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=sglang_dir, capture_output=True, text=True, timeout=10
            )
            full_hash = result.stdout.strip()
            lines.append(f"HEAD: {full_hash}")
            lines.append("")
            
            # Git diff - 只列出修改的文件
            lines.append("-" * 40)
            lines.append("Modified Files (uncommitted changes):")
            lines.append("-" * 40)
            result = subprocess.run(
                ["git", "diff", "--name-status"],
                cwd=sglang_dir, capture_output=True, text=True, timeout=10
            )
            if result.stdout.strip():
                for diff_line in result.stdout.strip().split('\n'):
                    lines.append(f"  {diff_line}")
            else:
                lines.append("  (no uncommitted changes)")
            lines.append("")
            
            # Staged 但未提交的文件
            result = subprocess.run(
                ["git", "diff", "--cached", "--name-status"],
                cwd=sglang_dir, capture_output=True, text=True, timeout=10
            )
            if result.stdout.strip():
                lines.append("-" * 40)
                lines.append("Staged Files (to be committed):")
                lines.append("-" * 40)
                for diff_line in result.stdout.strip().split('\n'):
                    lines.append(f"  {diff_line}")
                lines.append("")
            
            # 未跟踪的文件（只显示数量）
            result = subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=sglang_dir, capture_output=True, text=True, timeout=10
            )
            if result.stdout.strip():
                untracked = [l for l in result.stdout.strip().split('\n') if l.startswith('??')]
                if untracked:
                    lines.append(f"Untracked files: {len(untracked)} file(s)")
                    lines.append("")
            
            lines.append("=" * 60)
            
            # 写入文件
            with open(git_info_path, 'w') as f:
                f.write('\n'.join(lines))
            
            print(f"Git 状态已保存: {git_info_path}")
            
        except subprocess.TimeoutExpired:
            print("⚠️  获取 git 状态超时")
        except Exception as e:
            print(f"⚠️  获取 git 状态失败: {e}")
    
    def _init_benchmark(self):
        """初始化 benchmark 实例"""
        benchmark_config = self.config.get('benchmark', {}).copy()
        benchmark_type = benchmark_config.get('type', 'longbench_v2')
        
        # 继承顶层的 sglang_dir 配置
        if 'sglang_dir' not in benchmark_config and 'sglang_dir' in self.config:
            benchmark_config['sglang_dir'] = self.config['sglang_dir']
        
        return get_benchmark(benchmark_type, benchmark_config, self.run_dir, self.dry_run)
    
    def _build_server_command(self) -> str:
        """构建 server 启动命令"""
        model_config = self.config.get('model', {})
        backend_config = self.config.get('backend', {})
        sglang_config = backend_config.get('sglang_config', {})
        
        cmd_parts = ["python3", "-m", "sglang.launch_server"]
        
        # 模型路径
        model_path = model_config.get('path', '')
        if model_path:
            cmd_parts.extend(["--model-path", str(model_path)])
        
        # served model name
        served_name = model_config.get('served_name', '')
        if served_name:
            cmd_parts.extend(["--served-model-name", str(served_name)])
        
        # 添加所有 sglang 配置参数
        for key, value in sglang_config.items():
            # 跳过 None 值
            if value is None:
                continue
            
            # 布尔值处理
            if isinstance(value, bool):
                if value:
                    cmd_parts.append(f"--{key}")
            else:
                cmd_parts.extend([f"--{key}", str(value)])
        
        return " ".join(cmd_parts)
    
    def _get_environment(self) -> Dict[str, str]:
        """获取环境变量"""
        env = os.environ.copy()
        
        backend_config = self.config.get('backend', {})
        env_config = backend_config.get('environment', {})
        
        for key, value in env_config.items():
            env[key] = str(value)
        
        return env
    
    def _wait_for_server(self, host: str = "127.0.0.1", port: int = 30000, 
                         timeout: int = 600, check_interval: int = 10) -> bool:
        """等待 server 启动完成"""
        url = f"http://{host}:{port}/health"
        start_time = time.time()
        
        print(f"等待 server 启动 (timeout: {timeout}s)...")
        
        while time.time() - start_time < timeout:
            try:
                response = requests.get(url, timeout=5)
                if response.status_code == 200:
                    print(f"Server 已就绪! (耗时: {time.time() - start_time:.1f}s)")
                    return True
            except requests.exceptions.RequestException:
                pass
            
            # 检查进程是否还活着
            if self.server_process and self.server_process.poll() is not None:
                print(f"Server 进程已退出，退出码: {self.server_process.returncode}")
                return False
            
            time.sleep(check_interval)
        
        print(f"等待 server 超时 ({timeout}s)")
        return False
    
    def _save_command(self, filename: str, command: str, env_vars: Dict[str, str] = None):
        """保存命令到文件"""
        if self.dry_run:
            return
        
        with open(self.run_dir / filename, 'w') as f:
            if env_vars:
                f.write("# Environment Variables:\n")
                for key, value in env_vars.items():
                    f.write(f"export {key}=\"{value}\"\n")
                f.write("\n")
            f.write("# Command:\n")
            f.write(command + "\n")
    
    def _cleanup_existing_server(self, port: int):
        """清理可能残留的 server 进程"""
        # 检查端口是否被占用
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.settimeout(1)
            result = sock.connect_ex(('127.0.0.1', port))
            if result == 0:
                print(f"⚠️  端口 {port} 被占用，尝试清理残留进程...")
                # 尝试 kill 占用端口的进程
                try:
                    # 使用 fuser 或 lsof 找到进程
                    subprocess.run(f"fuser -k {port}/tcp 2>/dev/null || true", shell=True)
                    # 也 kill 掉所有 sglang 进程
                    subprocess.run("pkill -9 -f 'sglang.launch_server' 2>/dev/null || true", shell=True)
                    time.sleep(2)
                    print("✓ 残留进程已清理")
                except Exception as e:
                    print(f"清理进程时出错: {e}")
        finally:
            sock.close()
    
    def run_server(self) -> bool:
        """启动 server"""
        server_cmd = self._build_server_command()
        env = self._get_environment()
        
        print("=" * 60)
        print("Server 启动命令:")
        print(server_cmd)
        print("=" * 60)
        
        # 保存命令
        env_vars_to_save = {k: v for k, v in env.items() 
                           if k in self.config.get('backend', {}).get('environment', {})}
        self._save_command("server_command.sh", server_cmd, env_vars_to_save)
        
        if self.dry_run:
            print("[DRY RUN] 跳过实际执行")
            return True
        
        # 清理可能残留的进程
        backend_config = self.config.get('backend', {})
        sglang_config = backend_config.get('sglang_config', {})
        port = sglang_config.get('port', 30000)
        self._cleanup_existing_server(port)
        
        # 启动 server
        server_log_path = self.run_dir / "server.log"
        # 保持文件句柄打开，使用行缓冲
        self._server_log_file = open(server_log_path, 'w', buffering=1)
        self.server_process = subprocess.Popen(
            server_cmd,
            shell=True,
            env=env,
            stdout=self._server_log_file,
            stderr=subprocess.STDOUT,
            preexec_fn=os.setsid  # 创建新的进程组
        )
        
        print(f"Server 进程已启动 (PID: {self.server_process.pid})")
        print(f"日志文件: {server_log_path}")
        print(f"查看日志: tail -f {server_log_path}")
        
        # 等待 server 就绪
        backend_config = self.config.get('backend', {})
        sglang_config = backend_config.get('sglang_config', {})
        host = sglang_config.get('host', '127.0.0.1')
        port = sglang_config.get('port', 30000)
        
        return self._wait_for_server(host, port)
    
    def run_benchmark(self) -> bool:
        """运行 benchmark"""
        env = self._get_environment()
        return self.benchmark.run(env)
    
    def stop_server(self):
        """停止 server"""
        if self.server_process:
            print("停止 server...")
            try:
                # 发送 SIGTERM 到整个进程组
                os.killpg(os.getpgid(self.server_process.pid), signal.SIGTERM)
                self.server_process.wait(timeout=30)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                # 强制杀死
                try:
                    os.killpg(os.getpgid(self.server_process.pid), signal.SIGKILL)
                except ProcessLookupError:
                    pass
            print("Server 已停止")
        
        # 关闭日志文件
        if hasattr(self, '_server_log_file') and self._server_log_file:
            self._server_log_file.close()
    
    def run(self) -> bool:
        """执行完整流程"""
        print(f"配置文件: {self.config_path}")
        print(f"运行目录: {self.run_dir}")
        print(f"配置名称: {self.config.get('name', 'unnamed')}")
        print(f"Benchmark 类型: {self.benchmark.name}")
        print()
        
        try:
            # 启动 server
            if not self.run_server():
                print("Server 启动失败!")
                return False
            
            # 运行 benchmark
            success = self.run_benchmark()
            
            # 生成摘要
            self._generate_summary(success)
            
            return success
            
        except KeyboardInterrupt:
            print("\n收到中断信号...")
            return False
        finally:
            self.stop_server()
    
    def _generate_summary(self, success: bool):
        """生成运行摘要"""
        if self.dry_run:
            return
        
        summary_path = self.run_dir / "summary.txt"
        with open(summary_path, 'w') as f:
            f.write(f"配置名称: {self.config.get('name', 'unnamed')}\n")
            f.write(f"Benchmark: {self.benchmark.name}\n")
            f.write(f"运行时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"运行结果: {'成功' if success else '失败'}\n")
            f.write(f"\n文件列表:\n")
            for file in sorted(self.run_dir.rglob('*')):
                if file.is_file():
                    rel_path = file.relative_to(self.run_dir)
                    f.write(f"  - {rel_path}\n")


def list_benchmarks():
    """列出所有可用的 benchmark 类型"""
    print("可用的 Benchmark 类型:")
    print("-" * 40)
    for name, cls in BENCHMARK_REGISTRY.items():
        print(f"  {name}: {cls.description}")
    print()


def main():
    parser = argparse.ArgumentParser(description="SGLang Runner - 自动化执行工具")
    parser.add_argument("--config", "-c", help="配置文件路径")
    parser.add_argument("--output-dir", "-o", default="results", help="输出目录")
    parser.add_argument("--dry-run", "-n", action="store_true", help="只打印命令不执行")
    parser.add_argument("--server-only", action="store_true", help="只启动 server")
    parser.add_argument("--benchmark-only", action="store_true", help="只运行 benchmark (假设 server 已启动)")
    parser.add_argument("--list-benchmarks", action="store_true", help="列出所有可用的 benchmark 类型")
    
    args = parser.parse_args()
    
    if args.list_benchmarks:
        list_benchmarks()
        return
    
    if not args.config:
        parser.error("需要指定配置文件: --config <path>")
    
    runner = SGLangRunner(args.config, args.output_dir, args.dry_run)
    
    if args.server_only:
        try:
            if runner.run_server():
                print("\nServer 已启动，按 Ctrl+C 停止...")
                while True:
                    time.sleep(1)
        except KeyboardInterrupt:
            pass
        finally:
            runner.stop_server()
    elif args.benchmark_only:
        success = runner.run_benchmark()
        sys.exit(0 if success else 1)
    else:
        success = runner.run()
        sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
