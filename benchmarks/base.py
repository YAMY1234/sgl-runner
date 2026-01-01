"""
Benchmark 基类

所有 benchmark 实现都应该继承这个基类
"""

import os
import shutil
import subprocess
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Any


class BaseBenchmark(ABC):
    """Benchmark 基类"""
    
    # 子类应该定义这个
    name: str = "base"
    description: str = "Base benchmark class"
    
    def __init__(self, config: dict, run_dir: Path, dry_run: bool = False):
        """
        初始化 benchmark
        
        Args:
            config: benchmark 配置 (来自 YAML 的 benchmark 部分)
            run_dir: 运行结果目录
            dry_run: 是否为 dry run 模式
        """
        self.config = config
        self.run_dir = Path(run_dir)
        self.dry_run = dry_run
        
        # 创建 benchmark 专用输出目录
        self.output_dir = self.run_dir / "benchmark_output"
        if not dry_run:
            self.output_dir.mkdir(parents=True, exist_ok=True)
    
    @abstractmethod
    def build_command(self) -> str:
        """
        构建 benchmark 命令
        
        Returns:
            完整的命令字符串
        """
        pass
    
    def get_output_files(self) -> List[Path]:
        """
        获取 benchmark 生成的输出文件列表
        子类可以覆盖此方法来指定需要收集的文件
        
        Returns:
            输出文件路径列表
        """
        return []
    
    def collect_outputs(self) -> List[Path]:
        """
        收集 benchmark 输出文件到运行目录
        
        Returns:
            成功收集的文件列表
        """
        if self.dry_run:
            return []
        
        collected = []
        for src_path in self.get_output_files():
            if src_path.exists():
                dst_path = self.output_dir / src_path.name
                try:
                    if src_path.is_dir():
                        shutil.copytree(src_path, dst_path, dirs_exist_ok=True)
                    else:
                        shutil.copy2(src_path, dst_path)
                    collected.append(dst_path)
                    print(f"收集输出文件: {src_path} -> {dst_path}")
                except Exception as e:
                    print(f"警告: 无法收集文件 {src_path}: {e}")
        
        return collected
    
    def save_command(self, command: str):
        """保存命令到文件"""
        if self.dry_run:
            return
        
        cmd_file = self.run_dir / "benchmark_command.sh"
        with open(cmd_file, 'w') as f:
            f.write(f"# Benchmark: {self.name}\n")
            f.write(f"# {self.description}\n\n")
            f.write(command + "\n")
    
    def run(self, env: Optional[Dict[str, str]] = None) -> bool:
        """
        运行 benchmark
        
        Args:
            env: 环境变量
        
        Returns:
            是否成功
        """
        command = self.build_command()
        
        print("=" * 60)
        print(f"Benchmark: {self.name}")
        print(f"命令: {command}")
        print("=" * 60)
        
        self.save_command(command)
        
        if self.dry_run:
            print("[DRY RUN] 跳过实际执行")
            return True
        
        # 运行 benchmark
        log_path = self.run_dir / "benchmark.log"
        print(f"日志文件: {log_path}")
        print(f"查看日志: tail -f {log_path}")
        
        run_env = os.environ.copy()
        if env:
            run_env.update(env)
        # 强制 Python 子进程无缓冲输出
        run_env['PYTHONUNBUFFERED'] = '1'
        
        # 使用 script 命令捕获完整输出（包括 tqdm 等）
        # 或者使用 tee 重定向
        tee_command = f"stdbuf -oL -eL {command} 2>&1 | tee {log_path}"
        
        process = subprocess.Popen(
            tee_command,
            shell=True,
            env=run_env,
            cwd=self.config.get('working_dir')  # 可选的工作目录
        )
        
        process.wait()
        
        success = process.returncode == 0
        print(f"\nBenchmark 完成，退出码: {process.returncode}")
        
        # 收集输出文件
        if success:
            self.collect_outputs()
        
        return success
    
    def get_config_value(self, key: str, default: Any = None) -> Any:
        """安全获取配置值"""
        return self.config.get(key, default)
    
    @classmethod
    def get_config_schema(cls) -> Dict[str, Any]:
        """
        返回配置 schema，用于文档和验证
        子类可以覆盖此方法
        
        Returns:
            配置 schema 字典
        """
        return {
            "type": {"type": "string", "required": True, "description": "Benchmark 类型"},
            "host": {"type": "string", "default": "127.0.0.1", "description": "Server 地址"},
            "port": {"type": "int", "default": 30000, "description": "Server 端口"},
        }

