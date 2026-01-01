"""
GSM8K Benchmark

数学推理能力评测
命令: python3 benchmark/gsm8k/bench_sglang.py --num-shots 20 --num-questions 1319 --parallel 1319

注意: 需要在 sglang 源码目录下运行，设置 working_dir 配置项
"""

from pathlib import Path
from typing import List

from .base import BaseBenchmark


# 默认 sglang 源码目录
DEFAULT_SGLANG_DIR = "/sgl-workspace/sglang"


class GSM8KBenchmark(BaseBenchmark):
    """GSM8K 数学推理评测"""
    
    name = "gsm8k"
    description = "GSM8K - Grade School Math 8K 数学推理评测"
    
    def __init__(self, config: dict, run_dir: Path, dry_run: bool = False):
        # 设置默认工作目录为 sglang 源码目录
        if 'working_dir' not in config:
            config['working_dir'] = config.get('sglang_dir', DEFAULT_SGLANG_DIR)
        
        super().__init__(config, run_dir, dry_run)
        # 设置默认输出文件路径
        self._result_file = self.output_dir / "gsm8k_result.jsonl"
        self._raw_result_file = self.output_dir / "gsm8k_raw_result.jsonl"
    
    def build_command(self) -> str:
        """构建 GSM8K 命令"""
        host = self.get_config_value('host', 'http://127.0.0.1')
        port = self.get_config_value('port', 30000)
        
        # 基础命令 - 使用 benchmark/gsm8k/bench_sglang.py
        cmd_parts = ["python3", "benchmark/gsm8k/bench_sglang.py"]
        
        # Few-shot 数量
        num_shots = self.get_config_value('num_shots', 20)
        cmd_parts.extend(["--num-shots", str(num_shots)])
        
        # 问题数量
        num_questions = self.get_config_value('num_questions', 1319)
        cmd_parts.extend(["--num-questions", str(num_questions)])
        
        # 并行数
        parallel = self.get_config_value('parallel', num_questions)  # 默认等于问题数
        cmd_parts.extend(["--parallel", str(parallel)])
        
        # 服务器配置
        cmd_parts.extend(["--host", str(host)])
        cmd_parts.extend(["--port", str(port)])
        
        # 后端
        backend = self.get_config_value('backend', 'sglang')
        cmd_parts.extend(["--backend", backend])
        
        # 结果文件 - 直接输出到目标目录
        result_file = self.get_config_value('result_file')
        if result_file:
            self._result_file = Path(result_file)
        cmd_parts.extend(["--result-file", str(self._result_file)])
        
        # 原始结果文件
        raw_result_file = self.get_config_value('raw_result_file')
        if raw_result_file:
            self._raw_result_file = Path(raw_result_file)
        cmd_parts.extend(["--raw-result-file", str(self._raw_result_file)])
        
        # 数据路径 (可选)
        data_path = self.get_config_value('data_path')
        if data_path:
            cmd_parts.extend(["--data-path", str(data_path)])
        
        return " ".join(cmd_parts)
    
    def get_output_files(self) -> List[Path]:
        """输出文件已通过参数直接写入目标目录"""
        # 还有一个 tmp_output_{backend}.txt 文件在当前目录
        output_files = []
        backend = self.get_config_value('backend', 'sglang')
        tmp_output = Path(f"tmp_output_{backend}.txt")
        if tmp_output.exists():
            output_files.append(tmp_output)
        return output_files
    
    @classmethod
    def get_config_schema(cls):
        schema = super().get_config_schema()
        schema.update({
            "num_shots": {"type": "int", "default": 20, "description": "Few-shot 样本数量"},
            "num_questions": {"type": "int", "default": 1319, "description": "测试问题数量 (GSM8K 测试集共 1319 题)"},
            "parallel": {"type": "int", "description": "并行数 (默认等于问题数)"},
            "backend": {"type": "string", "default": "sglang", "description": "后端类型"},
            "data_path": {"type": "string", "description": "数据文件路径 (可选，默认自动下载)"},
            "result_file": {"type": "string", "description": "结果文件路径"},
            "raw_result_file": {"type": "string", "description": "原始结果文件路径"},
            "sglang_dir": {"type": "string", "default": DEFAULT_SGLANG_DIR, "description": "sglang 源码目录路径"},
            "working_dir": {"type": "string", "description": "工作目录 (默认为 sglang_dir)"},
        })
        return schema
