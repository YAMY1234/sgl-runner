"""
Bench One Batch Server Benchmark

单批次性能测试 - 测试不同 batch size 和序列长度下的性能
支持 --result-filename 参数直接设置输出路径
"""

from pathlib import Path
from typing import List

from .base import BaseBenchmark


class BenchOneBatchBenchmark(BaseBenchmark):
    """单批次性能测试"""
    
    name = "bench_one_batch"
    description = "Bench One Batch - 单批次性能测试 (延迟、吞吐)"
    
    def __init__(self, config: dict, run_dir: Path, dry_run: bool = False):
        super().__init__(config, run_dir, dry_run)
        # 设置默认输出文件路径
        self._result_file = self.output_dir / "bench_one_batch_results.jsonl"
        self._pydantic_result_file = self.output_dir / "bench_one_batch_pydantic.json"
    
    def build_command(self) -> str:
        """构建 bench_one_batch_server 命令"""
        # 基础命令
        cmd_parts = ["python", "-m", "sglang.bench_one_batch_server"]
        
        # 模型配置 - 如果使用已运行的 server，设置 model 为 None
        model = self.get_config_value('model')
        base_url = self.get_config_value('base_url')
        
        if base_url:
            # 使用已有的 server
            cmd_parts.extend(["--model", "None"])
            cmd_parts.extend(["--base-url", base_url])
        elif model:
            cmd_parts.extend(["--model", model])
        
        # Batch size 配置 (支持多个值)
        batch_sizes = self.get_config_value('batch_size', [1, 16, 64])
        if isinstance(batch_sizes, list):
            cmd_parts.extend(["--batch-size"] + [str(bs) for bs in batch_sizes])
        else:
            cmd_parts.extend(["--batch-size", str(batch_sizes)])
        
        # 输入/输出长度配置 (支持多个值)
        input_lens = self.get_config_value('input_len', [1024])
        if isinstance(input_lens, list):
            cmd_parts.extend(["--input-len"] + [str(il) for il in input_lens])
        else:
            cmd_parts.extend(["--input-len", str(input_lens)])
        
        output_lens = self.get_config_value('output_len', [16])
        if isinstance(output_lens, list):
            cmd_parts.extend(["--output-len"] + [str(ol) for ol in output_lens])
        else:
            cmd_parts.extend(["--output-len", str(output_lens)])
        
        # 结果文件 - 直接设置到目标目录
        result_filename = self.get_config_value('result_filename')
        if result_filename:
            self._result_file = Path(result_filename)
        cmd_parts.extend(["--result-filename", str(self._result_file)])
        
        # Pydantic 结果文件 (可选)
        if self.get_config_value('save_pydantic', False):
            pydantic_filename = self.get_config_value('pydantic_result_filename')
            if pydantic_filename:
                self._pydantic_result_file = Path(pydantic_filename)
            cmd_parts.extend(["--pydantic-result-filename", str(self._pydantic_result_file)])
        
        # 其他可选参数
        if self.get_config_value('skip_warmup', False):
            cmd_parts.append("--skip-warmup")
        
        if self.get_config_value('show_report', False):
            cmd_parts.append("--show-report")
        
        if self.get_config_value('profile', False):
            cmd_parts.append("--profile")
            
            profile_steps = self.get_config_value('profile_steps')
            if profile_steps is not None:
                cmd_parts.extend(["--profile-steps", str(profile_steps)])
            
            if self.get_config_value('profile_by_stage', False):
                cmd_parts.append("--profile-by-stage")
            
            profile_output_dir = self.get_config_value('profile_output_dir')
            if profile_output_dir:
                cmd_parts.extend(["--profile-output-dir", profile_output_dir])
        
        # 温度
        temperature = self.get_config_value('temperature')
        if temperature is not None:
            cmd_parts.extend(["--temperature", str(temperature)])
        
        # 数据集
        dataset_name = self.get_config_value('dataset_name')
        if dataset_name:
            cmd_parts.extend(["--dataset-name", dataset_name])
        
        # Run name (用于标识)
        run_name = self.get_config_value('run_name')
        if run_name:
            cmd_parts.extend(["--run-name", run_name])
        
        return " ".join(cmd_parts)
    
    def get_output_files(self) -> List[Path]:
        """输出文件已通过 --result-filename 直接写入目标目录"""
        # 因为已经直接输出到目标目录，不需要额外收集
        return []
    
    @classmethod
    def get_config_schema(cls):
        schema = super().get_config_schema()
        schema.update({
            "model": {"type": "string", "description": "模型路径 (如果使用现有 server 则设为 None)"},
            "base_url": {"type": "string", "description": "已运行 server 的 URL (如 http://localhost:30000)"},
            "batch_size": {"type": "list[int]", "default": [1, 16, 64], "description": "测试的 batch size 列表"},
            "input_len": {"type": "list[int]", "default": [1024], "description": "输入长度列表"},
            "output_len": {"type": "list[int]", "default": [16], "description": "输出长度列表"},
            "result_filename": {"type": "string", "description": "结果文件路径"},
            "save_pydantic": {"type": "bool", "default": False, "description": "是否保存 Pydantic 格式结果"},
            "pydantic_result_filename": {"type": "string", "description": "Pydantic 结果文件路径"},
            "skip_warmup": {"type": "bool", "default": False, "description": "跳过预热"},
            "show_report": {"type": "bool", "default": False, "description": "显示报告"},
            "profile": {"type": "bool", "default": False, "description": "启用性能分析"},
            "profile_steps": {"type": "int", "default": 5, "description": "性能分析步数"},
            "profile_by_stage": {"type": "bool", "default": False, "description": "按阶段分析"},
            "profile_output_dir": {"type": "string", "description": "性能分析输出目录"},
            "temperature": {"type": "float", "default": 0.0, "description": "采样温度"},
            "dataset_name": {"type": "string", "default": "random", "description": "数据集名称 (random/mmmu)"},
            "run_name": {"type": "string", "default": "default", "description": "运行名称标识"},
        })
        return schema

